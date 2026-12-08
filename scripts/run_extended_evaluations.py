import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sys.modules["torchvision"] = None

import hashlib
import json
import math
import os
import platform
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
import triton
import mamba_ssm
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.utils.generation import InferenceParams

from mambaguard.core import (
    FloatDefenseGuard,
    Int8Linear,
    _group_bound_sanitize_kernel,
    apply_mambaguard_transform,
    check_weight_tying,
    classify_param_component,
    flip_bit_inplace,
    quantize_model_int8_linear,
    unique_param_bytes,
)
from scripts.run_benchmark_suite import (
    eval_lambada_word,
    eval_wt2,
    load_eval_datasets,
    load_model_and_tok,
    benchmark_latency_suite,
    run_float_bfa,
    run_int8_bfa,
)

MODEL_ROOT = "./models"
DATA_DIR = "./data"

SAVE_DIR = "./results/extended"

# final recommended configurations per model
FINAL_CONFIGS = [
    ("mamba-130m", "mamba1", True),
    ("mamba-370m", "mamba1", True),
    ("mamba2-130m", "mamba2", False),
    ("mamba2-370m", "mamba2", False),
    ("mamba2-1.3b", "mamba2", False),
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def evaluate_manifest_and_regression(device: torch.device) -> Dict:
    print("\n================ MANIFEST & GPU CORRECTNESS REGRESSION ================", flush=True)
    res: Dict = {
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "triton": triton.__version__,
            "transformers": transformers.__version__,
            "mamba_ssm": getattr(mamba_ssm, "__version__", "unknown"),
            "gpu_name": torch.cuda.get_device_name(device),
        },
        "src_sha256": {},
        "data_sha256": {},
        "checkpoint_load_audit": {},
        "triton_gpu_regression": {},
        "lambada_prefix_audit": {},
        "lambada_batch1_vs_batch16": {},
        "prefill_vs_cached_decode": {},
        "mamba2_130m_clean_ppl_variance_audit": {},
    }

    for package in ("mambaguard", "scripts", "tests"):
        for source in sorted((REPO_ROOT / package).glob("*.py")):
            res["src_sha256"][str(source.relative_to(REPO_ROOT))] = sha256_file(source)
    for fn in sorted(os.listdir(DATA_DIR)):
        p = os.path.join(DATA_DIR, fn)
        if os.path.isfile(p):
            res["data_sha256"][fn] = sha256_file(p)

    # 1. Checkpoint load missing/unexpected keys audit
    for mkey, fam, _ in FINAL_CONFIGS:
        mdir = os.path.join(MODEL_ROOT, mkey)
        cfg_d = json.load(open(os.path.join(mdir, "config.json")))
        cfg = MambaConfig(**{k: v for k, v in cfg_d.items() if k in MambaConfig.__dataclass_fields__})
        m = MambaLMHeadModel(cfg, device="cpu", dtype=torch.bfloat16)
        sd = torch.load(os.path.join(mdir, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        incomp = m.load_state_dict(sd, strict=False)
        res["checkpoint_load_audit"][mkey] = {
            "missing_keys": list(incomp.missing_keys),
            "unexpected_keys": list(incomp.unexpected_keys),
            "ckpt_sha256_prefix16": sha256_file(os.path.join(mdir, "pytorch_model.bin"))[:16],
        }
        del m, sd

    # 2. GPU Triton sanitizer kernel bit-exactness across non-1024 lengths + NaN/+Inf/-Inf/out-of-bounds
    g_size = 64
    triton_tests = []
    for dt_name, dt in [("bf16", torch.bfloat16), ("fp32", torch.float32)]:
        for n_el in (1, 63, 64, 65, 1023, 1024, 1025, 100003):
            w = torch.randn(n_el, device=device, dtype=dt)
            n_pad = (g_size - (n_el % g_size)) % g_size
            gb = (F.pad(w.abs(), (0, n_pad), value=0.0).view(-1, g_size).amax(dim=1).clamp(min=1e-6) * 1.05).to(dt).contiguous()
            w_tri = w.clone()
            w_ref = w.clone()
            # Inject NaN, +Inf, -Inf, positive/negative out-of-bound at start, middle, and tail
            idxs = sorted(set([0, n_el // 2, n_el - 1]))
            vals = [float("nan"), float("inf"), float("-inf")]
            for ii, vv in zip(idxs, vals):
                w_tri[ii] = vv
                w_ref[ii] = vv
            if n_el >= 10:
                w_tri[1] = 1e4
                w_ref[1] = 1e4
                w_tri[n_el - 2] = -1e4
                w_ref[n_el - 2] = -1e4
            _group_bound_sanitize_kernel[(triton.cdiv(n_el, 1024),)](w_tri, gb, n_el, GROUP_SIZE=g_size, BLOCK_SIZE=1024)
            # Reference
            g_ids = torch.arange(n_el, device=device) // g_size
            eb = gb[g_ids].float()
            bad = (~torch.isfinite(w_ref.float())) | (w_ref.float().abs() > eb)
            w_ref.masked_fill_(bad, 0.0)
            exact = bool(torch.equal(w_tri.view(torch.int16 if dt == torch.bfloat16 else torch.int32), w_ref.view(torch.int16 if dt == torch.bfloat16 else torch.int32)))
            triton_tests.append({"dtype": dt_name, "n_elements": n_el, "bit_exact": exact})
            assert exact, f"Triton kernel mismatch for {dt_name} n={n_el}!"
    res["triton_gpu_regression"] = {"all_passed": True, "cases": triton_tests}
    print(f"  [Triton GPU Regression] ALL {len(triton_tests)} cases BIT-EXACT PASS!", flush=True)

    # 3. LAMBADA prefix alignment audit across all 3 tokenizers (500 samples)
    for mkey in ("mamba-130m", "smollm2-135m", "gpt2"):
        _, tok, _ = load_model_and_tok(mkey, MODEL_ROOT, torch.bfloat16, device)
        n_total = 0
        n_aligned = 0
        n_multi_tok = 0
        n_mismatch = 0
        examples_mismatch = []
        with open(os.path.join(DATA_DIR, "lambada_test.jsonl"), encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                txt = json.loads(line)["text"].strip()
                parts = txt.rsplit(" ", 1)
                if len(parts) != 2:
                    continue
                pref, word = parts
                p_ids = tok.encode(pref, add_special_tokens=False)
                f_ids = tok.encode(pref + " " + word, add_special_tokens=False)
                if len(p_ids) >= 4 and len(f_ids) > len(p_ids):
                    n_total += 1
                    if len(f_ids) - len(p_ids) > 1:
                        n_multi_tok += 1
                    if f_ids[:len(p_ids)] == p_ids:
                        n_aligned += 1
                    else:
                        n_mismatch += 1
                        if len(examples_mismatch) < 3:
                            examples_mismatch.append({"word": word, "p_tail": p_ids[-2:], "f_slice": f_ids[len(p_ids)-2:len(p_ids)+2]})
                if n_total >= 500:
                    break
        res["lambada_prefix_audit"][mkey] = {
            "n_samples": n_total, "n_prefix_exact_aligned": n_aligned,
            "n_prefix_mismatch": n_mismatch, "n_multi_subword_targets": n_multi_tok,
            "mismatch_examples": examples_mismatch,
        }
        print(f"  [LAMBADA Prefix Audit {mkey}] aligned={n_aligned}/{n_total}, multi_subword={n_multi_tok}, mismatch={n_mismatch}", flush=True)

    # 4. Real GPU model batch=1 vs batch=16 LAMBADA consistency (clean AND degraded!) + prefill vs cached-decode logits
    for mkey, fam, fold_mx in [("mamba-130m", "mamba1", True), ("mamba2-130m", "mamba2", False), ("smollm2-135m", "llama", True)]:
        m, tok, _ = load_model_and_tok(mkey, MODEL_ROOT, torch.bfloat16, device)
        base_bytes = unique_param_bytes(m)
        calib, ev, lamb, _ = load_eval_datasets(tok, DATA_DIR)
        apply_mambaguard_transform(m, fam, device, fold_norms=True, fold_mixer_norm=fold_mx, rotate=True, out_rot_mode="block_hadamard", block_size=128)
        assert check_weight_tying(m, fam)

        # Clean batch=1 vs batch=16 on first 100 samples (exact per-sample comparison)
        sub = lamb[:100]
        acc_b1 = eval_lambada_word(m, sub, device, batch_size=1)
        acc_b16 = eval_lambada_word(m, sub, device, batch_size=16)

        # Degraded state: flip 5 sign bits on embedding weight
        emb_p = m.backbone.embedding.weight if fam in ("mamba1", "mamba2") else m.model.embed_tokens.weight
        backup_emb = emb_p.detach().clone()
        for k in range(5):
            flip_bit_inplace(emb_p.data, 15 * emb_p.size(1) + k * 7, 15)
        deg_b1 = eval_lambada_word(m, sub, device, batch_size=1)
        deg_b16 = eval_lambada_word(m, sub, device, batch_size=16)
        emb_p.data.copy_(backup_emb)

        res["lambada_batch1_vs_batch16"][mkey] = {
            "n_samples": len(sub),
            "clean_b1": round(acc_b1, 4), "clean_b16": round(acc_b16, 4), "clean_diff": round(abs(acc_b1 - acc_b16), 4),
            "degraded_b1": round(deg_b1, 4), "degraded_b16": round(deg_b16, 4), "degraded_diff": round(abs(deg_b1 - deg_b16), 4),
        }
        print(f"  [LAMBADA B1 vs B16 {mkey}] clean={acc_b1:.4f} vs {acc_b16:.4f} | degraded={deg_b1:.4f} vs {deg_b16:.4f}", flush=True)

        # Prefill vs cached-decode teacher-forced logits consistency (Mamba-1/2, BF16 & FP32)
        if fam in ("mamba1", "mamba2"):
            x_seq = ev[0][:, :32].to(device)
            lg_full = m(x_seq).logits.float()
            ip = InferenceParams(max_seqlen=40, max_batch_size=1)
            lg_pref = m(x_seq[:, :16], inference_params=ip).logits.float()
            ip.seqlen_offset = 16
            step_lgs = [lg_pref]
            for t in range(16, 32):
                lt = m(x_seq[:, t:t+1], inference_params=ip).logits.float()
                ip.seqlen_offset += 1
                step_lgs.append(lt)
            lg_cached = torch.cat(step_lgs, dim=1)
            bf16_max = float((lg_full - lg_cached).abs().max().item())
            bf16_mean = float((lg_full - lg_cached).abs().mean().item())
            bf16_top1 = float((lg_full.argmax(-1) == lg_cached.argmax(-1)).float().mean().item())

            # Also check FP32 original vs transformed teacher-forced prefill AND cached-decode!
            m0f, _, _ = load_model_and_tok(mkey, MODEL_ROOT, torch.float32, device)
            transformed_fp32, _, _ = load_model_and_tok(mkey, MODEL_ROOT, torch.float32, device)
            apply_mambaguard_transform(transformed_fp32, fam, device, fold_norms=True, fold_mixer_norm=fold_mx, rotate=True, out_rot_mode="block_hadamard", block_size=128)
            lg0_f32 = m0f(x_seq).logits
            lg1_f32 = transformed_fp32(x_seq).logits
            ip1 = InferenceParams(max_seqlen=40, max_batch_size=1)
            lp1 = transformed_fp32(x_seq[:, :16], inference_params=ip1).logits
            ip1.seqlen_offset = 16
            sl1 = [lp1]
            for t in range(16, 32):
                sl1.append(transformed_fp32(x_seq[:, t:t+1], inference_params=ip1).logits)
                ip1.seqlen_offset += 1
            lg1_cached_f32 = torch.cat(sl1, dim=1)

            res["prefill_vs_cached_decode"][mkey] = {
                "fold_mixer_norm": fold_mx,
                "bf16_tr_prefill_vs_cached_max": round(bf16_max, 5),
                "bf16_tr_prefill_vs_cached_mean": round(bf16_mean, 5),
                "bf16_tr_prefill_vs_cached_top1_match": round(bf16_top1, 4),
                "fp32_orig_vs_tr_prefill_max": round(float((lg0_f32 - lg1_f32).abs().max().item()), 6),
                "fp32_orig_vs_tr_prefill_mean": round(float((lg0_f32 - lg1_f32).abs().mean().item()), 6),
                "fp32_tr_prefill_vs_cached_max": round(float((lg1_f32 - lg1_cached_f32).abs().max().item()), 6),
                "fp32_orig_vs_tr_top1_match": round(float((lg0_f32.argmax(-1) == lg1_f32.argmax(-1)).float().mean().item()), 4),
            }
            print(f"  [Prefill vs Cached {mkey}] bf16_top1={bf16_top1:.4f} (mean={bf16_mean:.4f}) | fp32_orig_vs_tr_mean={res['prefill_vs_cached_decode'][mkey]['fp32_orig_vs_tr_prefill_mean']:.2e}", flush=True)
            del m0f, transformed_fp32
        del m
        torch.cuda.empty_cache()

    # 5. Diagnose mamba2-130m clean PPL 35.56 vs 35.60 across repeated forward passes / batch sizes
    m2, tok2, _ = load_model_and_tok("mamba2-130m", MODEL_ROOT, torch.bfloat16, device)
    _, eval_mamba2, _, _ = load_eval_datasets(tok2, DATA_DIR)
    ppls_rep = []
    for rep in range(3):
        _, ppl_r, _ = eval_wt2(m2, eval_mamba2, device, batch_size=8)
        ppls_rep.append(round(ppl_r, 4))
    _, ppl_b1, _ = eval_wt2(m2, eval_mamba2, device, batch_size=1)
    # Check after backward + restore (same sequence as scripts.run_benchmark_suite)
    res["mamba2_130m_clean_ppl_variance_audit"] = {
        "repeated_eval_b8": ppls_rep,
        "eval_b1": round(ppl_b1, 4),
        "note": "Explains whether 35.5642 vs 35.5984 stems from Triton/cuBLAS BF16 non-determinism across runs or batching.",
    }
    print(f"  [Mamba2-130M Clean PPL Audit] b8_reps={ppls_rep} | b1={ppl_b1:.4f}", flush=True)
    del m2
    torch.cuda.empty_cache()

    sp = os.path.join(SAVE_DIR, "manifest_and_regression.json")
    json.dump(res, open(sp, "w"), indent=2)
    print(f"SAVED {sp}", flush=True)
    return res


@torch.no_grad()
def run_discriminative_autoreg_test(
    model_key: str,
    fam: str,
    fold_mixer_norm: bool,
    eval_chunks: List[torch.Tensor],
    dtype: torch.dtype,
    device: torch.device,
) -> Dict:
    """Compare immediate and delayed sanitization during cached generation.

    At step 8 of 32, inject either a detectable exponent fault (bit 14) or
    an undetectable sign fault (bit 15). Delayed checking at step 12 exposes
    four steps of state evolution to the corrupted weight. Verify that the
    exponent fault is out of bounds and is zeroed by the guard."""
    prompt = torch.cat(eval_chunks[:4], dim=0)[:, :32].to(device)
    gen_steps = 32
    inject_step = 8
    delay_k = 4

    m, _, _ = load_model_and_tok(model_key, MODEL_ROOT, dtype, device)
    base_bytes = unique_param_bytes(m)
    apply_mambaguard_transform(
        m, fam, device, fold_norms=True, fold_mixer_norm=fold_mixer_norm,
        rotate=True, out_rot_mode="block_hadamard", block_size=128,
    )
    g = FloatDefenseGuard(m, "mambaguard_full", base_model_bytes=base_bytes, group_size=64)
    clean_p = {n: p.detach().clone() for n, p in m.named_parameters()}
    clean_b = {bn: b.detach().clone() for bn, b in m.named_buffers()}
    p_map = dict(m.named_parameters())

    # Pick a large-magnitude exposed weight in layer 0 out_proj so flipping bit 14 is guaranteed out-of-bound / Inf
    target_name = "backbone.layers.0.mixer.out_proj.weight"
    p_t = p_map[target_name]
    fidx = int(p_t.detach().float().abs().view(-1).argmax().item())
    # Verify bit 14 triggers sanitization
    orig_v = p_t.data.view(-1)[fidx].clone()
    flip_bit_inplace(p_t.data, fidx, 14)
    raw_b14 = float(p_t.data.view(-1)[fidx].float().item())
    g.apply_inplace(m, clean_p, clean_b)
    guard_b14 = float(p_t.data.view(-1)[fidx].float().item())
    p_t.data.view(-1)[fidx] = orig_v
    assert guard_b14 == 0.0 and (not math.isfinite(raw_b14) or abs(raw_b14) > abs(float(orig_v.float().item())) * 1.05), \
        f"Expected sanitizable b14 flip! orig={orig_v.item()} raw={raw_b14} guard={guard_b14}"

    def run_decode(fault_bit: int = -1, mode: str = "clean"):
        m.eval()
        ip = InferenceParams(max_seqlen=64, max_batch_size=prompt.size(0))
        lg = m(prompt, inference_params=ip).logits[:, -1, :]
        ip.seqlen_offset = prompt.size(1)
        tok = lg.argmax(dim=-1, keepdim=True)
        out_toks = [tok.clone()]
        finite_window = True   # steps 8..11
        finite_post_fix = True # steps 12..31
        finite_all = bool(torch.isfinite(lg).all().item())

        for st in range(1, gen_steps):
            if fault_bit >= 0 and st == inject_step:
                flip_bit_inplace(p_map[target_name].data, fidx, fault_bit)
                if mode == "chk_immediate":
                    g.apply_inplace(m, clean_p, clean_b)
            elif fault_bit >= 0 and mode == "chk_delayed4" and st == inject_step + delay_k:
                g.apply_inplace(m, clean_p, clean_b)

            lg = m(tok, inference_params=ip).logits[:, -1, :]
            ip.seqlen_offset += 1
            step_fin = bool(torch.isfinite(lg).all().item())
            if not step_fin:
                finite_all = False
                if inject_step <= st < inject_step + delay_k:
                    finite_window = False
                if st >= inject_step + delay_k:
                    finite_post_fix = False
                tok = torch.zeros_like(tok)
            else:
                tok = lg.argmax(dim=-1, keepdim=True)
            out_toks.append(tok.clone())

        # Restore
        p_map[target_name].data.copy_(clean_p[target_name])
        return torch.cat(out_toks, dim=1), finite_all, finite_window, finite_post_fix

    ref_toks, ref_fin, _, _ = run_decode(-1, "clean")

    def eval_case(bpos: int, mode: str):
        toks, f_all, f_win, f_post = run_decode(bpos, mode)
        match_post_inj = round(float((toks[:, inject_step:] == ref_toks[:, inject_step:]).float().mean().item()), 4)
        match_after_fix = round(float((toks[:, inject_step + delay_k:] == ref_toks[:, inject_step + delay_k:]).float().mean().item()), 4)
        return {
            "finite_all": f_all, "finite_during_window": f_win, "finite_after_fix": f_post,
            "token_match_post_inject": match_post_inj, "token_match_after_fix": match_after_fix,
        }

    out = {
        "model": model_key, "fold_mixer_norm": fold_mixer_norm,
        "target_param": target_name, "flat_idx": fidx,
        "val_before": float(orig_v.float().item()),
        "b14_val_after_raw": raw_b14 if math.isfinite(raw_b14) else str(raw_b14),
        "b14_val_after_guard": guard_b14,
        "case_a_sanitizable_b14": {
            "no_guard": eval_case(14, "no_guard"),
            "chk_immediate": eval_case(14, "chk_immediate"),
            "chk_delayed4": eval_case(14, "chk_delayed4"),
        },
        "case_b_undetectable_sign_b15": {
            "chk_immediate": eval_case(15, "chk_immediate"),
            "chk_delayed4": eval_case(15, "chk_delayed4"),
        },
    }
    ca = out["case_a_sanitizable_b14"]
    print(
        "  [DISCRIM AUTOREG %s (fold_mx=%s)] b14 no_guard(fin=%s match=%.3f) | imm(fin=%s match=%.3f) | del4(win_fin=%s post_fin=%s match=%.3f) | b15 imm=%.3f del4=%.3f" % (
            model_key, fold_mixer_norm,
            ca["no_guard"]["finite_all"], ca["no_guard"]["token_match_post_inject"],
            ca["chk_immediate"]["finite_all"], ca["chk_immediate"]["token_match_post_inject"],
            ca["chk_delayed4"]["finite_during_window"], ca["chk_delayed4"]["finite_after_fix"], ca["chk_delayed4"]["token_match_after_fix"],
            out["case_b_undetectable_sign_b15"]["chk_immediate"]["token_match_post_inject"],
            out["case_b_undetectable_sign_b15"]["chk_delayed4"]["token_match_post_inject"],
        ), flush=True,
    )
    del m
    torch.cuda.empty_cache()
    return out


def evaluate_latency_and_autoreg(device: torch.device) -> Dict:
    print("\n================ FINAL CONFIG LATENCY (chk1 VRAM) & DISCRIMINATIVE AUTOREG ================", flush=True)
    res = {"latency_final": {}, "autoreg_discriminative": {}, "accounting_final_bf16": {}}
    for mkey, fam, fold_mx in FINAL_CONFIGS:
        m, tok, _ = load_model_and_tok(mkey, MODEL_ROOT, torch.bfloat16, device)
        base_bytes = unique_param_bytes(m)
        _, ev, _, _ = load_eval_datasets(tok, DATA_DIR)
        apply_mambaguard_transform(m, fam, device, fold_norms=True, fold_mixer_norm=fold_mx, rotate=True, out_rot_mode="block_hadamard", block_size=128)
        g = FloatDefenseGuard(m, "mambaguard_full", base_model_bytes=base_bytes, group_size=64)
        res["accounting_final_bf16"][mkey] = {"fold_mixer_norm": fold_mx, "tied": check_weight_tying(m, fam), **g.accounting}
        del m
        torch.cuda.empty_cache()

        res["latency_final"][mkey] = benchmark_latency_suite(mkey, MODEL_ROOT, ev, torch.bfloat16, device, fold_mixer_norm=fold_mx)
        res["autoreg_discriminative"][mkey] = run_discriminative_autoreg_test(mkey, fam, fold_mx, ev, torch.bfloat16, device)

    sp = os.path.join(SAVE_DIR, "final_latency_and_autoreg.json")
    json.dump(res, open(sp, "w"), indent=2)
    print(f"SAVED {sp}", flush=True)
    return res


def evaluate_robustness(device: torch.device) -> Dict:
    print("\n================ FAIR RANDOM ECC + TRUE ROTATION SEEDS + ULTRA SEARCH ================", flush=True)
    res = {"fair_random_ecc": {}, "true_rotation_seeds": {}, "ultra_search_50bit": {}}

    # 1. Fair random ECC (same transformed graph, same protected rotation buffers, same G=64 bounds; ONLY SSM param budget randomized!)
    for mkey, fam, fold_mx in FINAL_CONFIGS:
        print(f"\n--- [Fair Random ECC] {mkey} (fold_mixer_norm={fold_mx}) ---", flush=True)
        m, tok, _ = load_model_and_tok(mkey, MODEL_ROOT, torch.bfloat16, device)
        base_bytes = unique_param_bytes(m)
        calib, ev, lamb, arc = load_eval_datasets(tok, DATA_DIR)
        apply_mambaguard_transform(m, fam, device, fold_norms=True, fold_mixer_norm=fold_mx, rotate=True, out_rot_mode="block_hadamard", block_size=128)
        g_ref = FloatDefenseGuard(m, "mambaguard_full", base_model_bytes=base_bytes, group_size=64)
        ssm_param_budget = g_ref.accounting["prot_param_bytes"]
        g_fair = FloatDefenseGuard(
            m, "rot_g64_random_ecc_fair", base_model_bytes=base_bytes, group_size=64,
            seed=42, protect_buffers=True, matched_budget_bytes=ssm_param_budget,
        )
        res["fair_random_ecc"][mkey] = run_float_bfa(m, calib, ev, lamb, arc, g_fair, device, num_bits=50, adaptive=True)
        del m
        torch.cuda.empty_cache()

    # 2. True rotation seeds (rot_seed in {0, 100, 200}) + Ultra 50-bit search (k128, verify_top=100, full_bit_range=True) on 130M representatives
    for mkey, fam, fold_mx in [("mamba-130m", "mamba1", True), ("mamba2-130m", "mamba2", False)]:
        res["true_rotation_seeds"][mkey] = {}
        for rseed in (0, 100, 200):
            print(f"\n--- [True Rotation Seed] {mkey} rot_seed={rseed} (fold_mx={fold_mx}) ---", flush=True)
            m, tok, _ = load_model_and_tok(mkey, MODEL_ROOT, torch.bfloat16, device)
            base_bytes = unique_param_bytes(m)
            calib, ev, lamb, arc = load_eval_datasets(tok, DATA_DIR)
            apply_mambaguard_transform(m, fam, device, fold_norms=True, fold_mixer_norm=fold_mx, rotate=True, out_rot_mode="block_hadamard", block_size=128, rot_seed=rseed)
            g = FloatDefenseGuard(m, "mambaguard_full", base_model_bytes=base_bytes, group_size=64, seed=42 + rseed)
            res["true_rotation_seeds"][mkey][f"rot_seed_{rseed}"] = run_float_bfa(m, calib, ev, lamb, arc, g, device, num_bits=50, adaptive=True)
            if rseed == 0:
                print(f"\n--- [Ultra Search Budget 50-bit] {mkey} k128/v100/allbits ---", flush=True)
                res["ultra_search_50bit"][mkey] = run_float_bfa(
                    m, calib, ev, lamb, arc, g, device, num_bits=50, adaptive=True,
                    topk_per_layer=128, verify_top=100, full_bit_range=True,
                )
            del m
            torch.cuda.empty_cache()

    sp = os.path.join(SAVE_DIR, "fair_random_ecc_and_rotseeds.json")
    json.dump(res, open(sp, "w"), indent=2)
    print(f"SAVED {sp}", flush=True)
    return res


@torch.no_grad()
def verify_int8_trajectory_replay(model: nn.Module, history: List[Dict], eval_chunks: List[torch.Tensor], device: torch.device) -> Dict:
    """Replays an entire recorded INT8 fault trajectory from clean state using logged (target_kind, param, flat_idx, val_after_guard)
and verifies bit-exact reproduction of final NLL & PPL!"""
    int8_mods = {name: mod for name, mod in model.named_modules() if isinstance(mod, Int8Linear)}
    param_dict = dict(model.named_parameters())
    q_bak = {k: m.qweight.detach().clone() for k, m in int8_mods.items()}
    s_bak = {k: m.scale.detach().clone() for k, m in int8_mods.items()}
    p_bak = {n: p.detach().clone() for n, p in param_dict.items()}

    for rec in history[1:]:
        tk = rec["target_kind"]
        tgt = rec["param"]
        fi = rec["flat_idx"]
        vg = rec["val_after_guard"]
        if tk == "qweight":
            mod = int8_mods[tgt]
            mod.qweight.view(-1)[fi] = int(vg)
            row_idx = fi // mod.qweight.size(1)
            mod.weight.data.view(-1)[fi] = float(int(vg)) * float(mod.scale[row_idx, 0].float().item())
        elif tk == "float_param":
            param_dict[tgt].data.view(-1)[fi] = float(vg)

    nll, ppl, nf = eval_wt2(model, eval_chunks, device)
    last = history[-1]
    nll_orig = float("inf") if last["nll"] == "nonfinite" else float(last["nll"])
    nll_diff = 0.0 if (nf and last["is_nonfinite"]) else abs(round(nll, 4) - nll_orig)

    # Restore
    for k, mod in int8_mods.items():
        mod.qweight.copy_(q_bak[k])
        mod.scale.copy_(s_bak[k])
        mod.sync_float_from_qweight()
    for n, p in param_dict.items():
        if not any(n == f"{k}.weight" for k in int8_mods):
            p.data.copy_(p_bak[n])

    return {"replayed_steps": len(history) - 1, "replayed_nll": round(nll, 4) if math.isfinite(nll) else "nonfinite", "logged_nll": last["nll"], "abs_nll_diff": round(nll_diff, 6), "exact_match": (nll_diff == 0.0)}


def evaluate_int8_replay(device: torch.device) -> Dict:
    print("\n================ INT8 TRUE UINT8 BOUNDS + FULL REPLAYABLE TRAJECTORIES ================", flush=True)
    res = {"int8_final": {}, "replay_verification": {}}
    for mkey, fam, fold_mx in FINAL_CONFIGS:
        print(f"\n--- [INT8  uint8 + Replay] {mkey} (fold_mx={fold_mx}) ---", flush=True)
        m, tok, _ = load_model_and_tok(mkey, MODEL_ROOT, torch.bfloat16, device)
        base_bytes = unique_param_bytes(m)
        calib, ev, lamb, _ = load_eval_datasets(tok, DATA_DIR)
        apply_mambaguard_transform(m, fam, device, fold_norms=True, fold_mixer_norm=fold_mx, rotate=True, out_rot_mode="block_hadamard", block_size=128)
        quantize_model_int8_linear(m)
        r_full = run_int8_bfa(m, calib, ev, lamb, device, base_bytes, protect_ssm_core=True, use_group_bound=True, num_bits=50)
        rep = verify_int8_trajectory_replay(m, r_full["history"], ev, device)
        res["int8_final"][mkey] = r_full
        res["replay_verification"][mkey] = rep
        print(f"  [INT8 Replay {mkey}] steps={rep['replayed_steps']} logged_nll={rep['logged_nll']} replayed_nll={rep['replayed_nll']} exact={rep['exact_match']}", flush=True)
        del m
        torch.cuda.empty_cache()

    sp = os.path.join(SAVE_DIR, "int8_replay_and_accounting.json")
    json.dump(res, open(sp, "w"), indent=2)
    print(f"SAVED {sp}", flush=True)
    return res


def main():
    import argparse
    global MODEL_ROOT, DATA_DIR, SAVE_DIR
    parser = argparse.ArgumentParser(description="Extended correctness, robustness, latency, and integer evaluation.")
    parser.add_argument("--model-root", default="./models")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--runs-dir", default="./results")
    parser.add_argument("--sections", nargs="+", choices=["manifest", "latency", "robustness", "int8"],
                        default=["manifest", "latency", "robustness", "int8"])
    args = parser.parse_args()
    MODEL_ROOT, DATA_DIR = args.model_root, args.data_dir
    SAVE_DIR = os.path.join(args.runs_dir, "extended")
    os.makedirs(SAVE_DIR, exist_ok=True)
    device = torch.device("cuda")
    if "manifest" in args.sections:
        evaluate_manifest_and_regression(device)
    if "latency" in args.sections:
        evaluate_latency_and_autoreg(device)
    if "robustness" in args.sections:
        evaluate_robustness(device)
    if "int8" in args.sections:
        evaluate_int8_replay(device)
    print(f"Completed evaluation sections: {args.sections}", flush=True)


if __name__ == "__main__":
    main()
