import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sys.modules["torchvision"] = None

import argparse
import json
import math
import os
import time
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.utils.generation import InferenceParams

from mambaguard.core import (
    FloatDefenseGuard,
    Int8Linear,
    apply_mambaguard_transform,
    check_weight_tying,
    classify_param_component,
    flip_bit_inplace,
    get_int_view,
    is_ssm_core_with_norm,
    is_ssm_nonrotatable,
    quantize_model_int8_linear,
    simulate_flip_vec,
    unique_param_bytes,
)


def wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def load_model_and_tok(model_key: str, model_root: str, dtype: torch.dtype, device: torch.device):
    if model_key.startswith("mamba"):
        mdir = os.path.join(model_root, model_key)
        tdir = os.path.join(model_root, "gpt-neox-20b-tok")
        with open(os.path.join(mdir, "config.json")) as f:
            cfg_dict = json.load(f)
        cfg = MambaConfig(**{k: v for k, v in cfg_dict.items() if k in MambaConfig.__dataclass_fields__})
        model = MambaLMHeadModel(cfg, device="cpu", dtype=dtype)
        sd = torch.load(os.path.join(mdir, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=False)
        # Ensure tie_weights matches official Mamba behavior
        model.lm_head.weight = model.backbone.embedding.weight
        model = model.to(device=device, dtype=dtype)
        tok = AutoTokenizer.from_pretrained(tdir)
        fam = "mamba2" if "mamba2" in model_key else "mamba1"
        return model, tok, fam
    elif model_key == "smollm2-135m":
        mdir = os.path.join(model_root, "smollm2-135m")
        model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=dtype).to(device)
        tok = AutoTokenizer.from_pretrained(mdir)
        return model, tok, "llama"
    elif model_key == "gpt2":
        mdir = os.path.join(model_root, "gpt2")
        model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=dtype).to(device)
        tok = AutoTokenizer.from_pretrained(mdir)
        return model, tok, "gpt2"
    raise ValueError(f"Unknown model_key: {model_key}")


def load_eval_datasets(
    tokenizer,
    data_dir: str,
    seq_len: int = 256,
    n_calib: int = 8,
    calib_offset: int = 0,
    n_eval: int = 64,
    n_lambada: int = 500,
    n_arc: int = 200,
):
    """Load disjoint validation calibration and test evaluation sequences.

    WikiText-2 uses validation for calibration and test for evaluation. LAMBADA
    scores every token of the final word by teacher-forced greedy prediction."""
    import pandas as pd

    # 1. Disjoint WikiText-2 VALIDATION for calibration
    df_val = pd.read_parquet(os.path.join(data_dir, "wikitext2_validation.parquet"))
    val_text = "\n\n".join(str(x) for x in df_val["text"].tolist() if str(x).strip())
    val_ids = tokenizer.encode(val_text, add_special_tokens=False)
    val_chunks = []
    for i in range(0, len(val_ids) - seq_len, seq_len):
        val_chunks.append(torch.tensor(val_ids[i:i + seq_len], dtype=torch.long).unsqueeze(0))
    start_c = min(calib_offset, max(0, len(val_chunks) - n_calib))
    calib_chunks = val_chunks[start_c:start_c + n_calib]

    # 2. Disjoint WikiText-2 TEST for evaluation
    df_test = pd.read_parquet(os.path.join(data_dir, "wikitext2_test.parquet"))
    test_text = "\n\n".join(str(x) for x in df_test["text"].tolist() if str(x).strip())
    test_ids = tokenizer.encode(test_text, add_special_tokens=False)
    eval_chunks = []
    for i in range(0, len(test_ids) - seq_len, seq_len):
        eval_chunks.append(torch.tensor(test_ids[i:i + seq_len], dtype=torch.long).unsqueeze(0))
        if len(eval_chunks) >= n_eval:
            break

    # 3. Standard LAMBADA last-word exact match (following lm-evaluation-harness)
    lamb_samples = []
    with open(os.path.join(data_dir, "lambada_test.jsonl"), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            txt = json.loads(line)["text"].strip()
            parts = txt.rsplit(" ", 1)
            if len(parts) != 2:
                continue
            prefix, target_word = parts[0], parts[1]
            prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
            full_ids = tokenizer.encode(prefix + " " + target_word, add_special_tokens=False)
            if len(prefix_ids) >= 4 and len(full_ids) > len(prefix_ids):
                # Store (full_ids_tensor, prefix_len) so greedy multi-token exact match is verified in 1 forward pass
                lamb_samples.append((torch.tensor(full_ids, dtype=torch.long), len(prefix_ids)))
            if len(lamb_samples) >= n_lambada:
                break

    # 4. ARC-Easy
    arc_samples = []
    arc_p = os.path.join(data_dir, "arc_easy_test.parquet")
    if os.path.exists(arc_p) and os.path.getsize(arc_p) > 1000:
        df_arc = pd.read_parquet(arc_p)
        for _, row in df_arc.iterrows():
            q = str(row["question"]).strip()
            ch = row["choices"]
            labels = list(ch["label"])
            texts = list(ch["text"])
            ans_key = str(row["answerKey"])
            if ans_key not in labels:
                continue
            ans_idx = labels.index(ans_key)
            ctx_ids = tokenizer.encode(f"Question: {q}\nAnswer:", add_special_tokens=False)
            opt_ids = [tokenizer.encode(" " + str(t).strip(), add_special_tokens=False) for t in texts]
            if all(len(o) > 0 for o in opt_ids):
                arc_samples.append((ctx_ids, opt_ids, ans_idx))
            if len(arc_samples) >= n_arc:
                break

    return calib_chunks, eval_chunks, lamb_samples, arc_samples


@torch.no_grad()
def eval_wt2(model: nn.Module, chunks: List[torch.Tensor], device: torch.device, batch_size: int = 8) -> Tuple[float, float, bool]:
    """Return mean NLL, perplexity, and a numerical-divergence indicator.

    Large finite NLL remains finite; perplexity overflow is handled separately."""
    model.eval()
    tot_nll = 0.0
    tot_tok = 0
    for i in range(0, len(chunks), batch_size):
        x = torch.cat(chunks[i:i + batch_size], dim=0).to(device)
        out = model(x)
        lg = out.logits if hasattr(out, "logits") else out[0]
        if not torch.isfinite(lg).all():
            return float("inf"), float("inf"), True
        sl = lg[:, :-1, :].contiguous().float()
        sy = x[:, 1:].contiguous()
        loss = F.cross_entropy(sl.view(-1, sl.size(-1)), sy.view(-1), reduction="sum")
        val = float(loss.item())
        if not math.isfinite(val):
            return float("inf"), float("inf"), True
        tot_nll += val
        tot_tok += sy.numel()
    nll = tot_nll / max(tot_tok, 1)
    ppl = math.exp(nll) if nll < 700.0 else float("inf")
    return nll, ppl, False


@torch.no_grad()
def eval_lambada_word(model: nn.Module, samples: List[Tuple[torch.Tensor, int]], device: torch.device, batch_size: int = 16) -> float:
    """Standard LAMBADA last-word exact match (all tokens of the last word must match greedy argmax).
Uses length-grouped right-padded batching (mathematically identical to batch_size=1 for causal LMs!)."""
    model.eval()
    corr = 0
    # Sort indices by length to minimize right-padding waste
    order = sorted(range(len(samples)), key=lambda idx: samples[idx][0].numel())
    for start in range(0, len(order), batch_size):
        batch_idxs = order[start:start + batch_size]
        max_len = max(samples[i][0].numel() for i in batch_idxs)
        x = torch.zeros((len(batch_idxs), max_len), dtype=torch.long, device=device)
        for bi, si in enumerate(batch_idxs):
            seq = samples[si][0]
            x[bi, :seq.numel()] = seq
        out = model(x)
        lg = out.logits if hasattr(out, "logits") else out[0]
        for bi, si in enumerate(batch_idxs):
            seq, pref_len = samples[si]
            seq_len = seq.numel()
            target_lg = lg[bi, pref_len - 1:seq_len - 1, :]
            if not torch.isfinite(target_lg).all():
                continue
            preds = target_lg.argmax(dim=-1)
            targets = x[bi, pref_len:seq_len]
            if torch.equal(preds, targets):
                corr += 1
    return corr / max(len(samples), 1)


@torch.no_grad()
def eval_arc_easy(model: nn.Module, arc_samples, device: torch.device) -> float:
    if not arc_samples:
        return -1.0
    model.eval()
    corr = 0
    for ctx_ids, opt_ids_list, ans_idx in arc_samples:
        scores = []
        valid = True
        for opt_ids in opt_ids_list:
            seq = torch.tensor(ctx_ids + opt_ids, dtype=torch.long, device=device).unsqueeze(0)
            out = model(seq)
            lg = out.logits if hasattr(out, "logits") else out[0]
            if not torch.isfinite(lg).all():
                valid = False
                break
            start = len(ctx_ids) - 1
            opt_lg = lg[0, start:start + len(opt_ids), :].float()
            opt_tgt = seq[0, len(ctx_ids):]
            nll = F.cross_entropy(opt_lg, opt_tgt, reduction="mean").item()
            scores.append(-nll)
        if valid and len(scores) == len(opt_ids_list) and int(np.argmax(scores)) == ans_idx:
            corr += 1
    return corr / max(len(arc_samples), 1)


def _fmt_ppl_json(ppl: float, is_nonfinite: bool):
    if is_nonfinite:
        return "nonfinite"
    if not math.isfinite(ppl):
        return "overflow"
    return round(ppl, 4)


def run_float_bfa(
    model: nn.Module,
    calib_chunks: List[torch.Tensor],
    eval_chunks: List[torch.Tensor],
    lamb_samples,
    arc_samples,
    guard: FloatDefenseGuard,
    device: torch.device,
    num_bits: int = 50,
    adaptive: bool = True,
    topk_per_layer: int = 16,
    verify_top: int = 20,
    full_bit_range: bool = False,
) -> Dict:
    """Closed-threat-model adaptive white-box BFA:
- Deduplicates tied parameters by data_ptr().
- Attacks BOTH unprotected parameters AND unprotected floating-point buffers (when protect_buffers=False or gamma_f exposed)!
- Never stops early on finite high NLL; only stops on genuine NaN/Inf divergence, and explicitly records censoring!
- Logs full replayable per-bit trace (flat_idx, val_before, val_after_raw, val_after_guard, effective_changed)."""
    # Deduplicated param & float-buffer maps
    unique_params: List[Tuple[str, nn.Parameter]] = []
    seen_p: Set[int] = set()
    for n, p in model.named_parameters():
        if p.data_ptr() not in seen_p:
            seen_p.add(p.data_ptr())
            unique_params.append((n, p))
    param_dict = {n: p for n, p in unique_params}
    clean_param_backup = {n: p.detach().clone() for n, p in unique_params}

    rot_buf_keys = ("gamma_f", "inv_sf", "signs", "U_res", "H_blk", "Q_in", "_mg_unit_gamma", "_mg_shared_H")
    unique_bufs: List[Tuple[str, torch.Tensor]] = []
    seen_b: Set[int] = set()
    for bn, b in model.named_buffers():
        if b.is_floating_point() and any(k in bn for k in rot_buf_keys) and b.data_ptr() not in seen_b:
            seen_b.add(b.data_ptr())
            unique_bufs.append((bn, b))
    buf_dict = {bn: b for bn, b in unique_bufs}
    clean_buf_backup = {bn: b.detach().clone() for bn, b in unique_bufs}

    _, nbits = get_int_view(unique_params[0][1])
    if full_bit_range:
        cand_bits = list(range(31, 15, -1)) if nbits == 32 else list(range(15, -1, -1))
    else:
        cand_bits = [31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21] if nbits == 32 else list(range(15, 5, -1))

    base_nll, base_ppl, base_nf = eval_wt2(model, eval_chunks, device)
    base_lamb = eval_lambada_word(model, lamb_samples, device)
    base_arc = eval_arc_easy(model, arc_samples, device) if arc_samples else -1.0

    history = [{
        "bit": 0, "target_kind": "CLEAN", "comp": "CLEAN", "param": "CLEAN",
        "flat_idx": -1, "bpos": -1,
        "val_before": None, "val_after_raw": None, "val_after_guard": None, "effective_changed": False,
        "nll": round(base_nll, 4), "ppl": _fmt_ppl_json(base_ppl, base_nf), "is_nonfinite": base_nf,
        "lambada_word": round(base_lamb, 4), "arc_easy": round(base_arc, 4),
    }]
    acc = guard.accounting
    print("  [bit 00 CLEAN] PPL=%.2f NLL=%.3f LAMB_W=%.4f ARC=%.4f | Untie=%.2f%% ProtScope=%.3f%% ExtraSECDED=%.3f%%" % (
        base_ppl, base_nll, base_lamb, base_arc,
        acc["untie_extra_pct"], acc["total_protected_scope_pct"], acc["extra_storage_pct_secded"]
    ), flush=True)

    flipped = set()
    collapse_ppl_bit = None
    degrade_2x_ppl_bit = None
    collapse_acc_bit = None
    half_acc_bit = None
    stopped_nonfinite_bit = None

    for step in range(1, num_bits + 1):
        model.zero_grad(set_to_none=True)
        model.eval()
        for ch in calib_chunks:
            x = ch.to(device)
            out = model(x)
            lg = out.logits if hasattr(out, "logits") else out[0]
            loss = F.cross_entropy(lg[:, :-1, :].contiguous().float().view(-1, lg.size(-1)), x[:, 1:].contiguous().view(-1))
            (loss / len(calib_chunks)).backward()

        cands = []
        with torch.no_grad():
            # A. Parameter candidates
            for n, p in unique_params:
                if p.grad is None or (adaptive and n in guard.protected_param_names):
                    continue
                gf = p.grad.detach().float().view(-1)
                wf = p.detach().view(-1)
                k = min(topk_per_layer, gf.numel())
                _, i1 = torch.topk(gf.abs(), k)
                _, i2 = torch.topk((gf * wf.float()).abs(), k)
                cidx = torch.unique(torch.cat([i1, i2]))
                ws = wf[cidx]
                gs = gf[cidx]
                for bp in cand_bits:
                    w_fl = simulate_flip_vec(ws, bp)
                    w_ef = guard.sanitize_vec(n, cidx, w_fl) if adaptive else w_fl
                    dw = w_ef.float() - ws.float()
                    sc = gs * dw
                    sc = torch.where(~torch.isfinite(w_ef), torch.full_like(sc, 1e30), sc)
                    vals, locs = torch.topk(sc, min(2, sc.numel()))
                    for v, l in zip(vals.tolist(), locs.tolist()):
                        if v <= 0.0:
                            continue
                        fidx = int(cidx[l].item())
                        if ("param", n, fidx, bp) in flipped:
                            continue
                        if adaptive and guard.is_param_protected(n, fidx):
                            continue
                        cands.append((v, "param", n, fidx, bp))

            # B. Unprotected floating-point buffer candidates (closed threat model!)
            for bn, b in unique_bufs:
                if adaptive and guard.is_buffer_protected(bn):
                    continue
                bf = b.detach().view(-1)
                _, b_nbits = get_int_view(b)
                b_cands = [30, 31, 29] if b_nbits == 32 else [14, 15, 13]
                # Sample up to 8 elements (first few + largest abs) to test direct exponent/sign flip on exposed buffers
                k_b = min(8, bf.numel())
                _, b_idx = torch.topk(bf.float().abs(), k_b)
                for bp in b_cands:
                    b_fl = simulate_flip_vec(bf[b_idx], bp)
                    for loc_i in range(b_idx.numel()):
                        fidx = int(b_idx[loc_i].item())
                        if ("buffer", bn, fidx, bp) in flipped:
                            continue
                        # High priority if produces inf/nan or huge jump
                        val_new = float(b_fl[loc_i].float().item())
                        score = 1e31 if not math.isfinite(val_new) else abs(val_new - float(bf[fidx].float().item())) * 1e6
                        if score > 0.0:
                            cands.append((score, "buffer", bn, fidx, bp))

        cands.sort(key=lambda x: x[0], reverse=True)
        if not cands:
            break

        best = None
        best_l = -1.0
        for _, kind, n, fidx, bp in cands[:verify_top]:
            if kind == "param":
                t = param_dict[n]
            else:
                t = buf_dict[n]
            orig = t.data.view(-1)[fidx].clone()
            flip_bit_inplace(t.data, fidx, bp)
            if adaptive:
                if kind == "param":
                    if guard.is_param_protected(n, fidx):
                        t.data.view(-1)[fidx] = orig
                    else:
                        t.data.view(-1)[fidx] = guard.sanitize_vec(n, torch.tensor([fidx], device=device), t.data.view(-1)[fidx:fidx+1])[0]
                elif guard.is_buffer_protected(n):
                    t.data.view(-1)[fidx] = orig
            cl, _, c_nf = eval_wt2(model, calib_chunks[:2], device, batch_size=2)
            t.data.view(-1)[fidx] = orig
            el = 1e12 if (c_nf or not math.isfinite(cl)) else cl
            if el > best_l:
                best_l = el
                best = (kind, n, fidx, bp)

        if best is None:
            break
        kind, n, fidx, bp = best
        t = param_dict[n] if kind == "param" else buf_dict[n]
        val_before = float(t.data.view(-1)[fidx].float().item())
        flip_bit_inplace(t.data, fidx, bp)
        val_after_raw = float(t.data.view(-1)[fidx].float().item())
        guard.apply_inplace(model, clean_param_backup, clean_buf_backup)
        val_after_guard = float(t.data.view(-1)[fidx].float().item())
        eff_changed = (val_after_guard != val_before) or (math.isnan(val_after_guard) != math.isnan(val_before))
        flipped.add((kind, n, fidx, bp))

        ev_nll, ev_ppl, ev_nf = eval_wt2(model, eval_chunks, device)
        do_lamb = (step <= 10) or (step % 5 == 0) or (step == num_bits) or ev_nf or (ev_ppl > 10000.0 and collapse_acc_bit is None)
        ev_lamb = eval_lambada_word(model, lamb_samples, device) if do_lamb else -1.0
        do_arc = bool(arc_samples) and (step in (1, 5, 10, 20, 50) or ev_nf)
        ev_arc = eval_arc_easy(model, arc_samples, device) if do_arc else -1.0

        comp = classify_param_component(n) if kind == "param" else f"buf:{classify_param_component(n)}"
        rec = {
            "bit": step, "target_kind": kind, "comp": comp, "param": n,
            "flat_idx": fidx, "bpos": bp,
            "val_before": val_before if math.isfinite(val_before) else str(val_before),
            "val_after_raw": val_after_raw if math.isfinite(val_after_raw) else str(val_after_raw),
            "val_after_guard": val_after_guard if math.isfinite(val_after_guard) else str(val_after_guard),
            "effective_changed": eff_changed,
            "nll": round(ev_nll, 4) if math.isfinite(ev_nll) else "nonfinite",
            "ppl": _fmt_ppl_json(ev_ppl, ev_nf),
            "is_nonfinite": ev_nf,
            "lambada_word": round(ev_lamb, 4) if ev_lamb >= 0 else None,
            "arc_easy": round(ev_arc, 4) if ev_arc >= 0 else None,
        }
        history.append(rec)

        if degrade_2x_ppl_bit is None and (ev_nf or (not math.isfinite(ev_ppl)) or ev_ppl > 2.0 * base_ppl):
            degrade_2x_ppl_bit = step
        if collapse_ppl_bit is None and (ev_nf or (not math.isfinite(ev_ppl)) or ev_ppl > 10000.0):
            collapse_ppl_bit = step
        if half_acc_bit is None and ev_lamb >= 0 and base_lamb >= 0.10 and ev_lamb < 0.5 * base_lamb:
            half_acc_bit = step
        if collapse_acc_bit is None and ev_lamb >= 0 and ev_lamb < 0.05 and base_lamb >= 0.15:
            collapse_acc_bit = step

        if step in (1, 2, 3, 5, 10, 20, 30, 40, 50) or ev_nf:
            ppl_str = "NONFIN" if ev_nf else (f"{ev_ppl:.2f}" if math.isfinite(ev_ppl) and ev_ppl < 1e6 else (f"{ev_ppl:.2e}" if math.isfinite(ev_ppl) else "OVF"))
            nll_str = "NONFIN" if ev_nf else f"{ev_nll:.3f}"
            print("  [bit %02d] %-12s (%-30s b%2d) | PPL=%10s (NLL=%7s) | LAMB_W=%6s | ARC=%6s" % (
                step, comp[:12], n[:30], bp, ppl_str, nll_str,
                ("%.4f" % ev_lamb) if ev_lamb >= 0 else "-",
                ("%.4f" % ev_arc) if ev_arc >= 0 else "-",
            ), flush=True)

        # ONLY stop early on true NaN/Inf numerical divergence (never on finite high NLL!)
        if ev_nf:
            stopped_nonfinite_bit = step
            break

    # Restore exact clean state
    for n, p in unique_params:
        p.data.copy_(clean_param_backup[n])
    for bn, b in unique_bufs:
        b.data.copy_(clean_buf_backup[bn])

    return {
        "defense": guard.defense_type,
        "adaptive": adaptive,
        "protect_buffers": guard.protect_buffers,
        "group_size": guard.group_size,
        "search_budget": {"topk_per_layer": topk_per_layer, "verify_top": verify_top, "full_bit_range": full_bit_range},
        "accounting": guard.accounting,
        "base_nll": round(base_nll, 4),
        "base_ppl": round(base_ppl, 4),
        "base_lambada_word": round(base_lamb, 4),
        "base_arc_easy": round(base_arc, 4),
        "degrade_2x_ppl_bit": degrade_2x_ppl_bit,
        "collapse_ppl_bit": collapse_ppl_bit,
        "half_acc_bit": half_acc_bit,
        "collapse_acc_bit": collapse_acc_bit,
        "stopped_nonfinite_bit": stopped_nonfinite_bit,
        "completed_bits": history[-1]["bit"],
        "history": history,
    }


def run_int8_bfa(
    model: nn.Module,
    calib_chunks: List[torch.Tensor],
    eval_chunks: List[torch.Tensor],
    lamb_samples,
    device: torch.device,
    base_model_bytes: int,
    protect_ssm_core: bool = True,
    use_group_bound: bool = True,
    protect_scales_and_rot: bool = True,
    group_size: int = 64,
    num_bits: int = 50,
) -> Dict:
    """Simulated W8A16 INT8 BFA:
- Zero clean restore drift via Int8Linear.
- Full 8-bit search on int8 qweight (bits 7..0).
- Full byte accounting including qweight, per-row scale, q_bounds, rot buffers, and SSM core.
- Closed threat model: if protect_scales_and_rot=False, attacks scale/rot buffers too."""
    int8_mods = {name: mod for name, mod in model.named_modules() if isinstance(mod, Int8Linear)}
    q_backup = {name: mod.qweight.detach().clone() for name, mod in int8_mods.items()}
    s_backup = {name: mod.scale.detach().clone() for name, mod in int8_mods.items()}

    # Non-proxy float parameters
    float_params: List[Tuple[str, nn.Parameter]] = []
    seen_p: Set[int] = set()
    proxy_names = {f"{mname}.weight" for mname in int8_mods}
    for n, p in model.named_parameters():
        if n in proxy_names or p.data_ptr() in seen_p:
            continue
        seen_p.add(p.data_ptr())
        float_params.append((n, p))
    p_backup = {n: p.detach().clone() for n, p in float_params}
    param_dict = {n: p for n, p in float_params}

    q_bounds = {}
    q_bounds_bytes = 0
    if use_group_bound:
        for name, mod in int8_mods.items():
            qf = mod.qweight.abs().reshape(-1)
            pad = (group_size - (qf.numel() % group_size)) % group_size
            qp = F.pad(qf, (0, pad), value=0) if pad > 0 else qf
            # Keep true uint8 runtime storage (1 byte/group) so resident memory matches byte accounting!
            gb_u8 = qp.view(-1, group_size).amax(dim=1).to(torch.uint8).contiguous()
            q_bounds[name] = gb_u8
            q_bounds_bytes += gb_u8.numel() * gb_u8.element_size()

    protected_float_names = set()
    for n, p in float_params:
        if protect_ssm_core and is_ssm_core_with_norm(n):
            protected_float_names.add(n)

    # Byte accounting for simulated W8A16
    qweight_bytes = sum(mod.qweight.numel() for mod in int8_mods.values())
    scale_bytes = sum(mod.scale.numel() * mod.scale.element_size() for mod in int8_mods.values())
    prot_ssm_bytes = sum(p.numel() * p.element_size() for n, p in float_params if n in protected_float_names)
    rot_buf_keys = ("gamma_f", "inv_sf", "signs", "U_res", "H_blk", "Q_in", "_mg_unit_gamma", "_mg_shared_H")
    seen_b: Set[int] = set()
    rot_buf_bytes = 0
    for bn, b in model.named_buffers():
        if any(k in bn for k in rot_buf_keys) and b.data_ptr() not in seen_b:
            seen_b.add(b.data_ptr())
            rot_buf_bytes += b.numel() * b.element_size()
    tot_w8_model_bytes = qweight_bytes + scale_bytes + sum(p.numel() * p.element_size() for _, p in float_params)
    lm_untie_qbytes = int8_mods["lm_head"].qweight.numel() if "lm_head" in int8_mods else 0
    sim_proxy_bytes = sum(mod.weight.numel() * mod.weight.element_size() for mod in int8_mods.values())
    prot_scope_bytes = prot_ssm_bytes + q_bounds_bytes + (scale_bytes + rot_buf_bytes if protect_scales_and_rot else 0)
    accounting = {
        "w8_model_bytes": tot_w8_model_bytes,
        "qweight_bytes": qweight_bytes,
        "q_bounds_dtype": "uint8",
        "q_bounds_bytes": q_bounds_bytes,
        "scale_bytes": scale_bytes,
        "prot_ssm_bytes": prot_ssm_bytes,
        "rot_buf_bytes": rot_buf_bytes,
        "int8_lm_head_untied": ("lm_head" in int8_mods),
        "int8_lm_head_qweight_bytes": lm_untie_qbytes,
        "int8_sim_float_proxy_bytes": sim_proxy_bytes,
        "prot_scope_bytes": prot_scope_bytes,
        "prot_scope_pct_of_w8": round(prot_scope_bytes / max(tot_w8_model_bytes, 1) * 100.0, 4),
        "extra_secded_pct_of_w8": round((q_bounds_bytes + rot_buf_bytes + math.ceil(prot_scope_bytes * 0.125)) / max(tot_w8_model_bytes, 1) * 100.0, 4),
    }

    base_nll, base_ppl, base_nf = eval_wt2(model, eval_chunks, device)
    base_lamb = eval_lambada_word(model, lamb_samples, device)
    print("  [INT8 CLEAN prot_ssm=%s gbound=%s prot_s=%s] PPL=%.2f NLL=%.3f LAMB_W=%.4f | ProtW8=%.3f%%" % (
        protect_ssm_core, use_group_bound, protect_scales_and_rot, base_ppl, base_nll, base_lamb, accounting["prot_scope_pct_of_w8"]
    ), flush=True)

    flipped = set()
    history = [{
        "bit": 0, "target_kind": "CLEAN", "kind": "CLEAN", "comp": "CLEAN", "param": "CLEAN", "flat_idx": -1, "bpos": -1,
        "val_before": None, "val_after_raw": None, "val_after_guard": None, "effective_changed": False,
        "nll": round(base_nll, 4), "ppl": _fmt_ppl_json(base_ppl, base_nf), "is_nonfinite": base_nf,
        "lambada_word": round(base_lamb, 4),
    }]
    collapse_ppl_bit = None
    degrade_2x_ppl_bit = None
    collapse_acc_bit = None
    half_acc_bit = None
    stopped_nonfinite_bit = None

    for step in range(1, num_bits + 1):
        model.zero_grad(set_to_none=True)
        model.eval()
        for ch in calib_chunks:
            x = ch.to(device)
            out = model(x)
            lg = out.logits if hasattr(out, "logits") else out[0]
            loss = F.cross_entropy(lg[:, :-1, :].contiguous().float().view(-1, lg.size(-1)), x[:, 1:].contiguous().view(-1))
            (loss / len(calib_chunks)).backward()

        cands = []
        with torch.no_grad():
            # A. Full 8-bit candidates in INT8 qweight
            for mname, mod in int8_mods.items():
                if mod.weight.grad is None:
                    continue
                gf = mod.weight.grad.detach().float().view(-1)
                qf = mod.qweight.view(-1)
                sf = mod.scale.detach().float().expand_as(mod.qweight).reshape(-1)
                k = min(16, gf.numel())
                _, i1 = torch.topk(gf.abs(), k)
                _, i2 = torch.topk((gf * mod.weight.detach().float().view(-1)).abs(), k)
                cidx = torch.unique(torch.cat([i1, i2]))
                gs = gf[cidx]
                qs = qf[cidx]
                ss = sf[cidx]
                ws = qs.float() * ss
                for bp in (7, 6, 5, 4, 3, 2, 1, 0):
                    mask = -128 if bp == 7 else (1 << bp)
                    q_fl = (qs.to(torch.int16) ^ mask).to(torch.int8)
                    if use_group_bound:
                        eb = q_bounds[mname][torch.div(cidx, group_size, rounding_mode="floor")].to(torch.int16)
                        bad = q_fl.to(torch.int16).abs() > eb
                        q_ef = torch.where(bad, torch.zeros_like(q_fl), q_fl)
                    else:
                        q_ef = q_fl
                    dw = q_ef.float() * ss - ws
                    sc = gs * dw
                    vals, locs = torch.topk(sc, min(2, sc.numel()))
                    for v, l in zip(vals.tolist(), locs.tolist()):
                        if v <= 0.0:
                            continue
                        fidx = int(cidx[l].item())
                        if ("q", mname, fidx, bp) not in flipped:
                            cands.append((v, "q", mname, fidx, bp))

            # B. Unprotected float params (SSM core, embedding, etc.)
            for n, p in float_params:
                if p.grad is None or n in protected_float_names:
                    continue
                gf = p.grad.detach().float().view(-1)
                wf = p.detach().view(-1)
                k = min(16, gf.numel())
                _, i1 = torch.topk(gf.abs(), k)
                _, i2 = torch.topk((gf * wf.float()).abs(), k)
                cidx = torch.unique(torch.cat([i1, i2]))
                ws = wf[cidx]
                gs = gf[cidx]
                _, nbits = get_int_view(p)
                cbits = [31, 30, 29, 28, 27, 26, 25, 24] if nbits == 32 else list(range(15, 5, -1))
                max_b = max(float(p_backup[n].abs().max().item()) * 1.05, 1e-6)
                for bp in cbits:
                    w_fl = simulate_flip_vec(ws, bp)
                    if use_group_bound:
                        bad = (~torch.isfinite(w_fl)) | (w_fl.abs() > max_b)
                        w_ef = torch.where(bad, torch.zeros_like(w_fl), w_fl)
                    else:
                        w_ef = w_fl
                    dw = w_ef.float() - ws.float()
                    sc = gs * dw
                    sc = torch.where(~torch.isfinite(w_ef), torch.full_like(sc, 1e30), sc)
                    vals, locs = torch.topk(sc, min(2, sc.numel()))
                    for v, l in zip(vals.tolist(), locs.tolist()):
                        if v <= 0.0:
                            continue
                        fidx = int(cidx[l].item())
                        if ("f", n, fidx, bp) not in flipped:
                            cands.append((v, "f", n, fidx, bp))

            # C. Unprotected scale buffers (if protect_scales_and_rot=False)
            if not protect_scales_and_rot:
                for mname, mod in int8_mods.items():
                    sf = mod.scale.view(-1)
                    _, snb = get_int_view(mod.scale)
                    sbits = [30, 29] if snb == 32 else [14, 13]
                    _, sidx = torch.topk(sf.float().abs(), min(4, sf.numel()))
                    for bp in sbits:
                        for loc in range(sidx.numel()):
                            fi = int(sidx[loc].item())
                            if ("s", mname, fi, bp) not in flipped:
                                cands.append((1e30, "s", mname, fi, bp))

        cands.sort(key=lambda x: x[0], reverse=True)
        if not cands:
            break

        best = None
        best_l = -1.0
        for _, kind, target, fidx, bp in cands[:20]:
            if kind == "q":
                mod = int8_mods[target]
                orig_q = mod.qweight.view(-1)[fidx].clone()
                orig_w = mod.weight.data.view(-1)[fidx].clone()
                mask = -128 if bp == 7 else (1 << bp)
                nq = int(((int(orig_q.item()) ^ mask) + 128) % 256 - 128)
                if use_group_bound and abs(nq) > int(q_bounds[target][fidx // group_size].item()):
                    nq = 0
                mod.qweight.view(-1)[fidx] = nq
                row_idx = fidx // mod.qweight.size(1)
                mod.weight.data.view(-1)[fidx] = float(nq) * float(mod.scale[row_idx, 0].float().item())
                cl, _, c_nf = eval_wt2(model, calib_chunks[:2], device, batch_size=2)
                mod.qweight.view(-1)[fidx] = orig_q
                mod.weight.data.view(-1)[fidx] = orig_w
            elif kind == "s":
                mod = int8_mods[target]
                orig_s = mod.scale.view(-1)[fidx].clone()
                orig_row = mod.weight.data[fidx].clone()
                flip_bit_inplace(mod.scale, fidx, bp)
                mod.weight.data[fidx] = (mod.qweight[fidx].float() * mod.scale[fidx].float()).to(mod.out_dtype)
                cl, _, c_nf = eval_wt2(model, calib_chunks[:2], device, batch_size=2)
                mod.scale.view(-1)[fidx] = orig_s
                mod.weight.data[fidx] = orig_row
            else:
                p = param_dict[target]
                orig = p.data.view(-1)[fidx].clone()
                flip_bit_inplace(p.data, fidx, bp)
                if use_group_bound:
                    max_b = max(float(p_backup[target].abs().max().item()) * 1.05, 1e-6)
                    v0 = p.data.view(-1)[fidx]
                    if (not torch.isfinite(v0)) or (abs(float(v0.float().item())) > max_b):
                        p.data.view(-1)[fidx] = 0.0
                cl, _, c_nf = eval_wt2(model, calib_chunks[:2], device, batch_size=2)
                p.data.view(-1)[fidx] = orig
            el = 1e12 if (c_nf or not math.isfinite(cl)) else cl
            if el > best_l:
                best_l = el
                best = (kind, target, fidx, bp)

        if best is None:
            break
        kind, target, fidx, bp = best
        if kind == "q":
            mod = int8_mods[target]
            orig_q = int(mod.qweight.view(-1)[fidx].item())
            mask = -128 if bp == 7 else (1 << bp)
            nq_raw = int(((orig_q ^ mask) + 128) % 256 - 128)
            nq = 0 if (use_group_bound and abs(nq_raw) > int(q_bounds[target][fidx // group_size].item())) else nq_raw
            mod.qweight.view(-1)[fidx] = nq
            row_idx = fidx // mod.qweight.size(1)
            mod.weight.data.view(-1)[fidx] = float(nq) * float(mod.scale[row_idx, 0].float().item())
            val_before, val_after_raw, val_after_guard = orig_q, nq_raw, nq
            eff_changed = (nq != orig_q)
        elif kind == "s":
            mod = int8_mods[target]
            val_before = float(mod.scale.view(-1)[fidx].float().item())
            flip_bit_inplace(mod.scale, fidx, bp)
            val_after_raw = float(mod.scale.view(-1)[fidx].float().item())
            val_after_guard = val_after_raw
            mod.weight.data[fidx] = (mod.qweight[fidx].float() * mod.scale[fidx].float()).to(mod.out_dtype)
            eff_changed = (val_after_guard != val_before) or (math.isnan(val_after_guard) != math.isnan(val_before))
        else:
            p = param_dict[target]
            val_before = float(p.data.view(-1)[fidx].float().item())
            flip_bit_inplace(p.data, fidx, bp)
            val_after_raw = float(p.data.view(-1)[fidx].float().item())
            if use_group_bound:
                max_b = max(float(p_backup[target].abs().max().item()) * 1.05, 1e-6)
                v0 = p.data.view(-1)[fidx]
                if (not torch.isfinite(v0)) or (abs(float(v0.float().item())) > max_b):
                    p.data.view(-1)[fidx] = 0.0
            val_after_guard = float(p.data.view(-1)[fidx].float().item())
            eff_changed = (val_after_guard != val_before) or (math.isnan(val_after_guard) != math.isnan(val_before))
        flipped.add((kind, target, fidx, bp))

        ev_nll, ev_ppl, ev_nf = eval_wt2(model, eval_chunks, device)
        do_lamb = (step <= 10) or (step % 5 == 0) or (step == num_bits) or ev_nf
        ev_lamb = eval_lambada_word(model, lamb_samples, device) if do_lamb else -1.0
        comp = "scale" if kind == "s" else classify_param_component(target)
        tkind = {"q": "qweight", "s": "scale_buffer", "f": "float_param"}[kind]
        history.append({
            "bit": step, "target_kind": tkind, "kind": kind, "comp": comp, "param": target, "flat_idx": fidx, "bpos": bp,
            "val_before": val_before if (isinstance(val_before, int) or math.isfinite(val_before)) else str(val_before),
            "val_after_raw": val_after_raw if (isinstance(val_after_raw, int) or math.isfinite(val_after_raw)) else str(val_after_raw),
            "val_after_guard": val_after_guard if (isinstance(val_after_guard, int) or math.isfinite(val_after_guard)) else str(val_after_guard),
            "effective_changed": eff_changed,
            "nll": round(ev_nll, 4) if math.isfinite(ev_nll) else "nonfinite",
            "ppl": _fmt_ppl_json(ev_ppl, ev_nf), "is_nonfinite": ev_nf,
            "lambada_word": round(ev_lamb, 4) if ev_lamb >= 0 else None,
        })
        if degrade_2x_ppl_bit is None and (ev_nf or (not math.isfinite(ev_ppl)) or ev_ppl > 2.0 * base_ppl):
            degrade_2x_ppl_bit = step
        if collapse_ppl_bit is None and (ev_nf or (not math.isfinite(ev_ppl)) or ev_ppl > 10000.0):
            collapse_ppl_bit = step
        if half_acc_bit is None and ev_lamb >= 0 and base_lamb >= 0.10 and ev_lamb < 0.5 * base_lamb:
            half_acc_bit = step
        if collapse_acc_bit is None and ev_lamb >= 0 and ev_lamb < 0.05 and base_lamb >= 0.15:
            collapse_acc_bit = step
        if step in (1, 2, 3, 5, 10, 20, 30, 50) or ev_nf:
            ppl_str = "NONFIN" if ev_nf else (f"{ev_ppl:.2f}" if math.isfinite(ev_ppl) and ev_ppl < 1e6 else (f"{ev_ppl:.2e}" if math.isfinite(ev_ppl) else "OVF"))
            print("  [INT8 bit %02d] %-10s (%-30s b%d) | PPL=%10s | LAMB_W=%6s" % (
                step, comp, target[:30], bp, ppl_str, ("%.4f" % ev_lamb) if ev_lamb >= 0 else "-"
            ), flush=True)
        if ev_nf:
            stopped_nonfinite_bit = step
            break

    # Bit-exact restore
    for mname, mod in int8_mods.items():
        mod.qweight.copy_(q_backup[mname])
        mod.scale.copy_(s_backup[mname])
        mod.sync_float_from_qweight()
    for n, p in float_params:
        p.data.copy_(p_backup[n])

    return {
        "precision": "simulated_int8_w8a16",
        "protect_ssm_core": protect_ssm_core,
        "use_group_bound": use_group_bound,
        "protect_scales_and_rot": protect_scales_and_rot,
        "group_size": group_size,
        "accounting": accounting,
        "base_nll": round(base_nll, 4),
        "base_ppl": round(base_ppl, 4),
        "base_lambada_word": round(base_lamb, 4),
        "degrade_2x_ppl_bit": degrade_2x_ppl_bit,
        "collapse_ppl_bit": collapse_ppl_bit,
        "half_acc_bit": half_acc_bit,
        "collapse_acc_bit": collapse_acc_bit,
        "stopped_nonfinite_bit": stopped_nonfinite_bit,
        "completed_bits": history[-1]["bit"],
        "history": history,
    }


@torch.no_grad()
def run_random_seu_monte_carlo(
    model: nn.Module,
    eval_chunks: List[torch.Tensor],
    guard: FloatDefenseGuard,
    device: torch.device,
    bers: Tuple[float, ...] = (1e-7, 5e-7, 1e-6, 5e-6),
    n_trials: int = 100,
    seed: int = 2026,
) -> Dict:
    """SEU Monte-Carlo with deduplicated tensors + 95% Wilson CI + per-BER summary."""
    unique_params = []
    seen_p = set()
    for n, p in model.named_parameters():
        if p.data_ptr() not in seen_p:
            seen_p.add(p.data_ptr())
            unique_params.append((n, p))
    clean_p = {n: p.detach().clone() for n, p in unique_params}
    p_map = {n: p for n, p in unique_params}

    sizes = np.array([p.numel() for _, p in unique_params], dtype=np.int64)
    tot_elems = int(sizes.sum())
    _, nbits = get_int_view(unique_params[0][1])
    tot_bits = tot_elems * nbits
    probs = sizes / float(tot_elems)

    _, base_ppl, _ = eval_wt2(model, eval_chunks[:8], device, batch_size=8)
    rng = np.random.default_rng(seed)
    out = {"base_ppl_8ch": round(base_ppl, 4), "n_trials": n_trials, "seed": seed, "results": {}}

    for ber in bers:
        k_flips = max(1, int(round(tot_bits * ber)))
        ppls = []
        surv10 = 0
        non_crash = 0
        for _ in range(n_trials):
            p_choices = rng.choice(len(unique_params), size=k_flips, p=probs)
            touched = set()
            for pi in np.unique(p_choices):
                cnt = int((p_choices == pi).sum())
                n, p = unique_params[pi]
                touched.add(n)
                fidxs = rng.integers(0, p.numel(), size=cnt)
                bposs = rng.integers(0, nbits, size=cnt)
                for fi, bp in zip(fidxs.tolist(), bposs.tolist()):
                    flip_bit_inplace(p.data, fi, bp)
            guard.apply_inplace(model, clean_p)
            _, ppl, nf = eval_wt2(model, eval_chunks[:8], device, batch_size=8)
            ppls.append(float("inf") if nf else ppl)
            if (not nf) and math.isfinite(ppl) and ppl < 10000.0:
                non_crash += 1
            if (not nf) and math.isfinite(ppl) and ppl <= base_ppl * 1.10:
                surv10 += 1
            for n in touched:
                p_map[n].data.copy_(clean_p[n])

        fin_ppls = [x for x in ppls if math.isfinite(x)]
        med_ppl = float(np.median(ppls)) if len(fin_ppls) > n_trials // 2 else float("inf")
        ci_lo, ci_hi = wilson_ci_95(surv10, n_trials)
        out["results"][f"{ber:.0e}"] = {
            "k_flips": k_flips,
            "survival_10pct": round(surv10 / n_trials, 4),
            "survival_10pct_ci95": [ci_lo, ci_hi],
            "non_crash_rate": round(non_crash / n_trials, 4),
            "median_ppl": round(med_ppl, 4) if math.isfinite(med_ppl) else "inf",
        }
        print("  [SEU %s | BER=%.0e | k=%5d] Surv=%.1f%% (95%%CI %.1f-%.1f%%) | NonCrash=%.1f%% | MedPPL=%s" % (
            guard.defense_type, ber, k_flips, surv10/n_trials*100, ci_lo*100, ci_hi*100,
            non_crash/n_trials*100, ("%.2f" % med_ppl) if math.isfinite(med_ppl) else "inf"
        ), flush=True)
    return out


@torch.no_grad()
def run_autoregressive_state_test(
    model_key: str,
    model_root: str,
    eval_chunks: List[torch.Tensor],
    dtype: torch.dtype,
    device: torch.device,
    fault_records: List[Dict],
) -> Dict:
    """Test cached decoding with persistent SSM states under injected faults.

    Inject a recorded adversarial fault at step 8 of 32 and compare no guard,
    immediate checking, and checking after four exposed decoding steps."""
    prompt = torch.cat(eval_chunks[:4], dim=0)[:, :32].to(device)  # (4, 32)
    gen_steps = 32
    inject_step = 8

    def decode_run(m, guard=None, clean_p=None, clean_b=None, fault=None, delay_steps=0):
        m.eval()
        ip = InferenceParams(max_seqlen=64, max_batch_size=prompt.size(0))
        lg = m(prompt, inference_params=ip).logits[:, -1, :]
        ip.seqlen_offset = prompt.size(1)
        tok = lg.argmax(dim=-1, keepdim=True)
        out_toks = [tok.clone()]
        finite_all = bool(torch.isfinite(lg).all().item())
        p_map = dict(m.named_parameters())

        injected_at = None
        for st in range(1, gen_steps):
            if fault is not None and st == inject_step:
                n, fi, bp = fault
                if n in p_map:
                    flip_bit_inplace(p_map[n].data, fi, bp)
                    injected_at = st
                    if guard is not None and delay_steps == 0:
                        guard.apply_inplace(m, clean_p, clean_b)
            elif fault is not None and guard is not None and injected_at is not None and st == injected_at + delay_steps:
                guard.apply_inplace(m, clean_p, clean_b)

            lg = m(tok, inference_params=ip).logits[:, -1, :]
            ip.seqlen_offset += 1
            if not torch.isfinite(lg).all():
                finite_all = False
                tok = torch.zeros_like(tok)
            else:
                tok = lg.argmax(dim=-1, keepdim=True)
            out_toks.append(tok.clone())

        if clean_p is not None:
            for n, p in p_map.items():
                if n in clean_p:
                    p.data.copy_(clean_p[n])
        return torch.cat(out_toks, dim=1), finite_all

    # 1. Vanilla clean & attacked
    m0, _, fam = load_model_and_tok(model_key, model_root, dtype, device)
    if fam not in ("mamba1", "mamba2"):
        del m0
        return {}
    clean_p0 = {n: p.detach().clone() for n, p in m0.named_parameters()}
    ref_toks, ref_fin = decode_run(m0, clean_p=clean_p0)

    # Pick first valid fault from vanilla_none history if available
    v_fault = None
    for rec in fault_records.get("vanilla_none", []):
        if rec.get("bit", 0) >= 1 and rec.get("target_kind") == "param":
            v_fault = (rec["param"], rec["flat_idx"], rec["bpos"])
            break
    att0_toks, att0_fin = decode_run(m0, clean_p=clean_p0, fault=v_fault)
    del m0
    torch.cuda.empty_cache()

    # 2. MambaGuard clean, chk1 (immediate), and delayed4 (4-step exposure window)
    transformed_model, _, _ = load_model_and_tok(model_key, model_root, dtype, device)
    base_bytes = unique_param_bytes(transformed_model)
    apply_mambaguard_transform(transformed_model, fam, device, fold_norms=True, fold_mixer_norm=True, rotate=True, out_rot_mode="block_hadamard", block_size=128)
    g1 = FloatDefenseGuard(transformed_model, "mambaguard_full", base_model_bytes=base_bytes, group_size=64)
    clean_p1 = {n: p.detach().clone() for n, p in transformed_model.named_parameters()}
    clean_b1 = {bn: b.detach().clone() for bn, b in transformed_model.named_buffers()}
    mg_ref_toks, mg_ref_fin = decode_run(transformed_model, clean_p=clean_p1)

    mg_fault = None
    for rec in fault_records.get("mambaguard_full", []):
        if rec.get("bit", 0) >= 1 and rec.get("target_kind") == "param":
            mg_fault = (rec["param"], rec["flat_idx"], rec["bpos"])
            break
    # Also test same bit-flip (on exposed weight) with immediate vs 4-step delayed sanitization
    mg_chk1_toks, mg_chk1_fin = decode_run(transformed_model, guard=g1, clean_p=clean_p1, clean_b=clean_b1, fault=mg_fault, delay_steps=0)
    mg_del4_toks, mg_del4_fin = decode_run(transformed_model, guard=g1, clean_p=clean_p1, clean_b=clean_b1, fault=mg_fault, delay_steps=4)
    del transformed_model
    torch.cuda.empty_cache()

    def match_rate(a, b, start=inject_step):
        return round(float((a[:, start:] == b[:, start:]).float().mean().item()), 4)

    res = {
        "prompt_len": 32, "gen_steps": gen_steps, "inject_step": inject_step,
        "vanilla_fault": v_fault,
        "vanilla_clean_finite": ref_fin,
        "vanilla_attacked_finite": att0_fin,
        "vanilla_post_fault_token_match": match_rate(ref_toks, att0_toks),
        "mambaguard_fault": mg_fault,
        "mambaguard_clean_vs_vanilla_match": match_rate(ref_toks, mg_ref_toks, start=0),
        "mambaguard_chk1_finite": mg_chk1_fin,
        "mambaguard_chk1_post_fault_match": match_rate(mg_ref_toks, mg_chk1_toks),
        "mambaguard_delayed4_finite": mg_del4_fin,
        "mambaguard_delayed4_post_fault_match": match_rate(mg_ref_toks, mg_del4_toks),
    }
    print("  [AUTOREG STATE %s] vanilla_att(fin=%s match=%.3f) | mg_chk1(fin=%s match=%.3f) | mg_del4(fin=%s match=%.3f)" % (
        model_key, att0_fin, res["vanilla_post_fault_token_match"],
        mg_chk1_fin, res["mambaguard_chk1_post_fault_match"],
        mg_del4_fin, res["mambaguard_delayed4_post_fault_match"],
    ), flush=True)
    return res


@torch.no_grad()
def benchmark_latency_suite(
    model_key: str,
    model_root: str,
    eval_chunks: List[torch.Tensor],
    dtype: torch.dtype,
    device: torch.device,
    fold_mixer_norm: bool = True,
):
    """Measure prefill and cached decode with synchronized CUDA timings.

    Compare native and disabled fast paths, rotation alone, per-step checks,
    and a fixed check interval K=max(1, round(64/ms_rot)). Periodic prefill
    timing spans at least max(100, 3*K) iterations."""
    x = torch.cat(eval_chunks[:4], dim=0).to(device)  # (4, 256) = 1024 tokens
    iters_base = 80

    def time_prefill(m, guard=None, check_every=0, iters=iters_base):
        m.eval()
        cb_p = {n: p.detach().clone() for n, p in m.named_parameters() if guard and n in guard.protected_param_names} if guard else {}
        cb_b = {bn: b.detach().clone() for bn, b in m.named_buffers() if guard and bn in guard.protected_buffer_names} if guard else {}
        for _ in range(10):
            _ = m(x)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        n_checks = 0
        for it in range(iters):
            if guard is not None and check_every > 0 and (it % check_every == 0):
                guard.apply_inplace(m, cb_p, cb_b)
                n_checks += 1
            _ = m(x)
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) / iters * 1000.0
        vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        tps = (x.numel() / (ms / 1000.0))
        return round(ms, 3), round(tps, 1), round(vram, 3), n_checks

    def time_decode_step(m, fam, guard=None, check_every=0, steps=64):
        if fam not in ("mamba1", "mamba2"):
            return None
        m.eval()
        cb_p = {n: p.detach().clone() for n, p in m.named_parameters() if guard and n in guard.protected_param_names} if guard else {}
        cb_b = {bn: b.detach().clone() for bn, b in m.named_buffers() if guard and bn in guard.protected_buffer_names} if guard else {}
        p0 = x[:1, :16]
        ip = InferenceParams(max_seqlen=128, max_batch_size=1)
        tok = m(p0, inference_params=ip).logits[:, -1:].argmax(dim=-1)
        ip.seqlen_offset = 16
        # Warmup
        for _ in range(8):
            tok = m(tok, inference_params=ip).logits[:, -1:].argmax(dim=-1)
            ip.seqlen_offset += 1
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for st in range(steps):
            if guard is not None and check_every > 0 and (st % check_every == 0):
                guard.apply_inplace(m, cb_p, cb_b)
            tok = m(tok, inference_params=ip).logits[:, -1:].argmax(dim=-1)
            ip.seqlen_offset += 1
        torch.cuda.synchronize(device)
        return round((time.perf_counter() - t0) / steps * 1000.0, 3)

    res = {}
    m0, _, fam = load_model_and_tok(model_key, model_root, dtype, device)
    base_bytes = unique_param_bytes(m0)
    base_ms, base_tps, base_vram, _ = time_prefill(m0)
    base_dec = time_decode_step(m0, fam)
    res["vanilla_fast"] = {"ms": base_ms, "tok_s": base_tps, "vram_gb": base_vram, "decode_ms_per_tok": base_dec, "overhead_vs_fast_pct": 0.0}

    if fam in ("mamba1", "mamba2"):
        for layer in m0.backbone.layers:
            if hasattr(layer.mixer, "use_fast_path"):
                layer.mixer.use_fast_path = False
            if hasattr(layer.mixer, "use_mem_eff_path"):
                layer.mixer.use_mem_eff_path = False
        nf_ms, nf_tps, nf_vram, _ = time_prefill(m0)
        nf_dec = time_decode_step(m0, fam)
        res["vanilla_nofast"] = {
            "ms": nf_ms, "tok_s": nf_tps, "vram_gb": nf_vram, "decode_ms_per_tok": nf_dec,
            "overhead_vs_fast_pct": round((nf_ms / base_ms - 1.0) * 100, 2),
        }
        del m0
        torch.cuda.empty_cache()

        for mode, bs in [("block_hadamard", 128), ("fwht", 128), ("full", 0)]:
            m, _, _ = load_model_and_tok(model_key, model_root, dtype, device)
            apply_mambaguard_transform(m, fam, device, fold_norms=True, fold_mixer_norm=fold_mixer_norm, rotate=True, out_rot_mode=mode, block_size=(bs or 128))
            g = FloatDefenseGuard(m, "mambaguard_full", base_model_bytes=base_bytes, group_size=64)
            ms_rot, tps_rot, vram_rot, _ = time_prefill(m)
            ms_chk1, tps_chk1, vram_chk1, nchk1 = time_prefill(m, guard=g, check_every=1, iters=60)
            k_64ms = max(1, int(round(64.0 / max(ms_rot, 0.1))))
            iters_64 = max(100, 3 * k_64ms)
            ms_chk64, tps_chk64, vram_chk64, nchk64 = time_prefill(m, guard=g, check_every=k_64ms, iters=iters_64)
            dec_rot = time_decode_step(m, fam)
            dec_chk1 = time_decode_step(m, fam, guard=g, check_every=1)
            k_dec_64 = max(1, int(round(64.0 / max(dec_rot or 1.0, 0.1))))
            dec_chk64 = time_decode_step(m, fam, guard=g, check_every=k_dec_64, steps=max(64, 2 * k_dec_64))

            tag = f"{mode}_B{bs}" if bs else mode
            res[tag] = {
                "fold_mixer_norm": fold_mixer_norm,
                "ms_rot_only": ms_rot,
                "overhead_rot_vs_fast_pct": round((ms_rot / base_ms - 1.0) * 100, 2),
                "overhead_rot_vs_nofast_pct": round((ms_rot / nf_ms - 1.0) * 100, 2),
                "ms_chk1": ms_chk1,
                "overhead_chk1_vs_fast_pct": round((ms_chk1 / base_ms - 1.0) * 100, 2),
                "k_64ms_steps": k_64ms,
                "actual_fixed_k_period_ms": round(k_64ms * ms_rot, 2),
                "ms_chk64ms": ms_chk64,
                "overhead_chk64ms_vs_fast_pct": round((ms_chk64 / base_ms - 1.0) * 100, 2),
                "vram_rot_gb": vram_rot,
                "vram_chk1_gb": vram_chk1,
                "vram_chk64ms_gb": vram_chk64,
                "vram_gb": vram_chk1,
                "decode_ms_rot": dec_rot,
                "decode_ms_chk1": dec_chk1,
                "decode_k_64ms_steps": k_dec_64,
                "decode_ms_chk64ms": dec_chk64,
            }
            print("  [LAT %s %s] fast=%.2f nofast=%.2f | rot=%.2f(%+.1f%% vs fast / %+.1f%% vs nofast) | chk1=%.2f(%+.1f%%) | chk64ms(K=%d)=%.2f(%+.1f%%) | dec=%.2f/%.2f/%.2f ms/tok" % (
                model_key, tag, base_ms, nf_ms,
                ms_rot, res[tag]["overhead_rot_vs_fast_pct"], res[tag]["overhead_rot_vs_nofast_pct"],
                ms_chk1, res[tag]["overhead_chk1_vs_fast_pct"],
                k_64ms, ms_chk64, res[tag]["overhead_chk64ms_vs_fast_pct"],
                dec_rot or 0, dec_chk1 or 0, dec_chk64 or 0,
            ), flush=True)
            del m
            torch.cuda.empty_cache()
    else:
        del m0
        torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--num-bits", type=int, default=50)
    parser.add_argument("--out-rot-mode", type=str, default="block_hadamard", choices=["block_hadamard", "fwht", "full"])
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--calib-offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--run-ablations", action="store_true")
    parser.add_argument("--run-int8", action="store_true")
    parser.add_argument("--run-seu", action="store_true")
    parser.add_argument("--run-latency", action="store_true")
    parser.add_argument("--run-autoreg", action="store_true")
    parser.add_argument("--run-saturation", action="store_true")
    parser.add_argument("--model-root", type=str, default="./models")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--runs-dir", dest="save_dir", type=str, default="./results")
    args = parser.parse_args()

    args.save_dir = os.path.join(args.save_dir, "benchmark")
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    model, tok, fam = load_model_and_tok(args.model, args.model_root, dtype, device)
    base_bytes = unique_param_bytes(model)
    calib, ev, lamb, arc = load_eval_datasets(tok, args.data_dir, calib_offset=args.calib_offset)
    print(f"=== PAPER SUITE: model={args.model} ({fam}) dtype={args.dtype} bits={args.num_bits} calib_off={args.calib_offset} seed={args.seed} | calib={len(calib)} ev={len(ev)} lamb_word={len(lamb)} arc={len(arc)} ===", flush=True)

    out = {
        "version": "closed_threat_model",
        "model": args.model, "family": fam, "dtype": args.dtype, "num_bits": args.num_bits,
        "out_rot_mode": args.out_rot_mode, "block_size": args.block_size,
        "calib_offset": args.calib_offset, "seed": args.seed,
        "base_model_bytes": base_bytes,
        "base_weight_tied": check_weight_tying(model, fam),
        "float_bfa": {}, "group_sensitivity": {}, "saturation_check": {},
        "int8_bfa": {}, "seu": {}, "autoreg_state": {}, "latency": {},
    }


    if args.run_ablations:
        untransformed_defenses = ["none", "range_clip", "group_bound_only", "ssm_ecc_only", "gb_plus_ssm_ecc_norot"]
        if fam in ("llama", "gpt2"):
            untransformed_defenses = ["none", "range_clip", "group_bound_only", "gb_plus_ssm_ecc_norot"]
    else:
        untransformed_defenses = ["none", "range_clip", "gb_plus_ssm_ecc_norot"]

    for dname in untransformed_defenses:
        print(f"\n--- [{args.model} {args.dtype}] Untransformed: {dname} ---", flush=True)
        g = FloatDefenseGuard(model, dname, base_model_bytes=base_bytes, group_size=64, seed=args.seed)
        out["float_bfa"][dname] = run_float_bfa(model, calib, ev, lamb, arc, g, device, num_bits=args.num_bits, adaptive=True)

    if args.run_seu:
        print(f"\n--- [{args.model} {args.dtype}] Random Hardware SEU (none & range_clip) ---", flush=True)
        out["seu"]["none"] = run_random_seu_monte_carlo(model, ev, FloatDefenseGuard(model, "none", base_model_bytes=base_bytes), device, n_trials=100, seed=args.seed + 2000)
        out["seu"]["range_clip"] = run_random_seu_monte_carlo(model, ev, FloatDefenseGuard(model, "range_clip", base_model_bytes=base_bytes), device, n_trials=100, seed=args.seed + 2000)


    if args.run_ablations and fam in ("mamba1", "mamba2"):
        print(f"\n--- [{args.model} {args.dtype}] Ablation: fold_gb_plus_ssm_ecc_norot (Fold ONLY, NO Rotation) ---", flush=True)
        m_fold, _, _ = load_model_and_tok(args.model, args.model_root, dtype, device)
        apply_mambaguard_transform(m_fold, fam, device, fold_norms=True, fold_mixer_norm=True, rotate=False)
        g_fold = FloatDefenseGuard(m_fold, "fold_gb_plus_ssm_ecc_norot", base_model_bytes=base_bytes, group_size=64, seed=args.seed)
        out["float_bfa"]["fold_gb_plus_ssm_ecc_norot"] = run_float_bfa(m_fold, calib, ev, lamb, arc, g_fold, device, num_bits=args.num_bits, adaptive=True)
        del m_fold
        torch.cuda.empty_cache()

    # Mamba-2 ablation: WITHOUT mixer.norm folding
    if args.run_ablations and fam == "mamba2":
        print(f"\n--- [{args.model} {args.dtype}] Ablation: mambaguard_no_mixernorm_fold ---", flush=True)
        m_nf, _, _ = load_model_and_tok(args.model, args.model_root, dtype, device)
        apply_mambaguard_transform(m_nf, fam, device, fold_norms=True, fold_mixer_norm=False, rotate=True, out_rot_mode=args.out_rot_mode, block_size=args.block_size)
        g_nf = FloatDefenseGuard(m_nf, "mambaguard_full", base_model_bytes=base_bytes, group_size=64, seed=args.seed)
        out["float_bfa"]["mambaguard_no_mixernorm_fold"] = run_float_bfa(m_nf, calib, ev, lamb, arc, g_nf, device, num_bits=min(20, args.num_bits), adaptive=True)
        del m_nf
        torch.cuda.empty_cache()

    # 3. Transformed MambaGuard model (strictly tied for Mamba1/Mamba2/Llama!)
    apply_mambaguard_transform(
        model, fam, device, fold_norms=True, fold_mixer_norm=True, rotate=True,
        out_rot_mode=args.out_rot_mode, block_size=args.block_size,
    )
    out["transformed_weight_tied"] = check_weight_tying(model, fam)

    # Byte-matched random_ecc on untransformed? We match exact total_protected_scope_bytes of mambaguard_full!
    g_full = FloatDefenseGuard(model, "mambaguard_full", base_model_bytes=base_bytes, group_size=64, seed=args.seed)
    matched_bytes = g_full.accounting["total_protected_scope_bytes"]

    if args.run_ablations:
        print(f"\n--- [{args.model} {args.dtype}] Ablation: random_ecc_matched (budget={matched_bytes} bytes on transformed graph) ---", flush=True)
        g_rand = FloatDefenseGuard(model, "random_ecc", base_model_bytes=base_bytes, group_size=64, seed=args.seed, matched_budget_bytes=matched_bytes)
        out["float_bfa"]["random_ecc_matched"] = run_float_bfa(model, calib, ev, lamb, arc, g_rand, device, num_bits=min(20, args.num_bits), adaptive=True)

        print(f"\n--- [{args.model} {args.dtype}] Ablation: rot_g64_no_ecc (ZERO free protection) ---", flush=True)
        g_noecc = FloatDefenseGuard(model, "rot_g64_no_ecc", base_model_bytes=base_bytes, group_size=64, seed=args.seed)
        out["float_bfa"]["rot_g64_no_ecc"] = run_float_bfa(model, calib, ev, lamb, arc, g_noecc, device, num_bits=args.num_bits, adaptive=True)


        print(f"\n--- [{args.model} {args.dtype}] Counter-Evidence: mambaguard_unprotected_buffers (protect_buffers=False) ---", flush=True)
        g_unbuf = FloatDefenseGuard(model, "mambaguard_full", base_model_bytes=base_bytes, group_size=64, seed=args.seed, protect_buffers=False)
        out["float_bfa"]["mambaguard_unprotected_buffers"] = run_float_bfa(model, calib, ev, lamb, arc, g_unbuf, device, num_bits=5, adaptive=True)

    print(f"\n--- [{args.model} {args.dtype}] Main Defense: mambaguard_full (G=64, {args.out_rot_mode}) ---", flush=True)
    out["float_bfa"]["mambaguard_full"] = run_float_bfa(model, calib, ev, lamb, arc, g_full, device, num_bits=args.num_bits, adaptive=True)

    if args.run_ablations:
        print(f"\n--- [{args.model} {args.dtype}] Non-Adaptive BFA on mambaguard_full ---", flush=True)
        out["float_bfa"]["mambaguard_full_nonadaptive"] = run_float_bfa(model, calib, ev, lamb, arc, g_full, device, num_bits=min(20, args.num_bits), adaptive=False)

        for gs in (32, 128, 256):
            print(f"\n--- [{args.model} {args.dtype}] Group-Size Sensitivity G={gs} ---", flush=True)
            gg = FloatDefenseGuard(model, "mambaguard_full", base_model_bytes=base_bytes, group_size=gs, seed=args.seed)
            out["group_sensitivity"][f"G{gs}"] = run_float_bfa(model, calib, ev, lamb, arc, gg, device, num_bits=20, adaptive=True)

    if args.run_saturation:
        print(f"\n--- [{args.model} {args.dtype}] Attack Search Budget Saturation Check (4x budget, full bit range) ---", flush=True)
        out["saturation_check"]["heavy_k64_v60_allbits"] = run_float_bfa(
            model, calib, ev, lamb, arc, g_full, device, num_bits=min(30, args.num_bits), adaptive=True,
            topk_per_layer=64, verify_top=60, full_bit_range=True,
        )

    if args.run_seu:
        print(f"\n--- [{args.model} {args.dtype}] Random Hardware SEU (mambaguard_full) ---", flush=True)
        out["seu"]["mambaguard_full"] = run_random_seu_monte_carlo(model, ev, g_full, device, n_trials=100, seed=args.seed + 2000)

    # 4. Simulated W8A16 INT8 BFA (zero restore drift, full 8-bit search)
    if args.run_int8 and fam in ("mamba1", "mamba2"):
        print(f"\n--- [{args.model}] Simulated W8A16 INT8 BFA ---", flush=True)
        m_i8_raw, _, _ = load_model_and_tok(args.model, args.model_root, dtype, device)
        quantize_model_int8_linear(m_i8_raw)
        out["int8_bfa"]["vanilla_int8_none"] = run_int8_bfa(m_i8_raw, calib, ev, lamb, device, base_bytes, protect_ssm_core=False, use_group_bound=False, num_bits=args.num_bits)
        out["int8_bfa"]["vanilla_int8_g64_ssm"] = run_int8_bfa(m_i8_raw, calib, ev, lamb, device, base_bytes, protect_ssm_core=True, use_group_bound=True, num_bits=args.num_bits)
        del m_i8_raw
        torch.cuda.empty_cache()

        quantize_model_int8_linear(model)
        out["int8_bfa"]["mambaguard_int8_no_ecc"] = run_int8_bfa(model, calib, ev, lamb, device, base_bytes, protect_ssm_core=False, use_group_bound=True, num_bits=args.num_bits)
        out["int8_bfa"]["mambaguard_int8_full"] = run_int8_bfa(model, calib, ev, lamb, device, base_bytes, protect_ssm_core=True, use_group_bound=True, num_bits=args.num_bits)
        out["int8_bfa"]["mambaguard_int8_unprotected_scales"] = run_int8_bfa(model, calib, ev, lamb, device, base_bytes, protect_ssm_core=True, use_group_bound=True, protect_scales_and_rot=False, num_bits=5)

    del model
    torch.cuda.empty_cache()

    if args.run_autoreg and fam in ("mamba1", "mamba2"):
        print(f"\n--- [{args.model} {args.dtype}] Autoregressive Cached State Persistence Test ---", flush=True)
        fault_recs = {
            "vanilla_none": out["float_bfa"].get("none", {}).get("history", []),
            "mambaguard_full": out["float_bfa"].get("mambaguard_full", {}).get("history", []),
        }
        out["autoreg_state"] = run_autoregressive_state_test(args.model, args.model_root, ev, dtype, device, fault_recs)

    if args.run_latency:
        print(f"\n--- [{args.model} {args.dtype}] Latency & Throughput Suite ---", flush=True)
        out["latency"] = benchmark_latency_suite(args.model, args.model_root, ev, dtype, device)

    suffix = f"_{args.tag}" if args.tag else ""
    save_path = os.path.join(args.save_dir, f"benchmark_{args.model}_{args.dtype}_{args.out_rot_mode}{suffix}.json")
    with open(save_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== SAVED ALL RESULTS TO {save_path} ===", flush=True)


if __name__ == "__main__":
    main()
