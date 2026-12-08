import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import json
import os

import torch
from mambaguard.core import (
    apply_mambaguard_transform, FloatDefenseGuard, unique_param_bytes,
    check_weight_tying, quantize_model_int8_linear
)
from scripts.run_benchmark_suite import (
    load_model_and_tok, load_eval_datasets, run_float_bfa,
    run_int8_bfa, run_random_seu_monte_carlo
)

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Mamba-2 evaluation with unfolded internal normalization.")
    parser.add_argument("--model-root", default="./models")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--runs-dir", default="./results")
    args = parser.parse_args()
    model_root = args.model_root
    data_dir = args.data_dir
    save_dir = os.path.join(args.runs_dir, "benchmark")
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda")

    jobs = [
        ('mamba2-130m', 'bf16', True, True, True),
        ('mamba2-130m', 'fp32', False, False, False),
        ('mamba2-370m', 'bf16', True, True, False),
        ('mamba2-1.3b', 'bf16', True, True, False),
    ]

    for mkey, dt_str, do_int8, do_seu, do_sat in jobs:
        dtype = torch.bfloat16 if dt_str == 'bf16' else torch.float32
        print(f'\n=== Mamba2 No-MixerNorm-Fold 50-bit: {mkey} {dt_str} ===', flush=True)
        m, tok, fam = load_model_and_tok(mkey, model_root, dtype, device)
        base_bytes = unique_param_bytes(m)
        calib, ev, lamb, arc = load_eval_datasets(tok, data_dir)
        apply_mambaguard_transform(m, fam, device, fold_norms=True, fold_mixer_norm=False, rotate=True, out_rot_mode='block_hadamard', block_size=128)
        g = FloatDefenseGuard(m, 'mambaguard_full', base_model_bytes=base_bytes, group_size=64, seed=42)
        out = {
            'version': 'mamba2_nomixfold50',
            'model': mkey, 'family': fam, 'dtype': dt_str, 'num_bits': 50,
            'fold_mixer_norm': False, 'out_rot_mode': 'block_hadamard', 'block_size': 128,
            'transformed_weight_tied': check_weight_tying(m, fam),
            'float_bfa': {}, 'saturation_check': {}, 'int8_bfa': {}, 'seu': {},
        }
        out['float_bfa']['mambaguard_full_nomixfold'] = run_float_bfa(m, calib, ev, lamb, arc, g, device, num_bits=50, adaptive=True)
        if do_sat:
            out['saturation_check']['heavy_k64_v60_allbits_nomixfold'] = run_float_bfa(
                m, calib, ev, lamb, arc, g, device, num_bits=30, adaptive=True,
                topk_per_layer=64, verify_top=60, full_bit_range=True,
            )
        if do_seu:
            out['seu']['mambaguard_full_nomixfold'] = run_random_seu_monte_carlo(m, ev, g, device, n_trials=100, seed=2042)
        if do_int8:
            quantize_model_int8_linear(m)
            out['int8_bfa']['mambaguard_int8_full_nomixfold'] = run_int8_bfa(
                m, calib, ev, lamb, device, base_bytes, protect_ssm_core=True, use_group_bound=True, num_bits=50
            )
        sp = os.path.join(save_dir, f'benchmark_{mkey}_{dt_str}_block_hadamard_nomixfold50.json')
        json.dump(out, open(sp, 'w'), indent=2)
        print(f'SAVED {sp}', flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
