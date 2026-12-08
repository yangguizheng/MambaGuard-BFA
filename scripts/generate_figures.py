import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import scienceplots

plt.style.use(["science", "no-latex"])
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.0,
    "legend.fontsize": 7.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BENCHMARK_DIR = "./results/benchmark"
EXTENDED_DIR = "./results/extended"
OUT_DIR = "./figures"

def load_benchmark(fn):
    return json.load(open(os.path.join(BENCHMARK_DIR, fn)))

def load_extended(fn):
    return json.load(open(os.path.join(EXTENDED_DIR, fn)))

# Unified color palette
C_FINAL = "#1B4F72"    # Deep navy
C_FOLD  = "#2E86C1"    # Steel blue
C_RAND  = "#D68910"    # Amber
C_NOROT = "#C0392B"    # Brick red
C_CLIP  = "#7D3C98"    # Muted purple
C_NONE  = "#2C3E50"    # Charcoal
C_GREEN = "#1E8449"    # Forest green
C_GRAY  = "#7F8C8D"    # Slate gray

def save_fig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {name}.pdf & {name}.png")

def extract_curve(hist, metric="ppl", cap_ppl=1e7):
    xs, ys = [], []
    for row in hist:
        b = row["bit"]
        if metric == "ppl":
            v = row["ppl"]
            if isinstance(v, (int, float)):
                ys.append(min(v, cap_ppl))
            else:
                ys.append(cap_ppl)
            xs.append(b)
        elif metric == "lambada_word":
            v = row.get("lambada_word")
            if v is not None and v >= 0:
                xs.append(b)
                ys.append(v * 100.0)
    return np.array(xs), np.array(ys)


# ==============================================================================
# FIG 1: System Architecture & Dual-Domain Decomposition Overview (Refined Spacing)
# ==============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(13.2, 6.0))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, title, body="", fc="#FFFFFF", ec="#1B4F72", lw=1.2, tsize=8.4, bsize=7.3, title_color="#111111"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        if body:
            ax.text(x + w/2, y + h - 0.85, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color=title_color)
            ax.text(x + w/2, y + h - 2.65, body, ha="center", va="top", fontsize=bsize, color="#222222", linespacing=1.30)
        else:
            ax.text(x + w/2, y + h/2, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=title_color)

    def arrow(x1, y1, x2, y2, color="#34495E", lw=1.3, ls="-"):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5,head_width=3",
                              color=color, linewidth=lw, linestyle=ls, mutation_scale=1.0)
        ax.add_patch(arr)

    stage_cfg = [
        (0.8, 1.5, 30.5, 49.0, "#F8F9FA", "#7F8C8D", "(a) Structural Fault Analysis"),
        (33.8, 1.5, 40.4, 49.0, "#F4F8FB", "#1B4F72", "(b) Equivalence-Preserving Transform"),
        (76.7, 1.5, 30.5, 49.0, "#F4FAF6", "#1E8449", "(c) Closed Dual-Domain Runtime"),
    ]
    for x, y, w, h, fc, ec, lbl in stage_cfg:
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2",
                           facecolor=fc, edgecolor=ec, linewidth=1.3, linestyle="--")
        ax.add_patch(p)
        ax.text(x + w/2, y + h - 1.6, lbl, ha="center", va="center", fontsize=9.8, fontweight="bold", color=ec)

    # --- Panel (a) ---
    box(2.3, 38.2, 27.5, 8.2, "Standard Mamba-1 / Mamba-2 Block",
        "Tied E / lm_head + Outer RMSNorm\nin_proj -> SSM Mixer -> out_proj", fc="#FFFFFF", ec="#566573")
    box(2.3, 25.4, 27.5, 10.2, "Non-Rotatable Core (0.17%–2.5% B)",
        "A_log, D, dt_proj / dt_bias, conv1d\n+ Mamba-2 mixer.norm (RMSNormGated)\nExponential state divergence on 1 bit",
        fc="#FDEDEC", ec=C_NOROT, title_color="#922B21")
    box(2.3, 12.6, 27.5, 10.2, "Rotatable Projections (97.5%–99.8%)",
        "embedding / lm_head, in_proj, out_proj\nChannel outliers amplify bit-flips;\nfolding mixer.norm into B=128 amplifies b15",
        fc="#FEF9E7", ec=C_RAND, title_color="#9A640A")
    box(2.3, 3.2, 27.5, 6.8, "Failure of Single Defenses",
        "None / Bounds-Only / Fair Random-ECC\ncollapse within 1–3 adaptive bit flips",
        fc="#EAECEE", ec="#566573", tsize=8.2, bsize=7.2)
    arrow(16.05, 37.8, 16.05, 36.0, C_NOROT)
    arrow(16.05, 25.0, 16.05, 23.2, C_RAND)
    arrow(16.05, 12.2, 16.05, 10.4, "#566573")

    # --- Panel (b) ---
    box(35.6, 37.8, 36.8, 8.6, "1. Contractive Tied Decomposition (0% Untie)",
        r"$s_f=\max(|\gamma_f|,1),\; W_{\mathrm{tied}}'=(E\odot s_f)Q_{\mathrm{res}}$" + "\n" +
        r"Emb undo: $s_f^{-1}\in(0,1]$; Head scale: $\tilde{\gamma}_f=\gamma_f/s_f\in[-1,1]$",
        fc="#EBF5FB", ec=C_FINAL, title_color=C_FINAL, bsize=7.4)
    box(35.6, 26.2, 36.8, 9.2, "2. Offline Residual Fusion & Outer Norm Fold",
        "Fold outer RMSNorm into in_proj; replace with\nSharedUnitRMSNorm (0 hidden nontrainable params)\n" +
        r"Fuse $Q_{\mathrm{res}}$ offline: $W_{\mathrm{in}}'=(W_{\mathrm{in}}\odot\gamma_l)Q_{\mathrm{res}}$ (0% latency)",
        fc="#FFFFFF", ec=C_FINAL, bsize=7.3)
    box(35.6, 14.4, 36.8, 9.4, "3. Mamba-2 Internal Norm Preservation",
        "Keep internal mixer.norm UNFOLDED (+0.01%–0.03% B)\nin Protected Core to prevent B=128 intra-block\nsign-flip amplification on out_proj",
        fc="#E8F8F5", ec=C_GREEN, title_color="#145A32", bsize=7.3)
    box(35.6, 3.2, 36.8, 8.8, "4. Shared Block-Hadamard out_proj (B=128)",
        r"Single shared $H_{128}$ (32 KB) + per-layer signs $s$" + "\n" +
        r"$W_{\mathrm{out}}'=Q_{\mathrm{res}}^\top W_{\mathrm{out}}\mathrm{diag}(s)(I\otimes H_{128})$",
        fc="#EBF5FB", ec=C_FOLD, title_color="#1B4F72", bsize=7.4)
    arrow(54.0, 37.4, 54.0, 35.8, C_FINAL)
    arrow(54.0, 25.8, 54.0, 24.2, C_GREEN)
    arrow(54.0, 14.0, 54.0, 12.4, C_FOLD)

    arrow(31.2, 30.5, 34.2, 30.5, C_FINAL, lw=1.8)
    arrow(74.0, 30.5, 77.0, 30.5, C_GREEN, lw=1.8)

    # --- Panel (c) ---
    box(78.2, 33.8, 27.5, 12.6, "Trusted Protected Domain",
        "1.67%–3.86% Total Scope\n• SSM core + Mamba-2 mixer.norm\n• gamma_f, inv_sf, U_res, signs, H_128\n• Group bounds (BF16 / uint8)\nEst. SECDED extra: 1.79%–2.04%",
        fc="#E9F7EF", ec=C_GREEN, title_color="#145A32", bsize=7.1)
    box(78.2, 18.6, 27.5, 12.6, "Unprotected DRAM Domain",
        "97.5%–99.8% Model Params\n• Tied W_tied', in_proj, out_proj, x_proj\n• Fully exposed to adaptive BFA\n  and random hardware SEUs\n• Zero free protection on nontrainable norms",
        fc="#FEF5E7", ec=C_RAND, title_color="#9A640A", bsize=7.1)
    box(78.2, 3.2, 27.5, 12.8, "Triton 1-Pass Write-on-Fault",
        "Per-step (chk1) or Fixed-K (~64 ms)\nSingle global-mem read, 0 writes when clean\nZeroes NaN / Inf / |w| > 1.05*max_g\n1.3B overhead: +18.7% (chk1)\n+11.9% (Fixed-K), +3 MiB chk1 VRAM",
        fc="#EBF5FB", ec=C_FINAL, title_color=C_FINAL, bsize=7.1)
    arrow(91.95, 18.2, 91.95, 16.4, C_FINAL, lw=1.4)
    arrow(91.95, 33.4, 91.95, 31.6, C_GREEN, lw=1.2, ls="--")

    save_fig(fig, "fig1_architecture")


# ==============================================================================
# FIG 2: Main 50-bit Adaptive BFA Curves (2x3: 5 Mamba + SmolLM2-135M)
# ==============================================================================
def make_fig2():
    fair_rot = load_extended("fair_random_ecc_and_rotseeds.json")["fair_random_ecc"]
    specs = [
        ("Mamba-130M (BF16)", "benchmark_mamba-130m_bf16_block_hadamard.json", None, "mamba-130m"),
        ("Mamba-370M (BF16)", "benchmark_mamba-370m_bf16_block_hadamard.json", None, "mamba-370m"),
        ("Mamba2-130M (BF16)", "benchmark_mamba2-130m_bf16_block_hadamard.json", "benchmark_mamba2-130m_bf16_block_hadamard_nomixfold50.json", "mamba2-130m"),
        ("Mamba2-370M (BF16)", "benchmark_mamba2-370m_bf16_block_hadamard.json", "benchmark_mamba2-370m_bf16_block_hadamard_nomixfold50.json", "mamba2-370m"),
        ("Mamba2-1.3B (BF16)", "benchmark_mamba2-1.3b_bf16_block_hadamard.json", "benchmark_mamba2-1.3b_bf16_block_hadamard_nomixfold50.json", "mamba2-1.3b"),
        ("SmolLM2-135M (RMSNorm Ctrl)", "benchmark_smollm2-135m_bf16_block_hadamard.json", None, None),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2), sharex=True, sharey=True)
    axes = axes.ravel()

    for idx, (title, base_fn, nomix_fn, fair_key) in enumerate(specs):
        ax = axes[idx]
        db = load_benchmark(base_fn)
        curves = [
            ("No Defense", db["float_bfa"]["none"]["history"], C_NONE, ":", "x", 1.3),
            ("Range Clip", db["float_bfa"]["range_clip"]["history"], C_CLIP, "-.", "d", 1.3),
            ("GB + Core ECC (No Rot)", db["float_bfa"]["gb_plus_ssm_ecc_norot"]["history"], C_NOROT, "--", "s", 1.5),
        ]
        if fair_key and fair_key in fair_rot:
            curves.append(("Fair Random ECC (Rot+GB)", fair_rot[fair_key]["history"], C_RAND, "-.", "^", 1.5))
        if nomix_fn:
            dn = load_benchmark(nomix_fn)
            h_final = dn["float_bfa"]["mambaguard_full_nomixfold"]["history"]
        else:
            h_final = db["float_bfa"]["mambaguard_full"]["history"]
        curves.append(("MambaGuard (Final)", h_final, C_FINAL, "-", "o", 2.2))

        for lbl, hist, col, ls, mk, lw in curves:
            xs, ys = extract_curve(hist, "lambada_word")
            ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, marker=mk,
                    markersize=3.6 if lbl != "MambaGuard (Final)" else 4.2,
                    markevery=max(1, len(xs)//8), linewidth=lw, alpha=0.95)
        ax.axhline(5.0, color="#95A5A6", linestyle=":", linewidth=0.9)
        ax.text(49, 6.8, "Collapse (5%)", ha="right", va="bottom", fontsize=7.0, color="#7F8C8D")
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(-1, 51)
        ax.set_ylim(-3, 72)
        ax.grid(True, linestyle=":", alpha=0.45)
        if idx >= 3:
            ax.set_xlabel("Cumulative Adaptive Bit Flips")
        if idx % 3 == 0:
            ax.set_ylabel("LAMBADA Word Acc. (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=5, frameon=True, edgecolor="#CCCCCC")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "fig2_main_bfa_curves")


# ==============================================================================
# FIG 3: Complete Fair Component Ablation & Mamba-2 Internal Norm Discovery
# ==============================================================================
def make_fig3():
    fair_rot = load_extended("fair_random_ecc_and_rotseeds.json")["fair_random_ecc"]
    d1 = load_benchmark("benchmark_mamba-130m_bf16_block_hadamard.json")["float_bfa"]
    d2_130 = load_benchmark("benchmark_mamba2-130m_bf16_block_hadamard.json")["float_bfa"]
    d2_130_nf = load_benchmark("benchmark_mamba2-130m_bf16_block_hadamard_nomixfold50.json")["float_bfa"]["mambaguard_full_nomixfold"]
    d2_370 = load_benchmark("benchmark_mamba2-370m_bf16_block_hadamard.json")["float_bfa"]
    d2_370_nf = load_benchmark("benchmark_mamba2-370m_bf16_block_hadamard_nomixfold50.json")["float_bfa"]["mambaguard_full_nomixfold"]
    d2_13b = load_benchmark("benchmark_mamba2-1.3b_bf16_block_hadamard.json")["float_bfa"]
    d2_13b_nf = load_benchmark("benchmark_mamba2-1.3b_bf16_block_hadamard_nomixfold50.json")["float_bfa"]["mambaguard_full_nomixfold"]

    fig = plt.figure(figsize=(11.2, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.25], wspace=0.28)

    # Panel (a): Grouped horizontal bar of ColAcc (capped at 50 for >50) across 9 ablations
    ax1 = fig.add_subplot(gs[0, 0])
    variants = [
        ("None", "none"),
        ("Range Clip", "range_clip"),
        ("Group Bound Only", "group_bound_only"),
        ("SSM ECC Only", "ssm_ecc_only"),
        ("GB + SSM ECC (No Rot)", "gb_plus_ssm_ecc_norot"),
        ("Fold + GB + SSM (No Rot)", "fold_gb_plus_ssm_ecc_norot"),
        ("Rot + GB (No ECC)", "rot_g64_no_ecc"),
        ("Unprotected Buffers", "mambaguard_unprotected_buffers"),
        ("Fair Random ECC", "FAIR_RAND"),
        ("MambaGuard (Final)", "FINAL"),
    ]
    def get_colacc(model_dict, fair_entry, final_entry, key):
        if key == "FAIR_RAND":
            r = fair_entry
        elif key == "FINAL":
            r = final_entry
        else:
            r = model_dict[key]
        v = r["collapse_acc_bit"]
        return 50 if v is None else v

    y = np.arange(len(variants))
    h = 0.26
    v_m1 = [get_colacc(d1, fair_rot["mamba-130m"], d1["mambaguard_full"], k) for _, k in variants]
    v_m2s = [get_colacc(d2_130, fair_rot["mamba2-130m"], d2_130_nf, k) for _, k in variants]
    v_m2l = [get_colacc(d2_13b, fair_rot["mamba2-1.3b"], d2_13b_nf, k) for _, k in variants]

    ax1.barh(y + h, v_m1, height=h, color=C_FINAL, label="Mamba-130M")
    ax1.barh(y, v_m2s, height=h, color=C_FOLD, label="Mamba2-130M")
    ax1.barh(y - h, v_m2l, height=h, color=C_GREEN, label="Mamba2-1.3B")
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for lbl, _ in variants], fontsize=8.0)
    ax1.set_xlabel("First-Observed Collapse Bit (ColAcc*, >50 capped at 50)")
    ax1.set_title("(a) 10-Way Fair Component & Counter-Evidence Ablation", fontweight="bold")
    ax1.set_xlim(0, 56)
    ax1.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True)
    # Annotate final bars
    for dy, val in [(h, v_m1[-1]), (0, v_m2s[-1]), (-h, v_m2l[-1])]:
        txt = ">50" if val == 50 else str(val)
        ax1.text(val + 0.7, y[-1] + dy, txt, va="center", fontsize=7.5, fontweight="bold")

    # Panel (b): Mamba-2 mixer.norm folded vs nomixfold across 3 scales (LAMBADA Word Acc over 50 bits)
    ax2 = fig.add_subplot(gs[0, 1])
    m2_pairs = [
        ("130M", d2_130["mambaguard_full"]["history"], d2_130_nf["history"], C_RAND),
        ("370M", d2_370["mambaguard_full"]["history"], d2_370_nf["history"], C_FOLD),
        ("1.3B", d2_13b["mambaguard_full"]["history"], d2_13b_nf["history"], C_FINAL),
    ]
    for sc, h_f, h_nf, col in m2_pairs:
        xf, yf = extract_curve(h_f, "lambada_word")
        xnf, ynf = extract_curve(h_nf, "lambada_word")
        ax2.plot(xf, yf, color=col, linestyle="--", marker="x", markersize=3.8, markevery=3, linewidth=1.4, alpha=0.8, label=f"Mamba2-{sc} Folded")
        ax2.plot(xnf, ynf, color=col, linestyle="-", marker="o", markersize=4.0, markevery=3, linewidth=2.1, label=f"Mamba2-{sc} Unfolded (Final)")
    ax2.axhline(5.0, color="#95A5A6", linestyle=":", linewidth=0.9)
    ax2.set_xlabel("Cumulative Adaptive Bit Flips")
    ax2.set_ylabel("LAMBADA Word Acc. (%)")
    ax2.set_title("(b) Mamba-2 Internal RMSNormGated: Folded vs. Unfolded", fontweight="bold")
    ax2.set_xlim(-1, 51)
    ax2.set_ylim(-3, 88)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True)
    ax2.annotate("1.3B @ b50: 53.4% vs 0.0%\n(+0.01% ProtScope)", xy=(50, 53.4), xytext=(22, 43),
                 arrowprops=dict(arrowstyle="->", color=C_FINAL, lw=1.2), fontsize=7.5, fontweight="bold", color=C_FINAL,
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F8FB", edgecolor=C_FINAL, alpha=0.9))

    fig.subplots_adjust(wspace=0.28)
    save_fig(fig, "fig3_ablation_and_mixernorm")


# ==============================================================================
# FIG 4: Cross-Architecture (RMSNorm vs LayerNorm), FP32/BF16, and Simulated W8A16 INT8
# ==============================================================================
def make_fig4():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))

    # (a) Cross-architecture RMSNorm vs LayerNorm (PPL log-scale)
    ax = axes[0]
    arch_list = [
        ("GPT-2 (LN, +31% untie)", load_benchmark("benchmark_gpt2_bf16_block_hadamard.json")["float_bfa"]["mambaguard_full"]["history"], C_NOROT, "--", "s"),
        ("Mamba2-130M (RMS)", load_benchmark("benchmark_mamba2-130m_bf16_block_hadamard_nomixfold50.json")["float_bfa"]["mambaguard_full_nomixfold"]["history"], C_FOLD, "-", "^"),
        ("Mamba-130M (RMS)", load_benchmark("benchmark_mamba-130m_bf16_block_hadamard.json")["float_bfa"]["mambaguard_full"]["history"], C_FINAL, "-", "o"),
        ("SmolLM2-135M (RMS)", load_benchmark("benchmark_smollm2-135m_bf16_block_hadamard.json")["float_bfa"]["mambaguard_full"]["history"], C_GREEN, "-.", "D"),
    ]
    for lbl, hist, col, ls, mk in arch_list:
        xs, ys = extract_curve(hist, "ppl", cap_ppl=1e8)
        ax.semilogy(xs, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=3.5, markevery=5, linewidth=1.8)
    ax.axhline(1e4, color="#95A5A6", linestyle=":", linewidth=0.9)
    ax.text(49, 1.4e4, "PPL=1e4", ha="right", fontsize=7.0, color="#7F8C8D")
    ax.set_title("(a) RMSNorm vs. LayerNorm", fontweight="bold")
    ax.set_xlabel("Cumulative Adaptive Bit Flips")
    ax.set_ylabel("WikiText-2 Perplexity (log, cap 1e8)")
    ax.set_xlim(-1, 51)
    ax.set_ylim(10, 2e8)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.0, frameon=True)

    # (b) BF16 vs FP32 precision consistency
    ax = axes[1]
    prec_list = [
        ("Mamba-130M BF16", load_benchmark("benchmark_mamba-130m_bf16_block_hadamard.json")["float_bfa"]["mambaguard_full"]["history"], C_FINAL, "-", "o"),
        ("Mamba-130M FP32", load_benchmark("benchmark_mamba-130m_fp32_block_hadamard.json")["float_bfa"]["mambaguard_full"]["history"], C_FOLD, "--", "x"),
        ("Mamba2-130M BF16", load_benchmark("benchmark_mamba2-130m_bf16_block_hadamard_nomixfold50.json")["float_bfa"]["mambaguard_full_nomixfold"]["history"], C_GREEN, "-", "^"),
        ("Mamba2-130M FP32", load_benchmark("benchmark_mamba2-130m_fp32_block_hadamard_nomixfold50.json")["float_bfa"]["mambaguard_full_nomixfold"]["history"], C_RAND, "--", "s"),
    ]
    for lbl, hist, col, ls, mk in prec_list:
        xs, ys = extract_curve(hist, "lambada_word")
        ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=3.8, markevery=3, linewidth=1.8)
    ax.axhline(5.0, color="#95A5A6", linestyle=":", linewidth=0.9)
    ax.set_title("(b) BF16 vs. FP32 Consistency", fontweight="bold")
    ax.set_xlabel("Cumulative Adaptive Bit Flips")
    ax.set_ylabel("LAMBADA Word Acc. (%)")
    ax.set_xlim(-1, 51)
    ax.set_ylim(-3, 55)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)

    # (c) Simulated W8A16 INT8 50-bit curves ( uint8 final + baselines on 1.3B)
    ax = axes[2]
    int8_results = load_extended("int8_replay_and_accounting.json")["int8_final"]
    i8_13b_base = load_benchmark("benchmark_mamba2-1.3b_bf16_block_hadamard.json")["int8_bfa"]
    i8_curves = [
        ("1.3B Vanilla INT8+GB+SSM", i8_13b_base["vanilla_int8_g64_ssm"]["history"], C_NOROT, "--", "s", 1.4),
        ("1.3B Unprot. Scales", i8_13b_base["mambaguard_int8_unprotected_scales"]["history"], C_NONE, ":", "x", 1.4),
        ("Mamba-130M INT8 Final", int8_results["mamba-130m"]["history"], C_FOLD, "-.", "^", 1.7),
        ("Mamba2-370M INT8 Final", int8_results["mamba2-370m"]["history"], C_RAND, "-", "D", 1.7),
        ("Mamba2-1.3B INT8 Final", int8_results["mamba2-1.3b"]["history"], C_FINAL, "-", "o", 2.2),
    ]
    for lbl, hist, col, ls, mk, lw in i8_curves:
        xs, ys = extract_curve(hist, "lambada_word")
        ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=3.6, markevery=max(1, len(xs)//7), linewidth=lw)
    ax.axhline(5.0, color="#95A5A6", linestyle=":", linewidth=0.9)
    ax.set_title("(c) Simulated W8A16 INT8 BFA", fontweight="bold")
    ax.set_xlabel("Cumulative Adaptive Bit Flips")
    ax.set_ylabel("LAMBADA Word Acc. (%)")
    ax.set_xlim(-1, 51)
    ax.set_ylim(-3, 86)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper center", ncol=2, fontsize=6.4, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig4_arch_precision_int8")


# ==============================================================================
# FIG 5: Group-Size Trade-off, True Rotation Seeds, & 3-Tier Search Budget Sensitivity
# ==============================================================================
def make_fig5():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7))
    mamba_first_results = load_benchmark("benchmark_mamba-130m_bf16_block_hadamard.json")
    d_m370 = load_benchmark("benchmark_mamba-370m_bf16_block_hadamard.json")
    fair_rot = load_extended("fair_random_ecc_and_rotseeds.json")

    # (a) Group size G in {32, 64, 128, 256}: ExtraSECDED% vs Bit-20 LAMBADA Acc
    ax = axes[0]
    gs_vals = [32, 64, 128, 256]
    for m_lbl, d_src, col, mk in [("Mamba-130M", mamba_first_results, C_FINAL, "o"), ("Mamba-370M", d_m370, C_GREEN, "s")]:
        xs_cost, ys_acc = [], []
        for gs in gs_vals:
            r = d_src["float_bfa"]["mambaguard_full"] if gs == 64 else d_src["group_sensitivity"][f"G{gs}"]
            xs_cost.append(r["accounting"]["extra_storage_pct_secded"])
            b20 = [x for x in r["history"] if x["bit"] == 20][0]
            ys_acc.append(b20["lambada_word"] * 100.0)
        ax.plot(xs_cost, ys_acc, color=col, marker=mk, linewidth=1.9, markersize=6, label=m_lbl)
        for x, y, gs in zip(xs_cost, ys_acc, gs_vals):
            ax.annotate(f"G={gs}", (x, y), textcoords="offset points", xytext=(4, 5 if m_lbl == "Mamba-370M" else -11), fontsize=7.2, color=col)
    ax.set_title("(a) Group-Size Cost vs. Bit-20 Acc.", fontweight="bold")
    ax.set_xlabel("Est. Extra SECDED Storage (%)")
    ax.set_ylabel("LAMBADA Word Acc. @ Bit 20 (%)")
    ax.set_xlim(0.4, 4.3)
    ax.set_ylim(25, 50)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True)

    # (b) True Rotation Seeds (rot_seed = 0, 100, 200) on Mamba-130M & Mamba2-130M (nomixfold)
    ax = axes[1]
    styles = [("rot_seed_0", "-", "o"), ("rot_seed_100", "--", "^"), ("rot_seed_200", "-.", "s")]
    for mkey, base_col, short in [("mamba-130m", C_FINAL, "Mamba-1-130M"), ("mamba2-130m", C_NOROT, "M2-130M")]:
        for sk, ls, mk in styles:
            r = fair_rot["true_rotation_seeds"][mkey][sk]
            xs, ys = extract_curve(r["history"], "lambada_word")
            ax.plot(xs, ys, color=base_col, linestyle=ls, marker=mk, markersize=3.2, markevery=3,
                    linewidth=1.5 if sk != "rot_seed_0" else 2.0, alpha=0.85, label=f"{short} s={sk.split('_')[-1]}")
    ax.axhline(5.0, color="#95A5A6", linestyle=":", linewidth=0.9)
    ax.set_title("(b) True Rotation-Seed Stability", fontweight="bold")
    ax.set_xlabel("Cumulative Adaptive Bit Flips")
    ax.set_ylabel("LAMBADA Word Acc. (%)")
    ax.set_xlim(-1, 51)
    ax.set_ylim(-3, 52)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", ncol=2, fontsize=6.6, frameon=True)

    # (c) 3-Tier Attack Search Budget Sensitivity (default k16/verify20 vs heavy k64/v60 vs ultra k128/v100)
    ax = axes[2]
    m2_nf = load_benchmark("benchmark_mamba2-130m_bf16_block_hadamard_nomixfold50.json")
    budget_curves = [
        ("Mamba-1 Default (k16/verify20)", mamba_first_results["float_bfa"]["mambaguard_full"]["history"], C_FINAL, "-", "o"),
        ("Mamba-1 Heavy (k64/v60)", mamba_first_results["saturation_check"]["heavy_k64_v60_allbits"]["history"], C_FOLD, "--", "^"),
        ("Mamba-1 Ultra (k128/v100)", fair_rot["ultra_search_50bit"]["mamba-130m"]["history"], C_GREEN, ":", "s"),
        ("M2 Default (k16/verify20)", m2_nf["float_bfa"]["mambaguard_full_nomixfold"]["history"], C_NOROT, "-", "o"),
        ("M2 Heavy (k64/v60)", m2_nf["saturation_check"]["heavy_k64_v60_allbits_nomixfold"]["history"], C_RAND, "--", "^"),
        ("M2 Ultra (k128/v100)", fair_rot["ultra_search_50bit"]["mamba2-130m"]["history"], C_CLIP, ":", "s"),
    ]
    for lbl, hist, col, ls, mk in budget_curves:
        xs, ys = extract_curve(hist, "lambada_word")
        ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, markersize=3.2, markevery=3, linewidth=1.6, label=lbl)
    ax.axhline(5.0, color="#95A5A6", linestyle=":", linewidth=0.9)
    ax.set_title("(c) 3-Tier Attack Budget Sensitivity", fontweight="bold")
    ax.set_xlabel("Cumulative Adaptive Bit Flips")
    ax.set_ylabel("LAMBADA Word Acc. (%)")
    ax.set_xlim(-1, 51)
    ax.set_ylim(-3, 52)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=6.6, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig5_sensitivity_stability")


# ==============================================================================
# FIG 6: Random Hardware SEU Reliability (95% Wilson CI across 7 Models)
# ==============================================================================
def make_fig6():
    specs = [
        ("Mamba-130M", load_benchmark("benchmark_mamba-130m_bf16_block_hadamard.json")["seu"], None),
        ("Mamba-370M", load_benchmark("benchmark_mamba-370m_bf16_block_hadamard.json")["seu"], None),
        ("Mamba2-130M", load_benchmark("benchmark_mamba2-130m_bf16_block_hadamard.json")["seu"], load_benchmark("benchmark_mamba2-130m_bf16_block_hadamard_nomixfold50.json")["seu"]["mambaguard_full_nomixfold"]),
        ("Mamba2-370M", load_benchmark("benchmark_mamba2-370m_bf16_block_hadamard.json")["seu"], load_benchmark("benchmark_mamba2-370m_bf16_block_hadamard_nomixfold50.json")["seu"]["mambaguard_full_nomixfold"]),
        ("Mamba2-1.3B", load_benchmark("benchmark_mamba2-1.3b_bf16_block_hadamard.json")["seu"], load_benchmark("benchmark_mamba2-1.3b_bf16_block_hadamard_nomixfold50.json")["seu"]["mambaguard_full_nomixfold"]),
        ("SmolLM2-135M", load_benchmark("benchmark_smollm2-135m_bf16_block_hadamard.json")["seu"], None),
        ("GPT-2 (LN)", load_benchmark("benchmark_gpt2_bf16_block_hadamard.json")["seu"], None),
    ]
    bers = ["1e-07", "5e-07", "1e-06", "5e-06"]
    ber_lbls = [r"$10^{-7}$", r"$5\!\times\!10^{-7}$", r"$10^{-6}$", r"$5\!\times\!10^{-6}$"]
    x = np.arange(len(bers))

    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.2), sharey=True)
    axes = axes.ravel()
    for idx, (title, seu_d, nomix_seu) in enumerate(specs):
        ax = axes[idx]
        mg = nomix_seu if nomix_seu is not None else seu_d["mambaguard_full"]
        for lbl, rec, col, mk, ls in [
            ("None", seu_d["none"]["results"], C_NONE, "x", ":"),
            ("Range Clip", seu_d["range_clip"]["results"], C_NOROT, "s", "--"),
            ("MambaGuard (Final)", mg["results"], C_FINAL, "o", "-"),
        ]:
            ys = [rec[b]["survival_10pct"] * 100.0 for b in bers]
            lo = [max(0.0, ys[i] - rec[b]["survival_10pct_ci95"][0] * 100.0) for i, b in enumerate(bers)]
            hi = [max(0.0, rec[b]["survival_10pct_ci95"][1] * 100.0 - ys[i]) for i, b in enumerate(bers)]
            ax.errorbar(x, ys, yerr=[lo, hi], label=lbl, color=col, marker=mk, linestyle=ls,
                        linewidth=1.8 if lbl.startswith("MambaGuard") else 1.4, capsize=3, markersize=4.5)
        ax.set_xticks(x)
        ax.set_xticklabels(ber_lbls, fontsize=8.0)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(-6, 108)
        ax.grid(True, linestyle=":", alpha=0.45)
        if idx >= 4:
            ax.set_xlabel("Bit Error Rate (BER)")
        if idx % 4 == 0:
            ax.set_ylabel("Survival Rate (%, 95% Wilson CI)")

    # Use 8th panel for legend + summary annotation
    ax_leg = axes[7]
    ax_leg.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="center", fontsize=8.8, frameon=True, title="SEU Defense", title_fontsize=9.2)
    k_13b_5e6 = load_benchmark("benchmark_mamba2-1.3b_bf16_block_hadamard_nomixfold50.json")["seu"]["mambaguard_full_nomixfold"]["results"]["5e-06"]["k_flips"]
    ax_leg.text(0.5, 0.14, f"Survival: PPL <= 1.10x Clean\n100 Monte-Carlo trials / BER\nMamba2-1.3B @ 5e-6:\n{k_13b_5e6:,} concurrent bit flips",
                ha="center", va="center", transform=ax_leg.transAxes, fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#F4F8FB", edgecolor="#BDC3C7"))

    fig.tight_layout()
    save_fig(fig, "fig6_seu_reliability")


# ==============================================================================
# FIG 7: System Overhead Decomposition (Latency, Decode, VRAM, & Dual Storage)
# ==============================================================================
def make_fig7():
    lat_ar = load_extended("final_latency_and_autoreg.json")
    models = ["mamba-130m", "mamba-370m", "mamba2-130m", "mamba2-370m", "mamba2-1.3b"]
    mlbls = ["Mamba-1\n130M", "Mamba-1\n370M", "Mamba-2\n130M", "Mamba-2\n370M", "Mamba-2\n1.3B"]
    x = np.arange(len(models))

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))

    # (a) Prefill Latency Overhead (%) decomposed vs vanilla_fast
    ax = axes[0]
    w = 0.20
    ov_nf = [lat_ar["latency_final"][m]["vanilla_nofast"]["overhead_vs_fast_pct"] for m in models]
    ov_rot = [lat_ar["latency_final"][m]["block_hadamard_B128"]["overhead_rot_vs_fast_pct"] for m in models]
    ov_64 = [lat_ar["latency_final"][m]["block_hadamard_B128"]["overhead_chk64ms_vs_fast_pct"] for m in models]
    ov_1 = [lat_ar["latency_final"][m]["block_hadamard_B128"]["overhead_chk1_vs_fast_pct"] for m in models]
    ax.bar(x - 1.5*w, ov_nf, width=w, color=C_GRAY, label="NoFast Kernel")
    ax.bar(x - 0.5*w, ov_rot, width=w, color=C_FOLD, label="+BH128 Rot")
    ax.bar(x + 0.5*w, ov_64, width=w, color=C_GREEN, label="+Fixed-K (~64ms)")
    ax.bar(x + 1.5*w, ov_1, width=w, color=C_FINAL, label="+Chk1 (Per-Step)")
    ax.axhline(0, color="#222222", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls, fontsize=8.0)
    ax.set_ylabel("Latency Overhead vs. Fast Path (%)")
    ax.set_title("(a) Decomposed Prefill Overhead", fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=6.9, frameon=True)
    ax.text(4 + 1.5*w, ov_1[4] + 1.5, f"{ov_1[4]:.1f}%", ha="center", fontsize=7.0, fontweight="bold", color=C_FINAL)
    ax.text(4 + 0.5*w, ov_64[4] + 1.5, f"{ov_64[4]:.1f}%", ha="center", fontsize=7.0, fontweight="bold", color=C_GREEN)

    # (b) Cached Token-by-Token Decode Latency (ms/tok)
    ax = axes[1]
    w2 = 0.24
    dec_f = [lat_ar["latency_final"][m]["vanilla_fast"]["decode_ms_per_tok"] for m in models]
    dec_64 = [lat_ar["latency_final"][m]["block_hadamard_B128"]["decode_ms_chk64ms"] for m in models]
    dec_1 = [lat_ar["latency_final"][m]["block_hadamard_B128"]["decode_ms_chk1"] for m in models]
    ax.bar(x - w2, dec_f, width=w2, color=C_GRAY, label="Vanilla Fast")
    ax.bar(x, dec_64, width=w2, color=C_GREEN, label="MG Fixed-K (~64ms)")
    ax.bar(x + w2, dec_1, width=w2, color=C_FINAL, label="MG Chk1 (Per-Step)")
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls, fontsize=8.0)
    ax.set_ylabel("Decode Latency (ms / token)")
    ax.set_title("(b) Autoregressive Decode Latency", fontweight="bold")
    ax.set_ylim(0, 25.5)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.0, frameon=True)

    # (c) Dual-Perspective Storage Accounting (%) vs Naive Untied (+29.9% on 130M)
    ax = axes[2]
    w3 = 0.25
    prot_sc = [lat_ar["accounting_final_bf16"][m]["total_protected_scope_pct"] for m in models]
    secded = [lat_ar["accounting_final_bf16"][m]["extra_storage_pct_secded"] for m in models]
    sim_res = [lat_ar["accounting_final_bf16"][m]["sim_total_extra_pct"] for m in models]
    ax.bar(x - w3, prot_sc, width=w3, color=C_FOLD, label="Protected Scope (%)")
    ax.bar(x, secded, width=w3, color=C_GREEN, label="Est. Extra SECDED (%)")
    ax.bar(x + w3, sim_res, width=w3, color=C_RAND, label="Sim Resident Extra (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls, fontsize=8.0)
    ax.set_ylabel("Storage Relative to Base Model (%)")
    ax.set_title("(c) Dual-Perspective Storage (0% Untie)", fontweight="bold")
    ax.set_ylim(0, 5.2)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=6.9, frameon=True)
    for i, val in enumerate(secded):
        ax.text(i, val + 0.12, f"{val:.2f}%", ha="center", fontsize=6.8, color="#145A32", fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig7_system_overhead")


# ==============================================================================
# FIG 8: Discriminative Autoregressive Free-Generation Fault Timing Test
# ==============================================================================
def make_fig8():
    ar = load_extended("final_latency_and_autoreg.json")["autoreg_discriminative"]
    models = ["mamba-130m", "mamba-370m", "mamba2-130m", "mamba2-370m", "mamba2-1.3b"]
    mlbls = ["Mamba-1\n130M", "Mamba-1\n370M", "Mamba-2\n130M", "Mamba-2\n370M", "Mamba-2\n1.3B"]
    x = np.arange(len(models))
    w = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)

    # Panel (a): Case A (Sanitizable b14 out-of-bound fault, evaluated on aligned step>=12 window!)
    ax = axes[0]
    ng = [ar[m]["case_a_sanitizable_b14"]["no_guard"]["token_match_after_fix"] * 100.0 for m in models]
    del4 = [ar[m]["case_a_sanitizable_b14"]["chk_delayed4"]["token_match_after_fix"] * 100.0 for m in models]
    imm = [ar[m]["case_a_sanitizable_b14"]["chk_immediate"]["token_match_after_fix"] * 100.0 for m in models]

    b1 = ax.bar(x - w, ng, width=w, color=C_NOROT, label="No Guard (Unprotected)")
    b2 = ax.bar(x, del4, width=w, color=C_RAND, label="Chk-Delayed4 (4-step window)")
    b3 = ax.bar(x + w, imm, width=w, color=C_FINAL, label="Chk-Immediate (check_every=1)")
    for bars in (b2, b3):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, hv + 1.8, f"{hv:.1f}%", ha="center", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls, fontsize=8.5)
    ax.set_ylabel("Post-Fix Token Match vs. Clean (%, Steps 12–31)")
    ax.set_title("(a) Case A: Sanitizable Out-of-Bound Fault (b14 -> 0)", fontweight="bold")
    ax.set_ylim(0, 128)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True)

    # Panel (b): Case B (Undetectable sign-bit control b15)
    ax = axes[1]
    imm_b = [ar[m]["case_b_undetectable_sign_b15"]["chk_immediate"]["token_match_post_inject"] * 100.0 for m in models]
    del_b = [ar[m]["case_b_undetectable_sign_b15"]["chk_delayed4"]["token_match_post_inject"] * 100.0 for m in models]
    w2 = 0.30
    ax.bar(x - w2/2, imm_b, width=w2, color=C_FOLD, label="Chk-Immediate (b15 control)")
    ax.bar(x + w2/2, del_b, width=w2, color=C_GREEN, alpha=0.85, hatch="//", edgecolor="#145A32", label="Chk-Delayed4 (b15 control)")
    for i, val in enumerate(imm_b):
        ax.text(i, val + 2.0, f"{val:.1f}%", ha="center", fontsize=7.2, fontweight="bold", color="#1B4F72")
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls, fontsize=8.5)
    ax.set_title("(b) Case B: Undetectable Sign-Bit Control (b15)", fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True)
    ax.text(2.0, 10.0, "Identical bars confirm group bounds\nonly act on out-of-bound flips",
            ha="center", va="center", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F8FB", edgecolor="#BDC3C7"))

    fig.tight_layout()
    save_fig(fig, "fig8_autoreg_timing")


def main():
    import argparse
    global BENCHMARK_DIR, EXTENDED_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Generate the eight publication figures as PDF and PNG.")
    parser.add_argument("--runs-dir", default="./results")
    parser.add_argument("--output-dir", default="./figures")
    args = parser.parse_args()
    BENCHMARK_DIR = os.path.join(args.runs_dir, "benchmark")
    EXTENDED_DIR = os.path.join(args.runs_dir, "extended")
    OUT_DIR = args.output_dir
    os.makedirs(OUT_DIR, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    print("ALL 8 FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
