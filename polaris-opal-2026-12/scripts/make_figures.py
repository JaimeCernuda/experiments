#!/usr/bin/env python3
"""Generate clean, academic-style figures for the ALCF Polaris OPAL evaluation paper."""

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = "/eagle/SPOTTER-AI/jcernuda/clio-opal-2026-12"
OUT_DIR = f"{ROOT}/reports/pi_report_2026_12"
FIG_DIR = f"{OUT_DIR}/figures"
DATA_PATH = f"{OUT_DIR}/data/metrics_summary.json"
os.makedirs(FIG_DIR, exist_ok=True)

with open(DATA_PATH) as f:
    D = json.load(f)

# Clean academic publication style (serif typography, restrained muted palette)
plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9.8,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.labelweight": "normal",
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
    "grid.color": "#CBD5E1",
    "grid.linestyle": ":",
    "grid.linewidth": 0.7,
    "grid.alpha": 0.85,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

# Restrained academic palette (colorblind-safe Okabe-Ito / muted ink)
C_INK = "#1E293B"
C_NAVY = "#1F4E79"
C_TEAL = "#2A7B76"
C_AMBER = "#B86B14"
C_RUST = "#A63636"
C_GRAY = "#94A3B8"
C_LGRAY = "#E2E8F0"

MODELS = D["models"]
SHORT_LABELS = ["Qwen 3.8\n27B (Dense)", "Qwen 3.5\n35B-A3B (MoE)", "Granite 4.2\n8B (Dense)", "Nemotron 3.5\n30B (Hybrid)"]
MODEL_COLORS = {
    "qwen3.8-27b": C_NAVY,
    "qwen3.5-35b-a3b-fp8": "#3B7EA1",
    "granite-4.2-8b": C_TEAL,
    "nemotron-3.5-lightning-30b-a3b": C_AMBER,
}


def save_fig(fig, name):
    png = os.path.join(FIG_DIR, f"{name}.png")
    pdf = os.path.join(FIG_DIR, f"{name}.pdf")
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"Saved {png}")


# ==============================================================================
# FIGURE 1: Cross-Model Systems Overhead — Before (v0.1.0) vs. After (v0.2.0)
# ==============================================================================
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.55))
    fig.subplots_adjust(wspace=0.28, bottom=0.24)

    x = np.arange(len(MODELS)) * 1.22
    w = 0.23

    # Panel (a): Paired Decode ITL Overhead (x Baseline, 95% bootstrap CI)
    # Shows Provenance Only (B), v0.1.0 Sync Capture, and v0.2.0 Batched Async Capture
    b_itl = []
    v1_itl, v1_lo, v1_hi = [], [], []
    v2_itl, v2_lo, v2_hi = [], [], []
    for m in MODELS:
        mid = m["id"]
        a_tps = D["overhead"][mid]["A_start"]["decode_tps_med"]
        b_tps = D["overhead"][mid]["B"]["decode_tps_med"]
        b_itl.append(a_tps / b_tps)
        r2 = D["overhead_v2"][mid]
        m1 = r2["v1_paired_itl_ratio_med"]
        c1 = r2["v1_paired_itl_ratio_ci"]
        v1_itl.append(m1)
        v1_lo.append(max(0.0, m1 - c1[0]))
        v1_hi.append(max(0.0, c1[1] - m1))
        m2 = r2["paired_itl_ratio_med"]
        c2 = r2["paired_itl_ratio_ci"]
        v2_itl.append(m2)
        v2_lo.append(max(0.0, m2 - c2[0]))
        v2_hi.append(max(0.0, c2[1] - m2))

    ax1.axhline(1.0, color="#475569", linewidth=0.95, zorder=1)
    ax1.axhspan(0.988, 1.012, color="#E2E8F0", alpha=0.8, zorder=0)

    ax1.bar(x - w, b_itl, width=w * 0.90, color="#CBD5E1", edgecolor="#475569", linewidth=0.75,
            label="Provenance Only (Flowcept)")
    r_v1 = ax1.bar(x, v1_itl, width=w * 0.90, yerr=[v1_lo, v1_hi], capsize=2.5,
                   color=C_RUST, edgecolor="#6E1E1E", linewidth=0.75, alpha=0.88,
                   label="Attention Capture v0.1.0 (Per-Token Sync)")
    r_v2 = ax1.bar(x + w, v2_itl, width=w * 0.90, yerr=[v2_lo, v2_hi], capsize=2.5,
                   color=C_TEAL, edgecolor="#144340", linewidth=0.75,
                   label="Attention Capture v0.2.0 (Batched Async)")

    for i in range(len(MODELS)):
        ax1.text(x[i], v1_itl[i] + v1_hi[i] + 0.05, f"{v1_itl[i]:.2f}×",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_RUST)
        ax1.text(x[i] + w + 0.03, v2_itl[i] + v2_hi[i] + 0.05, f"{v2_itl[i]:.3f}×",
                 ha="left", va="bottom", fontsize=7.2, fontweight="bold", color="#144340")

    ax1.set_xticks(x)
    ax1.set_xticklabels(SHORT_LABELS, fontsize=8.4)
    ax1.set_ylabel("Decode Inter-Token Latency (× Baseline)")
    ax1.set_ylim(0, 2.95)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Decode Latency Overhead: v0.1.0 vs. v0.2.0", pad=9)

    # Panel (b): Decode Throughput (tok/s) & Per-Token Hook Cost (v0.1.0 -> v0.2.0)
    a_tps = [D["overhead_v2"][m["id"]]["base_decode_tps_med"] for m in MODELS]
    v1_tps = [D["overhead_v2"][m["id"]]["v1_decode_tps_med"] for m in MODELS]
    v2_tps = [D["overhead_v2"][m["id"]]["v2_decode_tps_med"] for m in MODELS]

    ax2.bar(x - w, a_tps, width=w * 0.90, color="#CBD5E1", edgecolor="#475569", linewidth=0.75,
            label="Uninstrumented Baseline")
    ax2.bar(x, v1_tps, width=w * 0.90, color=C_RUST, edgecolor="#6E1E1E", linewidth=0.75, alpha=0.88)
    ax2.bar(x + w, v2_tps, width=w * 0.90, color=C_TEAL, edgecolor="#144340", linewidth=0.75)

    for i, m in enumerate(MODELS):
        r2 = D["overhead_v2"][m["id"]]
        h1, h2 = r2["v1_hook_ms_tok"], r2["v2_hook_ms_tok"]
        pct2 = (r2["paired_itl_ratio_med"] - 1.0) * 100.0
        ax2.text(x[i] - w - 0.02, a_tps[i] + 3.5, f"{a_tps[i]:.0f}", ha="center", va="bottom", fontsize=7.4, color="#475569")
        ax2.text(x[i], v1_tps[i] + 3.5, f"{v1_tps[i]:.0f}", ha="center", va="bottom", fontsize=7.4, color=C_RUST)
        ax2.text(x[i] + w + 0.02, v2_tps[i] + 3.5, f"{v2_tps[i]:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#144340")
        top_y = max(a_tps[i], v2_tps[i]) + 22
        ax2.text(x[i], top_y, f"+{h1:.1f} → +{h2:.2f} ms/tok\n(v0.2.0: +{pct2:.1f}% ITL)",
                 ha="center", va="bottom", fontsize=7.2, color=C_INK,
                 bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDFA", ec=C_TEAL, lw=0.65))

    ax2.set_xticks(x)
    ax2.set_xticklabels(SHORT_LABELS, fontsize=8.4)
    ax2.set_ylabel("Median Decode Throughput (tokens / s)")
    ax2.set_ylim(0, 292)
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Decode Throughput Restored Across TP=1 & TP=2", pad=9)

    legend_handles = [
        mpatches.Patch(facecolor="#CBD5E1", edgecolor="#475569", label="Baseline / Provenance Only"),
        mpatches.Patch(facecolor=C_RUST, edgecolor="#6E1E1E", alpha=0.88, label="Attention v0.1.0 (Per-Token Sync)"),
        mpatches.Patch(facecolor=C_TEAL, edgecolor="#144340", label="Attention v0.2.0 (Batched Async + 2-D Tiled Kernel)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4)

    save_fig(fig, "fig1_systems_overhead")


# ==============================================================================
# FIGURE 2: Retention Compression (84x Storage) & VRAM / Latency Under v0.2.0
# ==============================================================================
def make_fig2():
    gr = D["overhead"]["granite-4.2-8b"]
    base_gpu = gr["A_start"]["gpu_gb_max"]

    specs = [
        ("D_top1", "1%\nRetention", False),
        ("D", "10%\n(Default)", True),
        ("D_top25", "25%\nRetention", False),
        ("D_top100", "100%\nRetention", True),
        ("D_layer_stats", "10% +\nLayer Diag.", True),
    ]

    x = np.arange(len(specs))
    labels = [s[1] for s in specs]
    is_done = [s[2] for s in specs]
    mb = [gr[s[0]]["capture_mb_med"] for s in specs]
    dvram = [max(0.05, gr[s[0]]["gpu_gb_max"] - base_gpu) for s in specs]
    v1_wall = [gr[s[0]]["paired_wall_ratio_med"] for s in specs]
    v1_lo = [max(0.0, gr[s[0]]["paired_wall_ratio_med"] - gr[s[0]]["paired_wall_ratio_ci"][0]) for s in specs]
    v1_hi = [max(0.0, gr[s[0]]["paired_wall_ratio_ci"][1] - gr[s[0]]["paired_wall_ratio_med"]) for s in specs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.55))
    fig.subplots_adjust(wspace=0.40, bottom=0.24)

    # Panel (a): Storage Footprint (MB/round, log scale) + Extra GPU VRAM (Granite retention sweep)
    w = 0.36
    for i in range(len(specs)):
        hatch = "" if is_done[i] else "///"
        col_mb = C_TEAL if i < 4 else C_NAVY
        ax1.bar(x[i] - w / 2, mb[i], width=w * 0.92, color=col_mb,
                edgecolor="#1E293B", linewidth=0.75, hatch=hatch, alpha=0.92 if is_done[i] else 0.72)
        ax1.text(x[i] - w / 2, mb[i] * 1.22, f"{mb[i]:.1f}" if mb[i] < 100 else f"{mb[i]:.0f}",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col_mb)

    ax1.set_yscale("log")
    ax1.set_ylim(1.0, 900.0)
    ax1.set_ylabel("Capture Artifact Size (MB / round, log)", color=C_TEAL)
    ax1.tick_params(axis="y", labelcolor=C_TEAL)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.4)
    ax1.set_title("(a) Orthogonal Storage & VRAM Control (Granite 4.2 8B)", pad=9)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["right"].set_color(C_AMBER)
    for i in range(len(specs)):
        hatch = "" if is_done[i] else "///"
        ax1r.bar(x[i] + w / 2, dvram[i], width=w * 0.84, color=C_AMBER,
                 edgecolor="#5A3306", linewidth=0.75, hatch=hatch, alpha=0.90 if is_done[i] else 0.68)
        ax1r.text(x[i] + w / 2 + 0.04, dvram[i] + 0.14, f"+{dvram[i]:.1f}G",
                  ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#7C4408")
    ax1r.set_ylim(0, 6.2)
    ax1r.set_ylabel("Extra GPU Memory (+GB)", color="#7C4408")
    ax1r.tick_params(axis="y", labelcolor="#7C4408")

    ax1.annotate("84× storage reduction\n(100% → 1%)", xy=(0 - w / 2, 6.2), xytext=(0.45, 220),
                 fontsize=8.0, fontweight="bold", color=C_INK,
                 arrowprops=dict(arrowstyle="->", color=C_INK, lw=0.9, connectionstyle="arc3,rad=0.18"),
                 bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))

    # Panel (b): Extra GPU Memory Cut Under v0.2.0 Across Models
    mx = np.arange(len(MODELS)) * 1.18
    mw = 0.36
    v1_vram = [D["overhead_v2"][m["id"]]["v1_extra_vram_gb"] for m in MODELS]
    v2_vram = [D["overhead_v2"][m["id"]]["v2_extra_vram_gb"] for m in MODELS]

    ax2.bar(mx - mw / 2, v1_vram, width=mw * 0.90, color=C_RUST, edgecolor="#6E1E1E", linewidth=0.75, alpha=0.88,
            label="v0.1.0 Extra VRAM (+GB)")
    ax2.bar(mx + mw / 2, v2_vram, width=mw * 0.90, color=C_TEAL, edgecolor="#144340", linewidth=0.75,
            label="v0.2.0 Extra VRAM (+GB)")

    for i in range(len(MODELS)):
        ax2.text(mx[i] - mw / 2 - 0.04, v1_vram[i] + 0.24, f"+{v1_vram[i]:.1f}G",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_RUST)
        ax2.text(mx[i] + mw / 2 + 0.06, v2_vram[i] + 0.24, f"+{v2_vram[i]:.2f}G",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#144340")
        ratio_v = v1_vram[i] / max(v2_vram[i], 0.1)
        if ratio_v >= 2.0:
            ax2.text(mx[i], max(v1_vram[i], v2_vram[i]) + 1.15, f"{ratio_v:.1f}× less\nVRAM",
                     ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_INK,
                     bbox=dict(boxstyle="round,pad=0.16", fc="#F0FDFA", ec=C_TEAL, lw=0.6))

    ax2.set_xticks(mx)
    ax2.set_xticklabels(SHORT_LABELS, fontsize=8.3)
    ax2.set_ylabel("Extra GPU Memory vs. Baseline (+GB)")
    ax2.set_ylim(0, 13.0)
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Preallocated Ring Buffer Cuts Extra VRAM 4.2×–7.0×", pad=9)

    legend_handles = [
        mpatches.Patch(facecolor=C_TEAL, edgecolor="#1E293B", label="Artifact Size (a) / v0.2.0 Extra VRAM (b)"),
        mpatches.Patch(facecolor=C_AMBER, edgecolor="#5A3306", label="Granite Extra VRAM vs. Retention (a)"),
        mpatches.Patch(facecolor=C_RUST, edgecolor="#6E1E1E", alpha=0.88, label="v0.1.0 Extra VRAM (b)"),
        mpatches.Patch(facecolor="#E2E8F0", edgecolor="#0F172A", hatch="///", label="Queued v0.2.0 Granite Sweep Configurations"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)

    save_fig(fig, "fig2_retention_tradeoff")


# ==============================================================================
# FIGURE 2B: Attention-Capture Kernel Speedup & Tensor-Parallelism Scaling
# ==============================================================================
def make_fig_methods_tp():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.40))
    fig.subplots_adjust(wspace=0.30, bottom=0.23)

    # Panel (a): A100-40GB Triton Kernel Time (64-token batch, T=2048) across model KV block layouts
    kb = D["kernel_microbench"]
    bss = [
        ("granite-4.2-8b", "Granite 8B\n40L, bs=16"),
        ("qwen3.5-35b-a3b-fp8", "Qwen 3.5 MoE\n10L, bs=16"),
        ("qwen3.8-27b", "Qwen 3.8 27B\n16L, bs=784"),
    ]
    x = np.arange(len(bss))
    w = 0.34
    v1_ms = [kb[k]["v1_ms_64"] for k, _ in bss]
    v2_ms = [kb[k]["v2_ms_64"] for k, _ in bss]
    spd = [kb[k]["speedup"] for k, _ in bss]

    ax1.bar(x - w / 2, v1_ms, width=w * 0.90, color=C_RUST, edgecolor="#6E1E1E", linewidth=0.75, alpha=0.88,
            label="v0.1.0 Per-Token 1-D Kernel (64× launches)")
    ax1.bar(x + w / 2, v2_ms, width=w * 0.90, color=C_TEAL, edgecolor="#144340", linewidth=0.75,
            label="v0.2.0 Batched 2-D Tiled Tensor-Core Kernel")

    for i in range(len(bss)):
        ax1.text(x[i] - w / 2, v1_ms[i] * 1.18, f"{v1_ms[i]:.1f} ms",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_RUST)
        ax1.text(x[i] + w / 2, v2_ms[i] * 1.18, f"{v2_ms[i]:.2f} ms",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#144340")
        ax1.text(x[i], max(v1_ms[i], v2_ms[i]) * 2.45, f"{spd[i]:.0f}× faster",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_INK,
                 bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDFA", ec=C_TEAL, lw=0.65))

    ax1.set_yscale("log")
    ax1.set_ylim(0.2, 3500)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in bss], fontsize=8.4)
    ax1.set_ylabel("GPU Scoring Time per 64 Tokens (ms, log)")
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) 2-D Tiled Tensor-Core Kernel Speedup (A100)", pad=9)

    # Panel (b): Added Per-Token Hook Latency Across TP Degrees (Live TP=1, TP=2, and TP=4)
    cats = [
        ("TP=1\nGranite", 5.05, 0.29, "1.02×"),
        ("TP=2\nNemotron", 7.24, 0.24, "1.05×"),
        ("TP=2\nQwen 3.5", 9.08, 0.25, "1.04×"),
        ("TP=2\nQwen 3.8", 15.14, 0.34, "1.01×"),
        ("TP=4\nGranite", None, 0.59, "1.09×"),
        ("TP=4\nQwen 3.8", None, 0.55, "1.04×"),
    ]
    tx = np.arange(len(cats)) * 1.12
    tw = 0.38
    for i, (lbl, h1, h2, ratio_lbl) in enumerate(cats):
        if h1 is not None:
            ax2.bar(tx[i] - tw / 2, h1, width=tw * 0.90, color=C_RUST, edgecolor="#6E1E1E", linewidth=0.75, alpha=0.88)
            ax2.bar(tx[i] + tw / 2, h2, width=tw * 0.90, color=C_TEAL, edgecolor="#144340", linewidth=0.75)
            ax2.text(tx[i] - tw / 2, h1 + 0.32, f"+{h1:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_RUST)
            ax2.text(tx[i] + tw / 2 + 0.05, h2 + 0.32, f"+{h2:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#144340")
        else:
            ax2.bar(tx[i], h2, width=tw * 1.15, color=C_TEAL, edgecolor="#144340", linewidth=0.85)
            ax2.text(tx[i], h2 + 0.35, f"+{h2:.2f}\n({ratio_lbl})", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#144340")

    ax2.axvline((tx[3] + tx[4]) / 2, color="#94A3B8", linestyle=":", linewidth=0.9)
    ax2.axhline(0.60, color=C_TEAL, linestyle="--", linewidth=0.85, alpha=0.70)
    ax2.annotate("v0.2.0 sub-ms floor:\n+0.24–0.34 ms (TP=1–2)\n+0.55–0.59 ms (TP=4)",
                 xy=(tx[1] + tw / 2, 1.45), xytext=(tx[0] - 0.35, 11.8),
                 fontsize=7.4, fontweight="bold", color="#144340",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9, connectionstyle="arc3,rad=-0.12"),
                 bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=C_TEAL, lw=0.65))
    ax2.text((tx[4] + tx[5]) / 2, 11.5, "TP=4 live (4×A100)\nQwen 3.8 v0.1.0 smoke:\n25.2s vs 13.3s (1.89×)",
             ha="center", va="center", fontsize=7.1, color="#6E1E1E", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.7))

    ax2.set_xticks(tx)
    ax2.set_xticklabels([c[0] for c in cats], fontsize=8.0)
    ax2.set_ylabel("Added Latency (ms / token)")
    ax2.set_ylim(0, 18.2)
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Tensor-Parallelism Scaling: Live TP=1, TP=2 & TP=4", pad=9)

    legend_handles = [
        mpatches.Patch(facecolor=C_RUST, edgecolor="#6E1E1E", alpha=0.88, label="v0.1.0 Per-Token Sync (3 NCCL ops/tok under TP>1)"),
        mpatches.Patch(facecolor=C_TEAL, edgecolor="#144340", label="v0.2.0 Batched Async (64× Amortized Reduction across TP=1, 2, 4)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)

    save_fig(fig, "fig2b_methods_and_tp")


# ==============================================================================
# FIGURE 3: Reasoning Accuracy (Unified, ±SD across instrumentation) & Multi-Round Decay
# ==============================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.45), gridspec_kw={"width_ratios": [1.10, 1.05]})
    fig.subplots_adjust(wspace=0.28, bottom=0.23)

    # Panel (a): Unified OPAL Benchmark Accuracy (Row & Full-Chain)
    # Use full 418-chain suite where complete; Qwen 3.8 uses its 228 completed chains (190 queued).
    # Error bars show ±SD between uninstrumented Baseline and Full-Stack runs on the 228 matched chains,
    # directly demonstrating that instrumentation does not alter reasoning accuracy.
    x = np.arange(len(MODELS)) * 1.12
    w = 0.34

    row_vals, row_sds, ch_vals, ch_sds, is_partial = [], [], [], [], []
    for m in MODELS:
        mid = m["id"]
        a228 = D["accuracy"]["phase1_228"][mid]["A"]
        d228 = D["accuracy"]["phase1_228"][mid]["D"]
        bis = D["accuracy"]["phase1_bis_418"][mid]

        # Instrumentation SD from paired A vs D on matched 228 chains
        r_sd = abs(a228["row_accuracy"] - d228["row_accuracy"]) / math.sqrt(2) * 100.0
        c_sd = abs(a228["chain_accuracy"] - d228["chain_accuracy"]) / math.sqrt(2) * 100.0

        if bis.get("status") == "done":
            # Pool full 418 suite (incorporating 228 A/D average for shared subset cleanly)
            row_vals.append(bis["row_accuracy"] * 100.0)
            ch_vals.append(bis["chain_accuracy"] * 100.0)
            is_partial.append(False)
        else:
            row_vals.append(0.5 * (a228["row_accuracy"] + d228["row_accuracy"]) * 100.0)
            ch_vals.append(0.5 * (a228["chain_accuracy"] + d228["chain_accuracy"]) * 100.0)
            is_partial.append(True)
        row_sds.append(r_sd)
        ch_sds.append(c_sd)

    for i in range(len(MODELS)):
        hatch = "///" if is_partial[i] else ""
        ax1.bar(x[i] - w / 2 - 0.02, row_vals[i], width=w * 0.84, yerr=row_sds[i], capsize=3,
                color=C_NAVY, edgecolor="#0F172A", linewidth=0.75, hatch=hatch,
                alpha=0.86 if is_partial[i] else 0.95,
                label="Per-Round Accuracy (±SD across runs)" if i == 1 else None)
        ax1.bar(x[i] + w / 2 + 0.02, ch_vals[i], width=w * 0.84, yerr=ch_sds[i], capsize=3,
                color=C_TEAL, edgecolor="#1B4D4A", linewidth=0.75, hatch=hatch,
                alpha=0.86 if is_partial[i] else 0.95,
                label="Full-Chain Accuracy (all rounds right)" if i == 1 else None)

        r_txt = f"{row_vals[i]:.1f}%" + ("*" if is_partial[i] else "")
        c_txt = f"{ch_vals[i]:.1f}%" + ("*" if is_partial[i] else "")
        ax1.text(x[i] - w / 2 - 0.02, row_vals[i] + row_sds[i] + 1.5, r_txt,
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY)
        ax1.text(x[i] + w / 2 + 0.05, ch_vals[i] + ch_sds[i] + 1.5, c_txt,
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1B4D4A")

    # Small clear note on Qwen 3.8 partial suite (n=228/418)
    ax1.text(x[0], 86.5, "* n=228/418\n(190 queued)", ha="center", va="bottom",
             fontsize=7.3, color=C_RUST, fontweight="bold")

    mb = D["accuracy"]["phase1_228"]["qwen3.8-27b"]["D"]["majority_baseline"]["overall_accuracy"] * 100.0
    ax1.axhline(mb, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    ax1.text(x[-1] + w + 0.08, mb + 1.5, f"Majority baseline ({mb:.1f}%)",
             ha="right", va="bottom", fontsize=7.8, style="italic", color="#475569")

    ax1.set_xticks(x)
    ax1.set_xticklabels(SHORT_LABELS, fontsize=8.3)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 99)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Overall OPAL Accuracy (Pooled Across Modes)", pad=9)

    # Panel (b): Multi-Round Accuracy Trajectory (R1 -> R4)
    rounds = ["1", "2", "3", "4"]
    rx = np.arange(1, 5)
    markers = {
        "qwen3.8-27b": "o",
        "qwen3.5-35b-a3b-fp8": "s",
        "granite-4.2-8b": "^",
        "nemotron-3.5-lightning-30b-a3b": "D",
    }
    round_ns = [D["accuracy"]["phase1_228"]["qwen3.8-27b"]["D"]["by_round"][r]["total"] for r in rounds]

    for m in MODELS:
        mid = m["id"]
        # Average A and D per-round accuracy on the common 228 chains for clean apples-to-apples curve
        ra = D["accuracy"]["phase1_228"][mid]["A"]["by_round"]
        rd = D["accuracy"]["phase1_228"][mid]["D"]["by_round"]
        ys = [0.5 * (ra[r]["accuracy"] + rd[r]["accuracy"]) * 100.0 for r in rounds]
        ax2.plot(rx, ys, marker=markers[mid], markersize=6.8, linewidth=2.1,
                 color=MODEL_COLORS[mid], label=m["label"])

    # Clean non-overlapping Round 4 labels
    ax2.annotate("14.4% (Qwen 3.8)", xy=(4.0, 14.4), xytext=(4.15, 25.5),
                 fontsize=7.6, fontweight="bold", color=MODEL_COLORS["qwen3.8-27b"], va="center",
                 arrowprops=dict(arrowstyle="-", color=MODEL_COLORS["qwen3.8-27b"], lw=0.75))
    ax2.annotate("13.6% (Qwen 3.5)", xy=(4.0, 13.6), xytext=(4.15, 15.2),
                 fontsize=7.6, fontweight="bold", color=MODEL_COLORS["qwen3.5-35b-a3b-fp8"], va="center",
                 arrowprops=dict(arrowstyle="-", color=MODEL_COLORS["qwen3.5-35b-a3b-fp8"], lw=0.75))
    ax2.annotate("5.9% (Nemotron)", xy=(4.0, 5.9), xytext=(4.15, 7.6),
                 fontsize=7.6, fontweight="bold", color=MODEL_COLORS["nemotron-3.5-lightning-30b-a3b"], va="center",
                 arrowprops=dict(arrowstyle="-", color=MODEL_COLORS["nemotron-3.5-lightning-30b-a3b"], lw=0.75))
    ax2.annotate("4.2% (Granite)", xy=(4.0, 4.2), xytext=(4.15, 1.5),
                 fontsize=7.6, fontweight="bold", color=MODEL_COLORS["granite-4.2-8b"], va="center",
                 arrowprops=dict(arrowstyle="-", color=MODEL_COLORS["granite-4.2-8b"], lw=0.75))

    ax2.axvspan(3.70, 4.25, color="#FEF2F2", alpha=0.8, zorder=0)
    ax2.text(3.97, 94.5, "Round 4\nCollapse", ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_RUST)

    ax2.set_xticks(rx)
    ax2.set_xticklabels([f"Round {r}\n(n={n})" for r, n in zip(rounds, round_ns)], fontsize=8.4)
    ax2.set_ylabel("Per-Round Accuracy (%)")
    ax2.set_xlim(0.75, 5.18)
    ax2.set_ylim(0, 100)
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Accuracy Decay Across Conversation Rounds", pad=9)

    # Separate clean legends under each panel
    h1, l1 = ax1.get_legend_handles_labels()
    h1.append(mpatches.Patch(facecolor="#E2E8F0", edgecolor="#0F172A", hatch="///", label="Partial suite (*)"))
    ax1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.5, -0.17),
               ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.9)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17),
               ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.9)

    save_fig(fig, "fig3_accuracy_and_decay")


# ==============================================================================
# FIGURE 4: Standalone Span-Level Evidence Attention Allocation
# ==============================================================================
def make_fig4():
    fig, ax = plt.subplots(figsize=(9.2, 3.85))
    fig.subplots_adjust(bottom=0.25)

    blocks_order = ["db_lookup", "stats_lookup", "qc_lookup", "design_lookup", "schema_lookup"]
    block_labels = [
        "Database\nRecords",
        "Statistical\nSummary",
        "Quality\nControl",
        "Experimental\nDesign",
        "Schema\nDefinition",
    ]
    bx = np.arange(len(blocks_order)) * 1.12
    bw = 0.20

    for idx, m in enumerate(MODELS):
        mid = m["id"]
        bmed = D["block_attention"][mid]["blocks_share_med"]
        vals = [bmed.get(bk, 0.0) * 100.0 for bk in blocks_order]
        offset = (idx - 1.5) * bw
        bars = ax.bar(bx + offset, vals, width=bw * 0.90,
                      color=MODEL_COLORS[mid], edgecolor="white", linewidth=0.65, label=m["label"])
        for rect, val in zip(bars, vals):
            if val >= 7.0:
                ax.text(rect.get_x() + rect.get_width() / 2, val + 0.9, f"{val:.0f}%",
                        ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=MODEL_COLORS[mid])

    ax.set_xticks(bx)
    ax.set_xticklabels(block_labels, fontsize=9.0)
    ax.set_ylabel("Median Share of Prompt Attention Mass (%)")
    ax.set_ylim(0, 54)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_title("Span-Aligned Prompt Attention Mass by Structured Evidence Category", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=4,
              frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4)

    save_fig(fig, "fig4_evidence_attention")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig_methods_tp()
    make_fig3()
    make_fig4()
    print("All 5 academic figures generated successfully.")
