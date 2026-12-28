#!/usr/bin/env python3
"""Generate publication-grade figures for the ALCF Polaris OPAL PI Evaluation Report."""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

ROOT = "/eagle/SPOTTER-AI/jcernuda/clio-opal-2026-12"
OUT_DIR = f"{ROOT}/reports/pi_report_2026_12"
FIG_DIR = f"{OUT_DIR}/figures"
DATA_PATH = f"{OUT_DIR}/data/metrics_summary.json"
os.makedirs(FIG_DIR, exist_ok=True)

with open(DATA_PATH) as f:
    D = json.load(f)

# Cohesive publication style (clean sans-serif, Okabe-Ito-inspired scientific palette)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#4A5568",
    "axes.linewidth": 0.9,
    "grid.color": "#CBD5E0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

# Palette
NAVY = "#1B365D"
BLUE = "#2B6CB0"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
PURPLE = "#6D28D9"
SLATE = "#64748B"
LIGHT_SLATE = "#CBD5E1"
BG_TINT = "#F8FAFC"

MODELS = D["models"]  # already ordered Qwen3.8, Qwen3.5, Granite4.2, Nemotron3.5
MODEL_COLORS = {
    "qwen3.8-27b": NAVY,
    "qwen3.5-35b-a3b-fp8": BLUE,
    "granite-4.2-8b": TEAL,
    "nemotron-3.5-lightning-30b-a3b": AMBER,
}


def save_fig(fig, name):
    png = os.path.join(FIG_DIR, f"{name}.png")
    pdf = os.path.join(FIG_DIR, f"{name}.pdf")
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"Saved {png}")


# ==============================================================================
# FIGURE 1: Agentic Accuracy (228-chain A vs D + 418-chain Expanded) & Failure Modes
# ==============================================================================
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.subplots_adjust(wspace=0.40)

    x = np.arange(len(MODELS)) * 1.15
    w = 0.29
    labels = ["Qwen 3.8\n27B", "Qwen 3.5\n35B-A3B", "Granite 4.2\n8B", "Nemotron 3.5\n30B-A3B"]

    a228_row = [D["accuracy"]["phase1_228"][m["id"]]["A"]["row_accuracy"] * 100 for m in MODELS]
    d228_row = [D["accuracy"]["phase1_228"][m["id"]]["D"]["row_accuracy"] * 100 for m in MODELS]
    d228_ch = [D["accuracy"]["phase1_228"][m["id"]]["D"]["chain_accuracy"] * 100 for m in MODELS]
    d418_row, d418_queued = [], []
    for m in MODELS:
        info = D["accuracy"]["phase1_bis_418"][m["id"]]
        if info.get("status") == "done":
            d418_row.append(info["row_accuracy"] * 100)
            d418_queued.append(False)
        else:
            d418_row.append(0.0)
            d418_queued.append(True)

    b1 = ax1.bar(x - w, a228_row, width=w * 0.94, color=LIGHT_SLATE, edgecolor="#475569", linewidth=0.9, label="228-Chain Baseline (No Capture)")
    b2 = ax1.bar(x, d228_row, width=w * 0.94, color=NAVY, edgecolor="#0F172A", linewidth=0.9, label="228-Chain Full Stack (Prov. + Attn.)")

    for i, (val, is_q) in enumerate(zip(d418_row, d418_queued)):
        if not is_q:
            ax1.bar(x[i] + w, val, width=w * 0.94, color=TEAL, edgecolor="#0F766E", linewidth=0.9,
                    label="418-Chain Expanded (Full Stack)" if i == 1 else None)
            ax1.text(x[i] + w, val + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F766E")
        else:
            ph = 18.0
            ax1.bar(x[i] + w, ph, width=w * 0.94, facecolor="#F1F5F9", edgecolor=CORAL, linewidth=1.2, linestyle="--", hatch="///",
                    label="Queued / In Progress (×)")
            ax1.plot(x[i] + w, ph + 5.0, marker="x", markersize=9.2, markeredgewidth=2.2, color=CORAL)
            ax1.text(x[i] + w + 0.03, ph + 10.5, "Queued", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=CORAL)

    for rect, val in zip(b1, a228_row):
        ax1.text(rect.get_x() + rect.get_width()/2, val + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#334155")
    for rect, val in zip(b2, d228_row):
        ax1.text(rect.get_x() + rect.get_width()/2, val + 4.3, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=NAVY)

    ax1.scatter(x, d228_ch, marker="D", s=54, facecolor="#FDE047", edgecolor="#854D0E", linewidth=1.2, zorder=6,
                label="Full-Chain Accuracy (All Rounds Right, 228)")
    for xi, cv in zip(x, d228_ch):
        ax1.text(xi, cv + 3.0, f"{cv:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.14", fc="#0F172A", ec="none", alpha=0.72), zorder=7)

    mb = D["accuracy"]["phase1_228"]["qwen3.8-27b"]["D"]["majority_baseline"]["overall_accuracy"] * 100
    ax1.axhline(mb, color="#64748B", linestyle=":", linewidth=1.3, zorder=2)
    ax1.text(x[-1] + w + 0.12, mb + 1.5, f"Majority baseline ({mb:.1f}%)", ha="right", va="bottom", fontsize=8.0, style="italic", color="#475569")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontweight="bold", fontsize=9.0)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xlim(x[0] - 0.55, x[-1] + 0.55)
    ax1.set_ylim(0, 96)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.set_title("A. Accuracy Across Models & Benchmark Suites", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0, ncol=2)

    # Panel B: Stacked Outcome Breakdown (Condition D, 683 rounds/model)
    y = np.arange(len(MODELS))[::-1]
    cats = [
        ("correct", "Correct", TEAL),
        ("wrong", "Wrong Answer", "#F59E0B"),
        ("truncated", "Length Truncated", CORAL),
        ("format_error", "Format Error", PURPLE),
    ]
    lefts = np.zeros(len(MODELS))
    for key, lbl, col in cats:
        vals = []
        for m in MODELS:
            v = D["accuracy"]["phase1_228"][m["id"]]["D"]["verdicts"]
            tot = sum(v.values())
            vals.append(100.0 * v.get(key, 0) / tot)
        vals = np.array(vals)
        ax2.barh(y, vals, left=lefts, height=0.54, color=col, edgecolor="white", linewidth=1.0, label=lbl)
        for yi, l, val in zip(y, lefts, vals):
            if val >= 6.5:
                ax2.text(l + val/2, yi, f"{val:.1f}%", ha="center", va="center", fontsize=8.4,
                         fontweight="bold", color="white" if col != "#F59E0B" else "#1E293B")
        lefts += vals

    ax2.set_yticks(y)
    ax2.set_yticklabels([m["label"] for m in MODELS], fontweight="bold", fontsize=9.0)
    ax2.set_xlabel("Share of 683 Benchmark Rounds (%)")
    ax2.set_xlim(0, 100)
    ax2.xaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.set_title("B. Failure-Mode Composition (Full Stack, 228 Chains)", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.2)

    save_fig(fig, "fig1_accuracy_and_failures")


# ==============================================================================
# FIGURE 2: Multi-Round Accuracy Trajectory & Evidence-Block Attention Attribution
# ==============================================================================
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.subplots_adjust(wspace=0.28)

    # Panel A: Per-round accuracy (R1..R4)
    rounds = ["1", "2", "3", "4"]
    rx = np.arange(1, 5)
    markers = {"qwen3.8-27b": "o", "qwen3.5-35b-a3b-fp8": "s", "granite-4.2-8b": "^", "nemotron-3.5-lightning-30b-a3b": "D"}
    round_ns = [D["accuracy"]["phase1_228"]["qwen3.8-27b"]["D"]["by_round"][r]["total"] for r in rounds]

    for m in MODELS:
        mid = m["id"]
        by_r = D["accuracy"]["phase1_228"][mid]["D"]["by_round"]
        ys = [by_r[r]["accuracy"] * 100 for r in rounds]
        ax1.plot(rx, ys, marker=markers[mid], markersize=7.5, linewidth=2.3, color=MODEL_COLORS[mid], label=m["label"])

    # Crisp non-overlapping end-point annotations at Round 4
    ax1.annotate("13.6% (Qwen 3.8 & 3.5)", xy=(4.0, 13.6), xytext=(4.12, 19.5),
                 fontsize=8.0, fontweight="bold", color=NAVY, va="center",
                 arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.8))
    ax1.annotate("6.8% (Nemotron)", xy=(4.0, 6.8), xytext=(4.12, 10.0),
                 fontsize=8.0, fontweight="bold", color=AMBER, va="center",
                 arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.8))
    ax1.annotate("5.1% (Granite)", xy=(4.0, 5.1), xytext=(4.12, 2.5),
                 fontsize=8.0, fontweight="bold", color=TEAL, va="center",
                 arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8))

    ax1.axvspan(3.65, 4.30, color="#FEF2F2", alpha=0.75, zorder=0)
    ax1.text(3.98, 95, "Round 4\nCollapse", ha="center", va="top", fontsize=8.4, fontweight="bold", color=CORAL)

    ax1.set_xticks(rx)
    ax1.set_xticklabels([f"Round {r}\n(n={n})" for r, n in zip(rounds, round_ns)], fontweight="bold")
    ax1.set_ylabel("Row Accuracy (%)")
    ax1.set_xlim(0.75, 5.05)
    ax1.set_ylim(0, 102)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.set_title("A. Multi-Round Reasoning Trajectory (Full Stack)", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.3)

    # Panel B: Evidence-block attention attribution (median share of prompt attention mass)
    blocks_order = ["db_lookup", "stats_lookup", "qc_lookup", "design_lookup", "schema_lookup"]
    block_labels = ["Database\nTable", "Statistical\nSummary", "Quality\nControl", "Experimental\nDesign", "Schema\nDefinition"]
    bx = np.arange(len(blocks_order)) * 1.12
    bw = 0.21

    for idx, m in enumerate(MODELS):
        mid = m["id"]
        bmed = D["block_attention"][mid]["blocks_share_med"]
        vals = [bmed.get(bk, 0.0) * 100 for bk in blocks_order]
        offset = (idx - 1.5) * bw
        bars = ax2.bar(bx + offset, vals, width=bw * 0.90, color=MODEL_COLORS[mid], edgecolor="white", linewidth=0.7, label=m["label"])
        for rect, val in zip(bars, vals):
            if val >= 9.0:
                ax2.text(rect.get_x() + rect.get_width()/2, val + 0.9, f"{val:.0f}%", ha="center", va="bottom",
                         fontsize=7.2, fontweight="bold", color=MODEL_COLORS[mid])

    ax2.set_xticks(bx)
    ax2.set_xticklabels(block_labels, fontweight="bold", fontsize=8.8)
    ax2.set_ylabel("Median Share of Prompt Attention Mass (%)")
    ax2.set_ylim(0, 54)
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.set_title("B. Span-Aligned Attention Mass Across Evidence Blocks", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.3)

    save_fig(fig, "fig2_multiturn_and_attention")


# ==============================================================================
# FIGURE 3: Systems Overhead (Wall-Time Ratio, Decode Throughput, Peak GPU Memory)
# ==============================================================================
def make_fig3():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 5.3))
    fig.subplots_adjust(wspace=0.28, bottom=0.22)

    x = np.arange(len(MODELS)) * 1.15
    labels = ["Qwen 3.8\n27B", "Qwen 3.5\n35B-A3B", "Granite\n4.2 8B", "Nemotron\n3.5 30B"]
    w = 0.29

    # Panel A: Paired Wall-Time Slowdown (x vs Baseline A_start) with 95% bootstrap CI
    a_end_r = [D["overhead"][m["id"]]["A_end"]["paired_wall_ratio_med"] for m in MODELS]
    b_r = [D["overhead"][m["id"]]["B"]["paired_wall_ratio_med"] for m in MODELS]
    d_r = [D["overhead"][m["id"]]["D"]["paired_wall_ratio_med"] for m in MODELS]

    def yerr_from(block):
        lo, hi = [], []
        for m in MODELS:
            rec = D["overhead"][m["id"]][block]
            med = rec["paired_wall_ratio_med"]
            c0, c1 = rec["paired_wall_ratio_ci"]
            lo.append(max(0, med - c0))
            hi.append(max(0, c1 - med))
        return [lo, hi]

    ax1.axhline(1.0, color="#334155", linewidth=1.0, linestyle="-", zorder=1)
    ax1.axhspan(0.985, 1.015, color="#E2E8F0", alpha=0.8, zorder=0)

    r1 = ax1.bar(x - w, a_end_r, width=w * 0.92, yerr=yerr_from("A_end"), capsize=3, color=LIGHT_SLATE, edgecolor="#475569", linewidth=0.8, label="Baseline Drift Check (±1.2%)")
    r2 = ax1.bar(x, b_r, width=w * 0.92, yerr=yerr_from("B"), capsize=3, color=TEAL, edgecolor="#0F766E", linewidth=0.8, label="Provenance Only (Flowcept)")
    r3 = ax1.bar(x + w, d_r, width=w * 0.92, yerr=yerr_from("D"), capsize=3, color=NAVY, edgecolor="#0F172A", linewidth=0.8, label="Full Stack (Prov. + Attn. 10%)")

    for rect, val in zip(r2, b_r):
        ax1.text(rect.get_x() + rect.get_width()/2, val + 0.08, f"{val:.2f}×", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F766E")
    for rect, val in zip(r3, d_r):
        ax1.text(rect.get_x() + rect.get_width()/2, val + 0.08, f"{val:.2f}×", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=NAVY)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontweight="bold", fontsize=8.5)
    ax1.set_ylabel("Paired Wall-Time Ratio (× Baseline)")
    ax1.set_ylim(0, 2.85)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.set_title("A. End-to-End Latency Overhead", pad=10)

    # Panel B: Decode Throughput (tok/s) + Per-Token Hook Latency annotation
    a_tps = [D["overhead"][m["id"]]["A_start"]["decode_tps_med"] for m in MODELS]
    b_tps = [D["overhead"][m["id"]]["B"]["decode_tps_med"] for m in MODELS]
    d_tps = [D["overhead"][m["id"]]["D"]["decode_tps_med"] for m in MODELS]

    ax2.bar(x - w, a_tps, width=w * 0.92, color=LIGHT_SLATE, edgecolor="#475569", linewidth=0.8)
    ax2.bar(x, b_tps, width=w * 0.92, color=TEAL, edgecolor="#0F766E", linewidth=0.8)
    ax2.bar(x + w, d_tps, width=w * 0.92, color=NAVY, edgecolor="#0F172A", linewidth=0.8)

    for i in range(len(MODELS)):
        dt_ms = (1000.0 / d_tps[i]) - (1000.0 / a_tps[i])
        pct = (d_tps[i] / a_tps[i] - 1.0) * 100.0
        ax2.text(x[i] + w, d_tps[i] + 3.5, f"{d_tps[i]:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)
        ax2.text(x[i] - w, a_tps[i] + 3.5, f"{a_tps[i]:.0f}", ha="center", va="bottom", fontsize=7.5, color="#334155")
        top_y = max(a_tps[i], b_tps[i]) + 22
        ax2.text(x[i], top_y, f"{pct:.0f}% tok/s\n(+{dt_ms:.1f} ms/tok)", ha="center", va="bottom", fontsize=7.2,
                 fontweight="bold", color="#1E293B",
                 bbox=dict(boxstyle="round,pad=0.20", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontweight="bold", fontsize=8.5)
    ax2.set_ylabel("Median Decode Throughput (tokens / s)")
    ax2.set_ylim(0, 278)
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.set_title("B. Decode Throughput & Hook Cost", pad=10)

    # Panel C: Peak GPU Memory Footprint (GB)
    a_gpu = [D["overhead"][m["id"]]["A_start"]["gpu_gb_max"] for m in MODELS]
    b_gpu = [D["overhead"][m["id"]]["B"]["gpu_gb_max"] for m in MODELS]
    d_gpu = [D["overhead"][m["id"]]["D"]["gpu_gb_max"] for m in MODELS]

    ax3.bar(x - w, a_gpu, width=w * 0.92, color=LIGHT_SLATE, edgecolor="#475569", linewidth=0.8)
    ax3.bar(x, b_gpu, width=w * 0.92, color=TEAL, edgecolor="#0F766E", linewidth=0.8)
    ax3.bar(x + w, d_gpu, width=w * 0.92, color=NAVY, edgecolor="#0F172A", linewidth=0.8)

    # Clean non-overlapping GPU memory limit markers
    ax3.plot([x[0] - 0.42, x[1] + 0.42], [80, 80], color=CORAL, linestyle="--", linewidth=1.3)
    ax3.text((x[0] + x[1]) / 2, 82.0, "80 GB limit (2×A100)", ha="center", va="bottom", fontsize=7.6, color=CORAL, fontweight="bold")
    ax3.plot([x[2] - 0.42, x[2] + 0.42], [40, 40], color=CORAL, linestyle="--", linewidth=1.3)
    ax3.text(x[2], 43.0, "40 GB\n(1×A100)", ha="center", va="bottom", fontsize=7.4, color=CORAL, fontweight="bold")
    ax3.plot([x[3] - 0.42, x[3] + 0.42], [80, 80], color=CORAL, linestyle="--", linewidth=1.3)
    ax3.text(x[3], 82.0, "80 GB\n(2×A100)", ha="center", va="bottom", fontsize=7.4, color=CORAL, fontweight="bold")

    for i, (ag, dg) in enumerate(zip(a_gpu, d_gpu)):
        delta = dg - ag
        if i == 2:
            ax3.text(x[i] + w, dg - 1.5, f"+{delta:.1f}G", ha="center", va="top",
                     fontsize=5.8, fontweight="bold", color="white")
        else:
            ax3.text(x[i] + w, dg + 0.8, f"+{delta:.1f}G", ha="center", va="bottom",
                     fontsize=7.3, fontweight="bold", color=NAVY)

    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontweight="bold", fontsize=8.5)
    ax3.set_ylabel("Peak Total GPU Memory (GB)")
    ax3.set_ylim(0, 96)
    ax3.yaxis.grid(True)
    ax3.set_axisbelow(True)
    ax3.set_title("C. Peak GPU Memory Footprint", pad=10)

    # Single shared legend centered below all 3 panels
    shared_handles = [
        mpatches.Patch(facecolor=LIGHT_SLATE, edgecolor="#475569", label="Baseline Inference / Drift Check (±1.2%)"),
        mpatches.Patch(facecolor=TEAL, edgecolor="#0F766E", label="Provenance Only — Flowcept (+0.0 GB VRAM)"),
        mpatches.Patch(facecolor=NAVY, edgecolor="#0F172A", label="Full Stack — Provenance + Default Attention Capture (Top-10%)"),
    ]
    fig.legend(handles=shared_handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    save_fig(fig, "fig3_systems_overhead")


# ==============================================================================
# FIGURE 4: Granite 4.2 8B Capture Granularity Pareto & Storage/VRAM Trade-off
# ==============================================================================
def make_fig4():
    gr = D["overhead"]["granite-4.2-8b"]
    configs = [
        ("D_top1", "Top-1% (Ranges)", True),
        ("D", "Top-10% (Default)", True),
        ("D_chunk32", "Chunk-32 (No Ranges)", False),
        ("D_chunk128", "Chunk-128 (No Ranges)", False),
        ("D_top25", "Top-25% (Ranges)", False),
        ("D_layer_stats", "Layer Stats (Top-10%)", False),
        ("D_full", "Full Matrix (Chunk=1)", False),
        ("D_top100", "Top-100% (Ranges)", False),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), gridspec_kw={"width_ratios": [1.10, 1.25]})
    fig.subplots_adjust(wspace=0.44)

    # Panel A: Pareto Scatter (Capture Storage MB [log] vs Paired Wall-Time Slowdown [x])
    ax1.axhspan(1.26, 1.37, color="#ECFDF5", alpha=0.90, zorder=0)
    ax1.annotate("Iso-Latency Plateau (~1.30–1.33× across 84× storage)",
                 xy=(38, 1.37), xytext=(36, 1.84), ha="center", va="center",
                 fontsize=8.1, fontweight="bold", color="#047857",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#6EE7B7", lw=0.9),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1))

    ax1.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.1)
    ax1.text(390, 1.018, "Baseline (1.00×) / Prov. Only (1.01×)", ha="right", va="bottom", fontsize=7.8, style="italic", color="#475569")

    # Explicitly separated non-overlapping label coordinates (x_text, y_text, ha)
    label_pos = {
        "D_top1":        (3.4,   1.56, "left"),
        "D":             (10.5,  1.13, "center"),
        "D_chunk32":     (22.0,  1.58, "center"),
        "D_chunk128":    (46.0,  1.13, "center"),
        "D_top25":       (82.0,  1.58, "center"),
        "D_layer_stats": (52.0,  2.29, "right"),
        "D_full":        (175.0, 1.13, "center"),
        "D_top100":      (265.0, 1.58, "center"),
    }
    short_names = {
        "D_top1":        "Top-1% (Done)\n3.3 MB",
        "D":             "Top-10% (Done)\n28.2 MB",
        "D_chunk32":     "Chunk-32\n(24/90)",
        "D_chunk128":    "Chunk-128\n(24/90)",
        "D_top25":       "Top-25%\n(30/90)",
        "D_layer_stats": "Layer Stats (19/90)\n2.29×, 108 MB",
        "D_full":        "Full Matrix\n(25/90)",
        "D_top100":      "Top-100%\n(27/90)",
    }

    for key, _, _ in configs:
        rec = gr[key]
        mb = rec["capture_mb_med"]
        wr = rec["paired_wall_ratio_med"]
        is_done = rec["done"]
        if is_done:
            ax1.scatter(mb, wr, s=110, facecolor=NAVY, edgecolor="white", linewidth=1.2, zorder=5)
        else:
            col = CORAL if key == "D_layer_stats" else AMBER
            ax1.scatter(mb, wr, s=105, facecolor="white", edgecolor=col, linewidth=2.0, zorder=5)
            ax1.scatter(mb, wr, s=36, marker="x", color=col, linewidth=1.8, zorder=6)

        tx, ty, ha = label_pos[key]
        txt_col = NAVY if is_done else (CORAL if key == "D_layer_stats" else "#92400E")
        ax1.annotate(
            short_names[key],
            xy=(mb, wr), xytext=(tx, ty),
            ha=ha, va="center", fontsize=7.6, fontweight="bold", color=txt_col,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.85, shrinkA=2, shrinkB=5),
        )

    ax1.set_xscale("log")
    ax1.set_xlim(2.0, 440)
    ax1.set_ylim(0.95, 2.55)
    ax1.set_xlabel("Median Capture File Size per Round (MB, log scale)")
    ax1.set_ylabel("Paired Wall-Time Slowdown (× Baseline)")
    ax1.grid(True, which="major")
    ax1.set_axisbelow(True)
    ax1.set_title("A. Latency vs. Capture Storage Trade-Off (Granite 4.2 8B)", pad=10)

    leg_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=NAVY, markersize=8.5, label="Completed (90/90 chains)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=AMBER, markeredgewidth=2, markersize=8.5, label="In Progress (×, paired n/90)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=CORAL, markeredgewidth=2, markersize=8.5, label="Layer Stats In Progress (×, 19/90)"),
    ]
    ax1.legend(handles=leg_handles, loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.9)

    # Panel B: Bar Chart of Capture Storage (MB) + VRAM Delta (+GB)
    y = np.arange(len(configs))[::-1]
    base_gpu = gr["A_start"]["gpu_gb_max"]

    mbs = [gr[k]["capture_mb_med"] for k, _, _ in configs]
    vrams = [gr[k]["gpu_gb_max"] - base_gpu for k, _, _ in configs]
    dones = [gr[k]["done"] for k, _, _ in configs]
    nchs = [gr[k]["n_chains"] for k, _, _ in configs]

    for yi, mb, vr, is_d, nc, (k, lbl, _) in zip(y, mbs, vrams, dones, nchs, configs):
        if is_d:
            ax2.barh(yi, mb, height=0.56, color=NAVY, edgecolor="#0F172A", linewidth=0.9)
            ax2.text(mb + 5.5, yi, f"{mb:.1f} MB  (+{vr:.1f} GB VRAM)", va="center", ha="left",
                     fontsize=8.1, fontweight="bold", color=NAVY)
        else:
            col = CORAL if k == "D_layer_stats" else AMBER
            ax2.barh(yi, mb, height=0.56, facecolor="#FEF3C7" if col == AMBER else "#FEE2E2",
                     edgecolor=col, linewidth=1.2, hatch="///")
            ax2.plot(mb + 9, yi, marker="x", markersize=7.5, markeredgewidth=2.0, color=col)
            ax2.text(mb + 18, yi, f"{mb:.1f} MB (+{vr:.1f}G) [{nc}/90]", va="center", ha="left",
                     fontsize=7.9, fontweight="bold", color="#92400E" if col == AMBER else CORAL)

    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl, _ in configs], fontweight="bold", fontsize=8.5)
    ax2.set_xlabel("Median Capture Size per Round (MB)")
    ax2.set_xlim(0, 465)
    ax2.xaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.set_title("B. Capture Storage & GPU Memory Cost by Setting", pad=10)

    p_done = mpatches.Patch(facecolor=NAVY, edgecolor="#0F172A", label="Completed (90/90)")
    p_prog = mpatches.Patch(facecolor="#FEF3C7", edgecolor=AMBER, hatch="///", label="In Progress (×, n/90)")
    ax2.legend(handles=[p_done, p_prog], loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.1)

    save_fig(fig, "fig4_capture_pareto")


# ==============================================================================
# FIGURE 5: Program Coverage & Phase 2 Adversarial Readiness Matrix
# ==============================================================================
def make_fig5():
    fig, ax = plt.subplots(figsize=(12.8, 4.5))
    cols = [
        "228-Chain\nBaseline",
        "228-Chain Full Stack\n& Bundles",
        "418-Chain\nExpanded Suite",
        "Core Overhead\n(Base / Prov / Full)",
        "Capture Knob\nSweep (8×)",
        "Phase 2 Adversarial\n(9 Arms × 1,932)",
    ]
    rows = [m["label"] + f"\n({m['arch']}, {m['gpus']}×A100)" for m in MODELS]

    grid = [
        [(2, "✓ 228/228\n75.8% row"), (2, "✓ 228 bundles\n8.7 GB"), (0, "× Queued\n(203 new)"), (2, "✓ 5/5 blocks\n1.52× wall"), (-1, "Scope:\nGranite 8B"), (0, "× Queued\n9 arms ready")],
        [(2, "✓ 228/228\n67.6% row"), (2, "✓ 228 bundles\n12.8 GB"), (2, "✓ 418/418\n63.4% row"), (2, "✓ 5/5 blocks\n2.44× wall"), (-1, "Scope:\nGranite 8B"), (0, "× Queued\n9 arms ready")],
        [(2, "✓ 228/228\n48.6% row"), (2, "✓ 228 bundles\n38.3 GB"), (2, "✓ 418/418\n47.5% row"), (1, "× 4/5 done\n1 block 74/90"), (1, "× 1/7 done\n6 in progress"), (0, "× Queued\n9 arms ready")],
        [(2, "✓ 228/228\n28.3% row"), (2, "✓ 228 bundles\n29.5 GB"), (2, "✓ 418/418\n23.2% row"), (2, "✓ 5/5 blocks\n2.42× wall"), (-1, "Scope:\nGranite 8B"), (0, "× Queued\n9 arms ready")],
    ]

    n_rows, n_cols = len(rows), len(cols)
    for r in range(n_rows):
        for c in range(n_cols):
            status, txt = grid[r][c]
            y = n_rows - 1 - r
            if status == 2:
                fc, ec, tc, hatch = "#CCFBF1", "#0F766E", "#0F766E", None
            elif status == 1:
                fc, ec, tc, hatch = "#FEF3C7", AMBER, "#92400E", "///"
            elif status == 0:
                fc, ec, tc, hatch = "#F1F5F9", "#64748B", "#334155", "///"
            else:
                fc, ec, tc, hatch = "#F8FAFC", "#CBD5E1", "#94A3B8", None

            rect = mpatches.FancyBboxPatch(
                (c + 0.06, y + 0.09), 0.88, 0.82,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=fc, edgecolor=ec, linewidth=1.3 if status >= 0 else 0.8,
                hatch=hatch,
            )
            ax.add_patch(rect)
            bbox_kw = dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.84) if hatch else None
            ax.text(c + 0.5, y + 0.5, txt, ha="center", va="center",
                    fontsize=8.2, fontweight="bold" if status >= 0 else "normal", color=tc, bbox=bbox_kw)

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels(cols, fontweight="bold", fontsize=8.9)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels(rows[::-1], fontweight="bold", fontsize=8.8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Evaluation Program Coverage Matrix (Dec 28, 2026 — 1,521 Verified Bundles / 152.4 GB Archived)",
                 pad=34, fontsize=11.5, fontweight="bold", color=NAVY)

    leg = [
        mpatches.Patch(facecolor="#CCFBF1", edgecolor="#0F766E", label="Complete (✓)"),
        mpatches.Patch(facecolor="#FEF3C7", edgecolor=AMBER, hatch="///", label="In Progress (×)"),
        mpatches.Patch(facecolor="#F1F5F9", edgecolor="#64748B", hatch="///", label="Queued on Polaris (×)"),
        mpatches.Patch(facecolor="#F8FAFC", edgecolor="#CBD5E1", label="Single-GPU Scope Only"),
    ]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=4,
              frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.6)

    save_fig(fig, "fig5_program_coverage")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All 5 figures generated successfully.")
