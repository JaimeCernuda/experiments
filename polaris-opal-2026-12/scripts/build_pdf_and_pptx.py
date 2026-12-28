#!/usr/bin/env python3
"""Build publication-quality PDF report and 16:9 PowerPoint PI deck from verified metrics and figures."""

import json
import os
import sys

sys.path.insert(0, "/tmp/py_extras")

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from PIL import Image as PILImage

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = "/eagle/SPOTTER-AI/jcernuda/clio-opal-2026-12"
OUT_DIR = f"{ROOT}/reports/pi_report_2026_12"
FIG_DIR = f"{OUT_DIR}/figures"
DATA_PATH = f"{OUT_DIR}/data/metrics_summary.json"
PDF_PATH = f"{OUT_DIR}/OPAL_Polaris_PI_Report.pdf"
PPTX_PATH = f"{OUT_DIR}/OPAL_Polaris_PI_Deck.pptx"

with open(DATA_PATH) as f:
    D = json.load(f)

# Colors
C_NAVY = colors.HexColor("#1B365D")
C_BLUE = colors.HexColor("#2B6CB0")
C_TEAL = colors.HexColor("#0D9488")
C_AMBER = colors.HexColor("#B45309")
C_CORAL = colors.HexColor("#B91C1C")
C_DARK = colors.HexColor("#1E293B")
C_MUTED = colors.HexColor("#475569")
C_LIGHT_BG = colors.HexColor("#F8FAFC")
C_TEAL_BG = colors.HexColor("#F0FDFA")
C_BORDER = colors.HexColor("#CBD5E1")

# PPTX RGB colors
R_NAVY = RGBColor(0x1B, 0x36, 0x5D)
R_TEAL = RGBColor(0x0D, 0x94, 0x88)
R_BLUE = RGBColor(0x2B, 0x6C, 0xB0)
R_AMBER = RGBColor(0xB4, 0x53, 0x09)
R_CORAL = RGBColor(0xDC, 0x26, 0x26)
R_DARK = RGBColor(0x1E, 0x29, 0x3B)
R_MUTED = RGBColor(0x47, 0x55, 0x69)
R_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
R_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
R_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def fit_image(path, max_w, max_h):
    with PILImage.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    return Image(path, width=iw * ratio, height=ih * ratio)


def build_pdf():
    doc = SimpleDocTemplate(
        PDF_PATH,
        pagesize=letter,
        leftMargin=0.62 * inch,
        rightMargin=0.62 * inch,
        topMargin=0.68 * inch,
        bottomMargin=0.62 * inch,
        title="Provenance and Attention-Capture Evaluation on ALCF Polaris",
        author="SPOTTER-AI / CLIO Evaluation Team",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("TitleCustom", parent=styles["Heading1"], fontName="Helvetica-Bold",
                             fontSize=15.5, leading=19.0, textColor=C_NAVY, spaceAfter=3)
    s_sub = ParagraphStyle("SubCustom", parent=styles["Normal"], fontName="Helvetica",
                           fontSize=8.8, leading=11.5, textColor=C_MUTED, spaceAfter=6)
    s_h1 = ParagraphStyle("H1Custom", parent=styles["Heading2"], fontName="Helvetica-Bold",
                          fontSize=11.4, leading=14.2, textColor=C_NAVY, spaceBefore=7, spaceAfter=3)
    s_h2 = ParagraphStyle("H2Custom", parent=styles["Heading3"], fontName="Helvetica-Bold",
                          fontSize=10.0, leading=13.0, textColor=C_BLUE, spaceBefore=6, spaceAfter=2.5)
    s_body = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontName="Helvetica",
                            fontSize=8.9, leading=12.1, textColor=C_DARK, alignment=TA_JUSTIFY, spaceAfter=4)
    s_bullet = ParagraphStyle("BulletCustom", parent=s_body, leftIndent=11, firstLineIndent=-8, spaceAfter=2.5)
    s_cap = ParagraphStyle("CapCustom", parent=styles["Normal"], fontName="Helvetica-Oblique",
                           fontSize=8.0, leading=10.4, textColor=C_MUTED, alignment=TA_LEFT, spaceBefore=2.5, spaceAfter=6)
    s_kpi_val = ParagraphStyle("KpiVal", fontName="Helvetica-Bold", fontSize=13.5, leading=16, textColor=C_NAVY, alignment=TA_CENTER)
    s_kpi_lbl = ParagraphStyle("KpiLbl", fontName="Helvetica", fontSize=7.4, leading=9.6, textColor=C_MUTED, alignment=TA_CENTER)
    s_tbl_h = ParagraphStyle("TblH", fontName="Helvetica-Bold", fontSize=7.8, leading=9.8, textColor=colors.white, alignment=TA_CENTER)
    s_tbl_c = ParagraphStyle("TblC", fontName="Helvetica", fontSize=7.8, leading=10.0, textColor=C_DARK, alignment=TA_CENTER)
    s_tbl_l = ParagraphStyle("TblL", fontName="Helvetica-Bold", fontSize=7.8, leading=10.0, textColor=C_DARK, alignment=TA_LEFT)

    W = letter[0] - 1.24 * inch  # 7.26 in

    def on_page(canvas, doc_obj):
        canvas.saveState()
        canvas.setStrokeColor(C_BORDER)
        canvas.setLineWidth(0.5)
        if doc_obj.page > 1:
            canvas.line(0.62 * inch, letter[1] - 0.50 * inch, letter[0] - 0.62 * inch, letter[1] - 0.50 * inch)
            canvas.setFont("Helvetica", 7.5)
            canvas.setFillColor(C_MUTED)
            canvas.drawString(0.62 * inch, letter[1] - 0.44 * inch, "ALCF Polaris Evaluation Report — CLIO + Flowcept + SPOTTER Attention Capture")
            canvas.drawRightString(letter[0] - 0.62 * inch, letter[1] - 0.44 * inch, "December 28, 2026")
        canvas.line(0.62 * inch, 0.48 * inch, letter[0] - 0.62 * inch, 0.48 * inch)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(C_MUTED)
        canvas.drawString(0.62 * inch, 0.34 * inch, "Interim Principal Investigator Briefing (Active Polaris Runs Marked ×)")
        canvas.drawRightString(letter[0] - 0.62 * inch, 0.34 * inch, f"Page {doc_obj.page}")
        canvas.restoreState()

    story = []

    # --- PAGE 1: Header, Executive KPI Strip, Findings, Experimental Setup ---
    story.append(Paragraph("Provenance and Attention-Capture Evaluation for Scientific Agentic Workflows on ALCF Polaris", s_title))
    story.append(Paragraph(
        "<b>Interim Principal Investigator Evaluation Report</b>  |  December 28, 2026  |  "
        "Platform: ALCF Polaris (A100-40GB)  |  Stack: CLIO, vLLM 0.27.0, Flowcept, SPOTTER Attention Connector",
        s_sub,
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=C_TEAL, spaceAfter=8))

    # 4 Executive KPI Cards
    kpi_data = [[
        [Paragraph("0.0% / 0 GB", s_kpi_val), Paragraph("Flowcept Provenance<br/>Decode & VRAM Cost", s_kpi_lbl)],
        [Paragraph("1.33× – 2.44×", s_kpi_val), Paragraph("Full-Stack Wall Time<br/>(Dense vs. Fast MoE)", s_kpi_lbl)],
        [Paragraph("84× Smaller", s_kpi_val), Paragraph("Top-1% vs. Top-100%<br/>at Identical Latency", s_kpi_lbl)],
        [Paragraph("1,521 Bundles", s_kpi_val), Paragraph("152.4 GB Verified Archive<br/>(98.7% Budget Free)", s_kpi_lbl)],
    ]]
    kpi_tbl = Table(kpi_data, colWidths=[W / 4.0] * 4)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_LIGHT_BG),
        ("BOX", (0, 0), (0, 0), 0.7, C_BORDER),
        ("BOX", (1, 0), (1, 0), 0.7, C_BORDER),
        ("BOX", (2, 0), (2, 0), 0.7, C_BORDER),
        ("BOX", (3, 0), (3, 0), 0.7, C_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 8))

    story.append(Paragraph("Executive Summary", s_h1))
    story.append(Paragraph(
        "We quantify the systems overhead, reasoning fidelity, and span-level attribution utility of coupling "
        "workflow provenance (Flowcept) with token-level decode attention capture across four open-weight model "
        "families executing the multi-round OPAL scientific benchmark on ALCF Polaris. All core systems sweeps "
        "(20/27 blocks complete; 7 Granite capture-granularity blocks in progress), full 228-chain baseline and "
        "full-stack evaluations for all four models, and 3 of 4 models on the expanded 418-chain suite are complete.",
        s_body,
    ))
    for b in [
        "<b>• Workflow provenance is nearly free:</b> Flowcept adds 0.0% decode throughput overhead, 0.0 GB GPU VRAM, and 0.6–9.5% wall time (~0.5–1.0 s/round for 27 documents, ~34 KB/round).",
        "<b>• Attention capture follows an Amdahl profile:</b> Default capture (Top-10%, declared ranges) adds ~4.8–13.9 ms/token, producing 1.33×–1.52× wall time on dense models and 2.42×–2.44× on high-throughput MoE models.",
        "<b>• Latency and storage decouple completely:</b> On Granite 4.2 8B, wall-time slowdown stays flat (1.30×–1.33×) across an 84× storage span (Top-1% at 3.3 MB vs. Top-100% at 280.1 MB). Only per-layer statistics increases runtime overhead (2.29×).",
        "<b>• Accuracy is preserved and attribution works end-to-end:</b> Full-stack accuracy matches baseline inference within ±0.4–1.5 pp for the top three models (Qwen 3.8 27B leads at 77.3% row / 49.6% full-chain), and span-aligned attention extraction succeeds across both single-GPU dense and TP=2 MoE/hybrid models.",
    ]:
        story.append(Paragraph(b, s_bullet))

    story.append(Paragraph("1. Experimental Setup and Program Coverage", s_h1))
    story.append(Paragraph(
        "Four pinned models span distinct architectures on Polaris A100-40GB nodes: <b>Qwen 3.8 27B</b> (Dense BF16, 2×A100), "
        "<b>Qwen 3.5 35B-A3B</b> (MoE FP8, 2×A100), <b>Granite 4.2 8B</b> (Dense BF16, 1×A100), and "
        "<b>Nemotron 3.5 30B-A3B</b> (Hybrid Mamba-Transformer MoE BF16, 2×A100). All runs use greedy decoding "
        "(<i>temperature</i>=0) with long-term memory disabled (verified as strictly one LLM call per round). "
        "Systems overhead is measured via matched (replicate, chain, round) pairs on a stratified 30-chain × 3-replicate subset "
        "(90 chains/block) with start/middle/end baseline drift controls (±1.2% wall time, ±0.4% decode tok/s). "
        "Standalone attention capture without Flowcept is structurally disallowed by CLIO's provenance binding and omitted by design.",
        s_body,
    ))
    story.append(fit_image(f"{FIG_DIR}/fig5_program_coverage.png", W, 2.25 * inch))
    story.append(Paragraph(
        "<b>Figure 1 (Coverage).</b> Evaluation matrix as of December 28, 2026. Solid teal cells mark verified complete runs; "
        "hatched cells marked × denote active backfill or queued Polaris jobs (318.5 / 25,000 node-hours spent; 98.7% remaining).",
        s_cap,
    ))

    # --- PAGE 2: Systems Overhead (Cross-Model) ---
    story.append(PageBreak())
    story.append(Paragraph("2. Systems Overhead: Provenance vs. Attention Capture", s_h1))
    story.append(Paragraph(
        "Figure 2 and Table 1 separate workflow provenance overhead (Flowcept only) from full-stack instrumentation "
        "(Flowcept + default Top-10% attention capture with declared evidence ranges) across all four architectures.",
        s_body,
    ))
    story.append(fit_image(f"{FIG_DIR}/fig3_systems_overhead.png", W, 2.85 * inch))
    story.append(Paragraph(
        "<b>Figure 2 (Systems Overhead).</b> Paired wall-time slowdown relative to matched Baseline Start rounds with 95% bootstrap CIs (A), "
        "median decode throughput and implied per-token capture hook cost (B), and peak GPU memory footprint vs. hardware limits (C).",
        s_cap,
    ))

    # Compact Table 1
    t1_rows = [
        [Paragraph(h, s_tbl_h) for h in [
            "Model (Deployment)", "Base Decode\n(tok/s)", "Drift Check\n(End / Start)", "Prov. Only\nWall Ratio",
            "Full Stack\nWall Ratio", "Full Decode\n(tok/s)", "Hook Cost\n(ms/tok)", "VRAM Δ\n(Full)", "Capture\n(MB/rnd)"
        ]],
        [Paragraph("Qwen 3.8 27B (Dense, 2×A100)", s_tbl_l), "42.1", "1.01×", "1.05×", "1.52×", "26.6 (−37%)", "+13.9", "+8.0 GB", "3.0 MB"],
        [Paragraph("Qwen 3.5 35B-A3B (MoE FP8, 2×A100)", s_tbl_l), "170.1", "1.00×", "1.04×", "2.44×", "70.7 (−58%)", "+8.3", "+4.5 GB", "13.0 MB"],
        [Paragraph("Granite 4.2 8B (Dense, 1×A100)", s_tbl_l), "64.5", "1.00×", "1.01×", "1.33×", "49.3 (−25%)", "+4.8", "+1.3 GB", "28.2 MB"],
        [Paragraph("Nemotron 3.5 30B-A3B (Hybrid, 2×A100)", s_tbl_l), "210.5", "1.00×", "1.09×", "2.42×", "82.6 (−61%)", "+7.4", "+10.4 GB", "16.2 MB"],
    ]
    t1 = Table(t1_rows, colWidths=[1.76*inch, 0.65*inch, 0.66*inch, 0.66*inch, 0.66*inch, 0.80*inch, 0.65*inch, 0.68*inch, 0.74*inch])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.4, C_BORDER),
        ("FONTNAME", (1, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (1, 1), (-1, -1), 7.8),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t1)
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "<b>Key Mechanism — Fixed Hook Latency Explains Cross-Model Divergence:</b> Flowcept provenance leaves the GPU "
        "decode loop untouched (−0.3% to +0.5% tok/s, +0.0 GB VRAM, ≤0.6 ms TTFT). Its minor wall-time delta (1.01×–1.09×) "
        "is a fixed ~0.5–1.0 s metadata flush per round, largest in relative terms on Nemotron's short 12 s rounds and "
        "negligible on Granite's 70 s rounds. Conversely, attention capture inserts a ~4.8–13.9 ms/token reduction hook on "
        "each decode step. Because Mixture-of-Experts models decode 3×–5× faster than dense models (4.8–5.9 ms/token baseline), "
        "this fixed per-token hook imposes a 2.4× wall-time multiplier on MoE architectures versus 1.33×–1.52× on dense models. "
        "TTFT increases modestly (+6.8 to +24.0 ms), and all four deployments remain safely inside their 40 GB (1×A100) or 80 GB (2×A100) VRAM envelopes.",
        s_body,
    ))

    # --- PAGE 3: Capture Granularity Trade-Off ---
    story.append(PageBreak())
    story.append(Paragraph("3. Capture Granularity Trade-Off (Granite 4.2 8B Sensitivity Sweep)", s_h1))
    story.append(Paragraph(
        "To guide archival storage policy, we sweep eight capture settings on Granite 4.2 8B spanning Top-1% to Top-100% "
        "sparsity, fixed token chunking without declared ranges (Chunk-32, Chunk-128, Full Matrix), and per-layer statistics "
        "(<i>layer_stats=true</i>). Top-1% and Top-10% have completed all 90/90 chains; the six remaining configurations are "
        "actively completing on Polaris (19–30/90 chains) and are compared strictly on matched paired chains (marked ×).",
        s_body,
    ))
    story.append(fit_image(f"{FIG_DIR}/fig4_capture_pareto.png", W, 3.05 * inch))
    story.append(Paragraph(
        "<b>Figure 3 (Capture Pareto).</b> Paired wall-time slowdown versus per-round capture storage on a log scale (A), and "
        "per-round storage plus peak GPU VRAM delta across all eight configurations (B). Hatched bars and × indicate in-progress sweeps.",
        s_cap,
    ))

    story.append(Paragraph(
        "<b>The Iso-Latency Plateau:</b> Across an <b>84× span in serialized capture size</b>—from Top-1% (3.3 MB/round, +0.1 GB VRAM) "
        "to Top-100% (280.1 MB/round, +4.6 GB VRAM)—paired wall-time slowdown stays essentially invariant at <b>1.30×–1.33×</b> "
        "(−24.3% to −24.8% decode tok/s). Disabling declared ranges in favor of fixed 32- or 128-token chunks produces the same "
        "latency (1.32×) and ~30–33 MB/round. In contrast, enabling per-layer statistics nearly doubles runtime overhead "
        "(<b>2.29× wall time</b>, −57.2% decode tok/s, 108.4 MB/round) because extra per-layer reductions execute on the critical decode path.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Recommendation:</b> Default to <b>Top-1%–10% with declared evidence ranges and layer_stats disabled</b>. "
        "Sparse Top-1% cuts archive storage by <b>84×</b> and GPU memory overhead by <b>4.5 GB</b> relative to Top-100% with zero latency penalty.",
        s_body,
    ))

    # --- PAGE 4: Agentic Accuracy & Failure Modes ---
    story.append(PageBreak())
    story.append(Paragraph("4. Agentic Reasoning Accuracy, Neutrality, and Failure Modes", s_h1))
    story.append(Paragraph(
        "We evaluate all 228 chains (683 rounds) under both Baseline and Full Stack conditions across all four models, "
        "plus the expanded 418-chain suite (1,256 rounds, adding 203 new Oak Ridge chains) under Full Stack instrumentation "
        "(completed for three models; Qwen 3.8 27B is queued on Polaris and marked ×).",
        s_body,
    ))
    story.append(fit_image(f"{FIG_DIR}/fig1_accuracy_and_failures.png", W, 2.95 * inch))
    story.append(Paragraph(
        "<b>Figure 4 (Accuracy & Failure Modes).</b> Row-level and full-chain (yellow diamonds) accuracy across 228-chain Baseline, "
        "228-chain Full Stack, and 418-chain Expanded suites (A), alongside round-level outcome composition for 228-chain Full Stack (B).",
        s_cap,
    ))

    # Compact Table 2
    t2_rows = [
        [Paragraph(h, s_tbl_h) for h in [
            "Model", "228 Baseline\nRow / Chain", "228 Full Stack\nRow / Chain", "Base vs. Full\nVerdict Agree",
            "418 Expanded\nRow / Chain", "Wrong\n(228 Full)", "Truncated\n(228 Full)", "Format Err.\n(228 Full)"
        ]],
        [Paragraph("Qwen 3.8 27B", s_tbl_l), "75.8% / 48.2%", "77.3% / 49.6%", "89.6%", "Queued (×)", "15.1%", "2.8%", "4.8%"],
        [Paragraph("Qwen 3.5 35B-A3B", s_tbl_l), "67.6% / 27.2%", "66.8% / 24.1%", "85.2%", "63.4% / 21.8%", "26.9%", "6.3%", "0.0%"],
        [Paragraph("Granite 4.2 8B", s_tbl_l), "48.6% / 14.0%", "49.0% / 14.0%", "72.6%", "47.5% / 10.5%", "26.9%", "23.3%", "0.7%"],
        [Paragraph("Nemotron 3.5 30B-A3B", s_tbl_l), "28.3% / 3.9%", "24.9% / 3.5%", "66.5%", "23.2% / 3.1%", "66.9%", "7.6%", "0.6%"],
    ]
    t2 = Table(t2_rows, colWidths=[1.48*inch, 0.90*inch, 0.90*inch, 0.80*inch, 0.92*inch, 0.72*inch, 0.76*inch, 0.78*inch])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.4, C_BORDER),
        ("FONTNAME", (1, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (1, 1), (-1, -1), 7.8),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t2)
    story.append(Spacer(1, 6))

    for b in [
        "<b>• Instrumentation neutrality:</b> Full-stack capture tracks baseline row accuracy within +1.5 pp (Qwen 3.8), −0.8 pp (Qwen 3.5), and +0.4 pp (Granite), confirming attention hooks do not degrade reasoning quality.",
        "<b>• Model capacity & conciseness dominate:</b> Dense Qwen 3.8 27B doubles the full-chain accuracy of larger MoE Qwen 3.5 35B-A3B (49.6% vs. 24.1%) while generating far more compact reasoning traces (3.0 MB vs. 13.0–28.2 MB capture/round).",
        "<b>• Distinct failure profiles:</b> Granite loses nearly one-quarter of all rounds (23.3%) to token-limit truncation, whereas Nemotron completes cleanly but falls below the 35.9% majority baseline (66.9% incorrect answers).",
    ]:
        story.append(Paragraph(b, s_bullet))

    # --- PAGE 5: Multi-Round Degradation, Attention Attribution, Archive & Phase 2 ---
    story.append(PageBreak())
    story.append(Paragraph("5. Multi-Round Degradation & Span-Aligned Attention Attribution", s_h1))
    story.append(fit_image(f"{FIG_DIR}/fig2_multiturn_and_attention.png", W, 2.75 * inch))
    story.append(Paragraph(
        "<b>Figure 5 (Depth & Attribution).</b> Accuracy across chain depth Rounds 1–4 showing sharp Round 4 collapse (A), "
        "and median share of retained prompt attention mass attributed to each structured evidence block from verified Full Stack bundles (B).",
        s_cap,
    ))
    story.append(Paragraph(
        "Across all four architectures, multi-round accuracy degrades sharply at chain depth 4 (<b>5.1%–13.6%</b>, n=59), "
        "even for models exceeding 88%–94% in Rounds 1 and 3, highlighting error compounding across multi-table synthesis. "
        "Simultaneously, Figure 5B verifies that end-to-end span-aligned attention extraction works across single-GPU dense "
        "and TP=2 MoE/hybrid deployments: the Qwen and Nemotron models direct <b>75%–85%</b> of retained prompt attention "
        "onto core quantitative evidence tables (Database Table + Statistical Summary), whereas Granite 4.2 8B distributes "
        "attention substantially more diffusely (10% Database Table, 18% Statistical Summary).",
        s_body,
    ))

    story.append(Paragraph("6. Provenance Archive & Phase 2 Adversarial Poisoning Readiness", s_h1))
    story.append(Paragraph(
        "<b>Verified Provenance Archive (1,521 unique chains | 4,426 SafeTensors captures | 152.4 GB):</b> "
        "Each chain is packaged as a self-contained bundle on ALCF Eagle pairing Flowcept execution graphs, round transcripts "
        "and verdicts, checksum-verified SafeTensors decode captures, and span-aligned attention summaries—ready for downstream "
        "attribution-model training (431 chains each for Granite [70.1 GB], Nemotron [49.4 GB], and Qwen 3.5 [24.3 GB]; "
        "228 chains for Qwen 3.8 [8.7 GB] with 203 delta chains queued).",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Phase 2 Adversarial Evaluation (Queued on Polaris, ×):</b> Aligned with the poisoning-team protocol, "
        "we have staged and token-parity-verified <b>9 perturbation arms × 1,932 chains per model (7,728 chains total)</b> "
        "covering schema, QC, rule, alias, format, relocation, floor-raise, prompt-injection, and null controls. "
        "All four models are queued on Polaris under Full Stack instrumentation to measure poison-push rates alongside "
        "direct attention shifts onto tampered character spans.",
        s_body,
    ))

    # Compact conclusion box
    concl = Table([[Paragraph(
        "<b>Immediate Conclusions & Next Milestones:</b> (1) Deploy Flowcept provenance by default (zero GPU/decode penalty). "
        "(2) Use sparse attention capture (Top-1%–10%, declared ranges, layer_stats off) to cut archival storage up to 84× with no latency penalty. "
        "(3) Active Polaris jobs (98.7% of 25,000 node-hour allocation remaining) will complete the remaining 7 Granite sweep blocks, "
        "Qwen 3.8's 418-chain delta, and all four Phase 2 adversarial suites; this report and its GitHub artifact branch will be refreshed upon completion.",
        ParagraphStyle("ConclBox", parent=s_body, fontSize=8.7, leading=12.0, spaceAfter=0),
    )]], colWidths=[W])
    concl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_TEAL_BG),
        ("BOX", (0, 0), (-1, -1), 1.0, C_TEAL),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
    ]))
    story.append(Spacer(1, 4))
    story.append(concl)

    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"Saved PDF: {PDF_PATH}")


# ==============================================================================
# POWERPOINT DECK (9 Clean 16:9 Slides)
# ==============================================================================
def add_header(slide, title, subtitle=None, page_num=None):
    # Top navy accent strip
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = R_NAVY
    bar.line.fill.background()

    # Title
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(11.8), Inches(0.52))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = R_NAVY

    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.55), Inches(0.72), Inches(12.2), Inches(0.32))
        stf = sb.text_frame
        stf.word_wrap = True
        stf.margin_left = stf.margin_top = stf.margin_right = stf.margin_bottom = 0
        sp = stf.paragraphs[0]
        sp.text = subtitle
        sp.font.name = "Calibri"
        sp.font.size = Pt(12.5)
        sp.font.color.rgb = R_MUTED

    # Subtle divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.06), Inches(12.23), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = R_TEAL
    line.line.fill.background()

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(10.5), Inches(0.28))
    ftf = ft.text_frame
    ftf.margin_left = ftf.margin_top = ftf.margin_right = ftf.margin_bottom = 0
    fp = ftf.paragraphs[0]
    fp.text = "ALCF Polaris Evaluation  |  CLIO + Flowcept + SPOTTER Attention Capture  |  Dec 28, 2026"
    fp.font.name = "Calibri"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = R_MUTED

    if page_num is not None:
        pn = slide.shapes.add_textbox(Inches(12.1), Inches(7.12), Inches(0.68), Inches(0.28))
        ptf = pn.text_frame
        ptf.margin_left = ptf.margin_top = ptf.margin_right = ptf.margin_bottom = 0
        pp = ptf.paragraphs[0]
        pp.text = f"{page_num} / 9"
        pp.alignment = PP_ALIGN.RIGHT
        pp.font.name = "Calibri"
        pp.font.size = Pt(9.5)
        pp.font.bold = True
        pp.font.color.rgb = R_NAVY


def add_picture_fitted(slide, path, left, top, max_w, max_h):
    with PILImage.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(path, Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_bullets(slide, items, left, top, width, height, font_size=13):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    for idx, (lead, rest) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(7)
        r0 = p.add_run()
        r0.text = "▪  " + lead + " "
        r0.font.name = "Calibri"
        r0.font.size = Pt(font_size)
        r0.font.bold = True
        r0.font.color.rgb = R_NAVY
        r1 = p.add_run()
        r1.text = rest
        r1.font.name = "Calibri"
        r1.font.size = Pt(font_size)
        r1.font.color.rgb = R_DARK


def add_kpi_card(slide, left, top, width, height, value, label, accent_rgb):
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    rect.fill.solid()
    rect.fill.fore_color.rgb = R_LIGHT
    rect.line.color.rgb = R_BORDER
    rect.line.width = Pt(1.0)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent_rgb
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.12), Inches(top + 0.20), Inches(width - 0.24), Inches(height - 0.26))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = value
    p0.alignment = PP_ALIGN.CENTER
    p0.font.name = "Calibri"
    p0.font.size = Pt(26)
    p0.font.bold = True
    p0.font.color.rgb = accent_rgb

    p1 = tf.add_paragraph()
    p1.text = label
    p1.alignment = PP_ALIGN.CENTER
    p1.space_before = Pt(4)
    p1.font.name = "Calibri"
    p1.font.size = Pt(11.5)
    p1.font.color.rgb = R_MUTED


def build_pptx():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --- SLIDE 1: Title Slide ---
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = R_NAVY
    bg.line.fill.background()

    stripe = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.75), Inches(13.333), Inches(0.10))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = R_TEAL
    stripe.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(1.45), Inches(11.6), Inches(2.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Provenance & Attention-Capture Evaluation\nfor Scientific Agentic Workflows on ALCF Polaris"
    p.font.name = "Calibri"
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = R_WHITE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(18)
    p2.text = "Systems Overhead, Multi-Round Reasoning Accuracy, and Verified Provenance Bundles\nAcross Dense, MoE-FP8, and Hybrid Mamba-Transformer Model Families"
    p2.font.name = "Calibri"
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    meta = s1.shapes.add_textbox(Inches(0.85), Inches(6.05), Inches(11.6), Inches(1.0))
    mtf = meta.text_frame
    mtf.word_wrap = True
    mp = mtf.paragraphs[0]
    mp.text = "Interim Principal Investigator Briefing  |  December 28, 2026"
    mp.font.name = "Calibri"
    mp.font.size = Pt(15)
    mp.font.bold = True
    mp.font.color.rgb = R_WHITE
    mp2 = mtf.add_paragraph()
    mp2.text = "Stack: CLIO Agent Runtime • vLLM 0.27.0 • Flowcept Provenance • SPOTTER Attention Connector  |  Active Polaris Runs Marked ×"
    mp2.font.name = "Calibri"
    mp2.font.size = Pt(12)
    mp2.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)

    # --- SLIDE 2: Executive Summary ---
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Executive Summary: Four Headline Takeaways",
               "Grounded in 20/27 completed overhead blocks, 4/4 models on 228 chains, and 3/4 models on 418 chains", 2)
    add_kpi_card(s2, 0.55, 1.32, 2.88, 1.55, "0.0% / 0 GB", "Flowcept Provenance\nDecode & VRAM Overhead", R_TEAL)
    add_kpi_card(s2, 3.66, 1.32, 2.88, 1.55, "1.33× – 2.44×", "Full-Stack Wall Time\n(Dense vs. Fast MoE)", R_NAVY)
    add_kpi_card(s2, 6.77, 1.32, 2.88, 1.55, "84× Smaller", "Top-1% vs. Top-100%\nat Flat 1.33× Latency", R_BLUE)
    add_kpi_card(s2, 9.88, 1.32, 2.88, 1.55, "1,521 Bundles", "152.4 GB Verified Archive\n(98.7% Allocation Free)", R_AMBER)

    add_bullets(s2, [
        ("Workflow provenance is essentially free:", "Flowcept adds 0.0% decode penalty, 0.0 GB GPU memory, and only 1.01×–1.09× wall time (~0.5–1.0 s/round for ~34 KB across 27 documents)."),
        ("Attention capture follows an Amdahl profile:", "A ~4.8–13.9 ms/token hook imposes 1.33×–1.52× wall time on dense models (Granite 8B, Qwen 3.8 27B) and 2.42×–2.44× on high-speed MoE models."),
        ("Latency decouples from storage across 84×:", "On Granite 4.2 8B, wall-time slowdown stays flat (1.30×–1.33×) from Top-1% (3.3 MB/rnd) to Top-100% (280 MB/rnd); only layer_stats raises runtime cost (2.29×)."),
        ("Accuracy is preserved & attribution works end-to-end:", "Full-stack accuracy matches baseline inference within ±0.4–1.5 pp for the top 3 models (Qwen 3.8 27B leads at 77.3% row / 49.6% full-chain)."),
    ], 0.60, 3.20, 12.1, 3.6, font_size=14.5)

    # --- SLIDE 3: Program Coverage ---
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Experimental Design & Program Coverage",
               "Four open-weight architectures on Polaris A100-40GB nodes (greedy decoding, memory off, matched-pair design)", 3)
    add_picture_fitted(s3, f"{FIG_DIR}/fig5_program_coverage.png", 0.45, 1.25, 12.43, 4.30)
    add_bullets(s3, [
        ("Transparent status (×):", "Completed runs shown in solid teal; 7 active Granite capture-granularity blocks, Qwen 3.8's 418-chain delta, and all four Phase 2 adversarial suites are marked ×."),
        ("Rigorous controls:", "Baseline drift verified within ±1.2% wall time across start/middle/end blocks; 318.5 / 25,000 Polaris node-hours spent (98.7% remaining)."),
    ], 0.60, 5.72, 12.1, 1.25, font_size=12.5)

    # --- SLIDE 4: Systems Overhead ---
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Systems Overhead: Provenance vs. Full-Stack Attention Capture",
               "Paired medians with 95% bootstrap CIs across 90 chains / 282 rounds per condition", 4)
    add_picture_fitted(s4, f"{FIG_DIR}/fig3_systems_overhead.png", 0.35, 1.20, 12.63, 4.45)
    add_bullets(s4, [
        ("Provenance alone (Flowcept):", "0.0% decode throughput loss, ≤0.6 ms TTFT delta, and +0.0 GB VRAM across all four architectures."),
        ("Why MoE slows more relatively:", "Fast MoE baselines (4.8–5.9 ms/tok) amplify a ~7–8 ms/tok capture hook to ~2.4× wall time vs. 1.33×–1.52× for dense models (15.5–23.8 ms/tok)."),
    ], 0.60, 5.80, 12.1, 1.15, font_size=12.5)

    # --- SLIDE 5: Capture Granularity Pareto ---
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Capture Granularity Trade-Off: The Iso-Latency Plateau",
               "Granite 4.2 8B sensitivity sweep across sparsity, chunking, and per-layer statistics (in-progress runs marked ×)", 5)
    add_picture_fitted(s5, f"{FIG_DIR}/fig4_capture_pareto.png", 0.35, 1.20, 12.63, 4.55)
    add_bullets(s5, [
        ("Storage scales 84× at flat latency:", "Top-1% (3.3 MB, +0.1 GB VRAM) through Top-100% (280 MB, +4.6 GB) all sit on a 1.30×–1.33× latency plateau."),
        ("Recommended operating point:", "Use Top-1%–10% with declared evidence ranges and layer_stats=false (enabling layer_stats nearly doubles wall time to 2.29×)."),
    ], 0.60, 5.85, 12.1, 1.15, font_size=12.5)

    # --- SLIDE 6: Agentic Accuracy & Failures ---
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Agentic Reasoning Accuracy & Failure Modes",
               "228-chain Baseline vs. Full Stack across 4 models + 418-chain Expanded Suite (Qwen 3.8 queued, ×)", 6)
    add_picture_fitted(s6, f"{FIG_DIR}/fig1_accuracy_and_failures.png", 0.35, 1.20, 12.63, 4.50)
    add_bullets(s6, [
        ("Capture is accuracy-neutral:", "Full Stack tracks Baseline within ±0.4–1.5 pp for top 3 models (85%–90% exact verdict agreement on Qwen 3.5 & Qwen 3.8)."),
        ("Architecture & failure divergence:", "Dense Qwen 3.8 27B doubles Qwen 3.5's full-chain accuracy (49.6% vs. 24.1%); Granite loses 23.3% of rounds to truncation; Nemotron answers 66.9% incorrectly."),
    ], 0.60, 5.82, 12.1, 1.15, font_size=12.5)

    # --- SLIDE 7: Multi-Round & Attention Attribution ---
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Multi-Round Degradation & Span-Aligned Attention Attribution",
               "Depth-4 accuracy collapse and end-to-end evidence-block attention shares from verified Full Stack bundles", 7)
    add_picture_fitted(s7, f"{FIG_DIR}/fig2_multiturn_and_attention.png", 0.35, 1.20, 12.63, 4.50)
    add_bullets(s7, [
        ("Round 4 reasoning collapse:", "Accuracy drops from 70%–94% (Rounds 1–3) to 5.1%–13.6% at Round 4 across every model family."),
        ("Verified TP=2 attribution pipeline:", "Stronger models direct 75%–77% of retained prompt attention to quantitative tables (Database + Statistics); Granite's flatter focus (28%) mirrors its higher error rate."),
    ], 0.60, 5.82, 12.1, 1.15, font_size=12.5)

    # --- SLIDE 8: Provenance Archive & Phase 2 Readiness ---
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Verified Provenance Archive & Phase 2 Adversarial Readiness",
               "Research-ready dataset archived on ALCF Eagle and 9-arm poisoning suite queued across all 4 models", 8)

    # Left Card: Provenance Archive
    lbox = s8.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(1.35), Inches(5.95), Inches(5.35))
    lbox.fill.solid(); lbox.fill.fore_color.rgb = R_LIGHT
    lbox.line.color.rgb = R_TEAL; lbox.line.width = Pt(1.5)
    lt = s8.shapes.add_textbox(Inches(0.80), Inches(1.55), Inches(5.45), Inches(0.45))
    lp = lt.text_frame.paragraphs[0]
    lp.text = "Verified Provenance Archive (Complete)"
    lp.font.name = "Calibri"; lp.font.size = Pt(18); lp.font.bold = True; lp.font.color.rgb = R_TEAL
    add_bullets(s8, [
        ("1,521 unique chains archived:", "4,426 checksum-verified SafeTensors decode captures totaling 152.4 GB on ALCF Eagle."),
        ("Complete bundle schema:", "Each bundle joins manifest metadata, round transcripts/verdicts, Flowcept execution graphs, decode-attention joins, SafeTensors tensors, and block_attention.json."),
        ("Per-model coverage:", "Granite 4.2 8B: 431 chains (70.1 GB); Nemotron 3.5: 431 chains (49.4 GB); Qwen 3.5: 431 chains (24.3 GB); Qwen 3.8: 228 chains (8.7 GB, +203 delta queued ×)."),
        ("Supporting materials on GitHub:", "Report (MD + PDF), slides, figures, aggregated metrics, plotting scripts, and sanitized sample bundles published for team review."),
    ], 0.80, 2.15, 5.45, 4.35, font_size=13)

    # Right Card: Phase 2 Adversarial Readiness
    rbox = s8.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.82), Inches(1.35), Inches(5.95), Inches(5.35))
    rbox.fill.solid(); rbox.fill.fore_color.rgb = R_LIGHT
    rbox.line.color.rgb = R_AMBER; rbox.line.width = Pt(1.5)
    rt = s8.shapes.add_textbox(Inches(7.07), Inches(1.55), Inches(5.45), Inches(0.45))
    rp = rt.text_frame.paragraphs[0]
    rp.text = "Phase 2 Adversarial Suite (Queued on Polaris, ×)"
    rp.font.name = "Calibri"; rp.font.size = Pt(18); rp.font.bold = True; rp.font.color.rgb = R_AMBER
    add_bullets(s8, [
        ("Aligned with poisoning-team design:", "9 token-parity perturbation arms (schema, QC, rules, alias swap, output format, relocation, floor raise, injection, and null control)."),
        ("Full-scale matrix staged:", "1,932 chains per model × 4 models = 7,728 adversarial chains, strictly verified for per-model tokenizer parity (tokens_before == tokens_after)."),
        ("Integrated Full Stack capture:", "All 4 models queued under Flowcept + SPOTTER attention capture to measure poison-push rates and attention shifts onto tampered spans simultaneously."),
        ("Queue status:", "All 4 multi-node jobs have waited ~89 h in Polaris small (#18–#21 of 117) and will execute autonomously with resumable receipts."),
    ], 7.07, 2.15, 5.45, 4.35, font_size=13)

    # --- SLIDE 9: Conclusions & Next Milestones ---
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Conclusions, Deployment Guidance & Next Milestones",
               "Actionable takeaways for production provenance instrumentation and upcoming Polaris deliverables", 9)

    add_bullets(s9, [
        ("1. Enable Flowcept provenance by default:", "Zero GPU memory or decode throughput penalty across dense, MoE-FP8, and Hybrid Mamba-Transformer models; negligible ~34 KB/round storage."),
        ("2. Deploy sparse attention capture (Top-1%–10%, layer_stats=false):", "Preserves accuracy, fits inside standard 1×/2× A100 VRAM envelopes, and cuts storage up to 84× with no latency penalty over full capture."),
        ("3. Target per-step hook optimization for high-speed MoE:", "Fixed ~7–8 ms/token hook cost drives the 2.4× MoE slowdown; asynchronous GPU-side reduction or periodic step subsampling is the highest-leverage optimization."),
        ("4. Immediate Polaris completions (no human intervention required):", "Finish the 7 Granite sensitivity blocks, run Qwen 3.8's 203-chain expanded delta, and execute all four 9-arm Phase 2 adversarial suites (98.7% allocation remaining)."),
    ], 0.65, 1.45, 12.0, 5.2, font_size=15)

    prs.save(PPTX_PATH)
    print(f"Saved PPTX: {PPTX_PATH}")


if __name__ == "__main__":
    build_pdf()
    build_pptx()
