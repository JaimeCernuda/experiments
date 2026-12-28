# ALCF Polaris OPAL Evaluation — Interim PI Report & Artifacts (Dec 28, 2026)

Systems overhead, multi-round reasoning accuracy, and span-aligned attention attribution for the **CLIO + vLLM (0.27.0) + Flowcept + SPOTTER Attention Connector** stack across four open-weight model families (`Qwen 3.8 27B`, `Qwen 3.5 35B-A3B FP8`, `Granite 4.2 8B`, and `Nemotron 3.5 Lightning 30B-A3B`) on ALCF Polaris.

## Deliverables

- **PDF Report (5 pages):** [`OPAL_Polaris_PI_Report.pdf`](OPAL_Polaris_PI_Report.pdf)
- **PowerPoint Presentation (9 slides, 16:9):** [`OPAL_Polaris_PI_Deck.pptx`](OPAL_Polaris_PI_Deck.pptx)
- **Markdown Report:** [`REPORT_PI.md`](REPORT_PI.md)
- **Publication Figures (300 DPI PNG + vector PDF):** [`figures/`](figures/)
  - `fig1_accuracy_and_failures` — Row & full-chain accuracy across 228-chain and 418-chain suites + failure-mode breakdown
  - `fig2_multiturn_and_attention` — Multi-round accuracy trajectory (Rounds 1–4) & span-aligned evidence-block attention mass
  - `fig3_systems_overhead` — Paired wall-time slowdown (95% bootstrap CIs), decode throughput, per-token hook cost, and peak GPU memory
  - `fig4_capture_pareto` — Granite 4.2 8B capture-granularity Pareto trade-off (latency vs. storage & VRAM)
  - `fig5_program_coverage` — Program coverage matrix with active/queued Polaris evaluations explicitly marked `×`
- **Aggregated Data & Reproducible Scripts:** [`data/`](data/) (`metrics_summary.json`, `overhead_summary.csv`, `accuracy_summary.csv`) and [`scripts/`](scripts/)
- **Sanitized Provenance & Attention Trace Samples:** [`traces/`](traces/) (one representative sanitized bundle per model + `ARCHIVE_MANIFEST.json` indexing the full **1,521-chain / 152.4 GB** archive on ALCF Eagle)

> **Data & Privacy Note:** Raw benchmark answer keys and the 152.4 GB binary SafeTensors archive remain on ALCF Eagle (`/eagle/SPOTTER-AI/jcernuda/clio-opal-2026-12/bundles`) and are not included in this public repository.
