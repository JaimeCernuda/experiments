# ALCF Polaris OPAL Evaluation (December 2026)

Academic evaluation paper, presentation deck, figures, aggregated metrics, and sanitized trace samples for CLIO + Flowcept + `vllm-attn-connector` on ALCF Polaris (NVIDIA A100-40GB).

## Contents
- `OPAL_Polaris_PI_Report.pdf` — 5-page academic evaluation paper (LaTeX/booktabs style), including code-level root-cause diagnosis of current `vllm-attn-connector` decode overhead and the asynchronous refactoring path.
- `OPAL_Polaris_PI_Deck.pptx` — 7-slide 16:9 presentation matching the paper.
- `REPORT_PI.md` — Markdown source of the paper.
- `figures/` — Four 300-DPI PNG and vector PDF figures (`fig1_systems_overhead`, `fig2_retention_tradeoff`, `fig3_accuracy_and_decay`, `fig4_evidence_attention`).
- `data/` — Aggregated paired overhead metrics (`metrics_summary.json`, `overhead_summary.csv`, `accuracy_summary.csv`).
- `scripts/` — Reproducible figure, PDF, and PPTX build scripts.
- `traces/` — Sanitized representative provenance and attention samples for all four models plus `ARCHIVE_MANIFEST.json` indexing the full 152.4 GB archive on ALCF Eagle.

Raw benchmark answer keys and binary SafeTensors captures remain on ALCF Eagle and are excluded from this public repository.
