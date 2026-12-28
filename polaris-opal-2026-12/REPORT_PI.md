# Provenance and Attention-Capture Evaluation for Scientific Agentic Workflows on ALCF Polaris

**Interim Principal Investigator Evaluation Report — December 28, 2026**
**Platform:** ALCF Polaris (NVIDIA A100-40GB GPUs) | **Stack:** CLIO Agent Runtime, vLLM (`0.27.0`), SPOTTER Attention Connector, Flowcept Provenance

---

## Executive Summary

We evaluate the systems overhead, reasoning fidelity, and attribution utility of end-to-end workflow provenance (Flowcept) and token-level decode attention capture (`vllm-attn-connector`) across four open-weight language model families executing the multi-round OPAL scientific reasoning benchmark on ALCF Polaris. All core systems sweeps (20 of 27 blocks complete; 7 Granite capture-granularity sweeps in progress), full 228-chain baseline and full-stack evaluations across all four models, and 3 of 4 models on the expanded 418-chain suite are complete, yielding **1,521 verified provenance-and-attention bundles (152.4 GB)**.

**Key Findings:**

1. **Workflow provenance is nearly free.** Enabling Flowcept adds **0.0% decode throughput penalty**, **0.0 GB GPU memory**, and **0.6–9.5% wall-time overhead** (a fixed ~0.5–1.0 s per-round write of ~34 KB across 27 documents) across all four architectures.
2. **Attention capture overhead is governed by a fixed per-token hook cost.** Default capture (`top_pct=10%`, declared evidence ranges) adds ~4.8–13.9 ms/token, translating to **1.33×–1.52×** wall time on dense models (`Granite 4.2 8B`, `Qwen 3.8 27B`) and **2.42×–2.44×** on faster Mixture-of-Experts models (`Qwen 3.5 35B-A3B`, `Nemotron 3.5 30B-A3B`).
3. **Latency and storage decouple across capture sparsities.** On `Granite 4.2 8B`, wall-time slowdown remains flat (**1.30×–1.33×**) across an **84× storage range** (`top_pct=1%` at 3.3 MB/round through `top_pct=100%` at 280.1 MB/round). Only per-layer statistics (`layer_stats=true`, preliminary 19/90) increases runtime overhead further (**2.29×**). Sparse capture (`top_pct=1–10%`, `layer_stats=false`) is Pareto-optimal.
4. **Full-stack instrumentation preserves task accuracy and yields span-aligned attribution.** Across 228 chains (683 rounds), full-stack row accuracy tracks baseline inference within ±1.5–3.4 percentage points (`Qwen 3.8 27B`: 77.3% row / 49.6% full-chain; `Qwen 3.5 35B-A3B`: 66.8% / 24.1%; `Granite 4.2 8B`: 49.0% / 14.0%; `Nemotron 3.5 30B-A3B`: 24.9% / 3.5%). Span-aligned attention extraction succeeds across single-GPU dense and multi-GPU TP=2 MoE/hybrid architectures.

---

## 1. Experimental Setup and Scope

We evaluate four models spanning distinct architectures and tensor-parallel (TP) deployments on Polaris nodes (4× A100-40GB): **Qwen 3.8 27B** (Dense BF16, TP=2), **Qwen 3.5 35B-A3B** (MoE FP8, TP=2), **Granite 4.2 8B** (Dense BF16, TP=1), and **Nemotron 3.5 Lightning 30B-A3B** (Hybrid Mamba-Transformer MoE BF16, TP=2). Every model runs with greedy decoding (`temperature=0`), long-term memory disabled (verified as strictly one `lm.call` per round in Flowcept), and pinned Hugging Face revisions.

The workload is the **OPAL Extended Benchmark** (228 multi-round chains, 683 rounds across 7 scientific reasoning templates; 2–4 rounds per chain), plus the **Expanded 418-Chain Suite** (1,256 rounds, incorporating 203 new Oak Ridge chains). Each prompt embeds tabular evidence blocks (`db_lookup`, `stats_lookup`, `qc_lookup`, `design_lookup`, `schema_lookup`) with character offsets enabling automated span-level attention attribution.

Three instrumentation regimes are compared on a stratified 30-chain × 3-replicate subset (90 chains / 282 rounds per condition) using matched `(replicate, chain, round)` pairs and 1,000-resample bootstrap 95% confidence intervals:

- **Baseline Inference:** vLLM without Flowcept or attention capture, repeated at the start, middle, and end of each schedule to bound hardware and thermal drift (**±1.2% wall time**, **±0.4% decode throughput**).
- **Provenance Only:** Flowcept workflow and LLM-call provenance active without attention capture.
- **Full Stack:** Flowcept plus `vllm-attn-connector` (default `top_pct=10%` with declared evidence ranges), plus seven additional capture-granularity configurations on `Granite 4.2 8B`.

*Note on capture coupling:* In CLIO's architecture, attention capture requires Flowcept to bind request identifiers to provenance sessions; standalone capture without provenance is structurally unsupported and excluded by design.

![Program Coverage Matrix](figures/fig5_program_coverage.png)
*Figure 5. Evaluation coverage as of December 28, 2026. Solid cells denote completed runs; hatched cells with `×` denote active or queued Polaris jobs.*

---

## 2. Systems Overhead Analysis

### 2.1 Cross-Model Cost of Provenance and Attention Capture

| Model (Deployment) | Baseline Decode (tok/s) | Prov. Only Wall Ratio | Full Stack Wall Ratio | Full Stack Decode (tok/s) | Per-Token Hook Cost | Peak VRAM Delta (Full) | Capture Size / Round |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen 3.8 27B** (Dense, 2×A100) | 42.1 | 1.05× | 1.52× | 26.6 (−36.9%) | +13.9 ms | +8.0 GB | 3.0 MB |
| **Qwen 3.5 35B-A3B** (MoE FP8, 2×A100) | 170.1 | 1.04× | 2.44× | 70.7 (−58.3%) | +8.3 ms | +4.5 GB | 13.0 MB |
| **Granite 4.2 8B** (Dense, 1×A100) | 64.5 | 1.01× | 1.33× | 49.3 (−24.8%) | +4.8 ms | +1.3 GB | 28.2 MB |
| **Nemotron 3.5 30B-A3B** (Hybrid, 2×A100) | 210.5 | 1.09× | 2.42× | 82.6 (−60.7%) | +7.4 ms | +10.4 GB | 16.2 MB |

*All ratios are paired medians against matched Baseline Start rounds (90 chains / block). Baseline End drift checks fall between 0.998× and 1.012× across all four models.*

![Systems Overhead Across Models](figures/fig3_systems_overhead.png)
*Figure 3. Paired wall-time slowdown with 95% bootstrap CIs (A), decode throughput and implied per-token hook latency (B), and peak GPU memory footprint against hardware limits (C).*

Two distinct scaling regimes emerge:

- **Flowcept provenance incurs zero decode-loop cost.** Median decode throughput shifts by −0.3% to +0.5% (within measurement noise), time-to-first-token (TTFT) shifts by ≤0.6 ms, and peak GPU memory increases by **0.0 GB**. End-to-end wall-time increases (1.01×–1.09×) reflect a fixed ~0.5–1.0 s asynchronous metadata flush per round, which amortizes to <1% on longer responses (`Granite 4.2 8B`).
- **Attention capture follows an Amdahl profile.** Capturing and reducing per-step attention weights adds a model-dependent ~4.8–13.9 ms/token. For fast MoE decoders with ~4.8–5.9 ms/token baseline inter-token latency (`Nemotron 3.5`, `Qwen 3.5`), this hook more than doubles decode time (2.42×–2.44×). For slower dense decoders (`Granite 4.2 8B`, `Qwen 3.8 27B`), the same mechanism imposes a modest 1.33×–1.52× slowdown. Time-to-first-token increases by only +6.8 to +24.0 ms across all models.

### 2.2 Capture Granularity Trade-Off (Granite 4.2 8B)

To isolate storage and memory drivers from compute overhead, we sweep capture sparsity (`top_pct` ∈ {1%, 10%, 25%, 100%}), fixed token chunking (`chunk_size` ∈ {32, 128, 1} without range declarations), and per-layer statistics (`layer_stats=true`) on `Granite 4.2 8B`. Two settings (`Top-1%`, `Top-10%`) have completed all 90/90 chains; the remaining six are actively executing on Polaris (19–30/90 chains) and are evaluated strictly on matched paired chains.

![Capture Granularity Pareto Trade-Off](figures/fig4_capture_pareto.png)
*Figure 4. Latency versus per-round capture storage (A) and storage/VRAM cost by setting (B) for Granite 4.2 8B. Hatched bars and `×` markers denote in-progress sweeps with matched-chain counts (`n/90`).*

Across an **84× range in capture size**—from `Top-1%` (**3.3 MB/round, +0.1 GB VRAM**) through `Top-10%` (**28.2 MB/round, +1.3 GB**) to `Top-100%` (**280.1 MB/round, +4.6 GB**)—paired wall-time slowdown sits on a flat **iso-latency plateau of 1.30×–1.33×** (−24.3% to −24.8% decode throughput). Disabling declared ranges in favor of fixed 32- or 128-token chunks yields identical latency and similar storage (~30–33 MB/round). In contrast, enabling `layer_stats=true` sharply elevates compute cost to **2.29× wall time** (−57.2% throughput, 108.4 MB/round).

**Operational Recommendation:** Deploy `top_pct=1%–10%` with declared evidence ranges and `layer_stats=false`. Moving from `Top-100%` to `Top-1%` reduces archival storage by **84×** and VRAM overhead by **4.5 GB** with no latency penalty.

---

## 3. Agentic Reasoning Accuracy and Attention Attribution

### 3.1 Model Accuracy, Instrumentation Neutrality, and Failure Modes

| Model | 228-Chain Baseline (Row / Chain) | 228-Chain Full Stack (Row / Chain) | 418-Chain Expanded (Row / Chain) | Length Truncations (228 Full) |
|---|---:|---:|---:|---:|
| **Qwen 3.8 27B** | 75.8% / 48.2% | **77.3% / 49.6%** | *Queued (×)* | 2.8% (19/683) |
| **Qwen 3.5 35B-A3B** | 67.6% / 27.2% | **66.8% / 24.1%** | **63.4% / 21.8%** | 6.3% (43/683) |
| **Granite 4.2 8B** | 48.6% / 14.0% | **49.0% / 14.0%** | **47.5% / 10.5%** | 23.3% (159/683) |
| **Nemotron 3.5 30B-A3B** | 28.3% / 3.9% | **24.9% / 3.5%** | **23.2% / 3.1%** | 7.6% (52/683) |

*Majority-class baseline across the 228-chain benchmark is 35.9% row accuracy.*

![Accuracy and Failure Modes](figures/fig1_accuracy_and_failures.png)
*Figure 1. Row-level and full-chain accuracy across the 228-chain benchmark and expanded 418-chain suite (A), alongside round-level failure-mode composition under Full Stack instrumentation (B).*

- **Instrumentation preserves accuracy.** Baseline and Full Stack row accuracies match within 0.4–1.5 percentage points for the top three models (and 3.4 pp on Nemotron, whose unstable greedy trajectories amplify floating-point non-determinism). Pairwise Baseline-vs-Full-Stack verdict agreement reaches **89.6%** on `Qwen 3.8 27B` and **85.2%** on `Qwen 3.5 35B-A3B`.
- **Dense reasoning capacity dominates multi-step workflows.** `Qwen 3.8 27B` achieves **49.6%** full-chain accuracy—more than double `Qwen 3.5 35B-A3B` (24.1%) and 14× `Nemotron 3.5` (3.5%)—while generating concise replies (3.0 MB median capture vs. 28.2 MB for Granite).
- **Distinct failure mechanisms.** `Granite 4.2 8B` loses **23.3%** of rounds to generation-length truncation (verbose reasoning loops exhausting token limits), whereas `Nemotron 3.5` finishes concisely but answers incorrectly (**66.9%** wrong answers, falling below the 35.9% majority baseline).
- **Expanded 418-chain generalization.** Across the three completed models on the 418-chain suite, model rankings are completely preserved with a modest 1.5–3.4 pp dip in row accuracy reflecting harder newly added Oak Ridge chains.

### 3.2 Multi-Round Degradation and Evidence-Block Attention

![Multi-Round Trajectory and Attention Attribution](figures/fig2_multiturn_and_attention.png)
*Figure 2. Row accuracy across chain depth Rounds 1–4 (A) and median prompt attention mass localized to each structured evidence block from verified Full Stack bundles (B).*

- **Round 4 reasoning collapse.** While `Qwen 3.8` and `Qwen 3.5` maintain 70%–94% accuracy through Round 3, all four models drop sharply to **5.1%–13.6%** in Round 4 (`n=59`), driven by long-horizon synthesis across accumulated tables and compounding earlier errors.
- **Verified span-aligned attention attribution.** End-to-end extraction from CLIO's provenance-linked SafeTensors archives succeeds across all four models (including TP=2 FP8 and Hybrid MoE). Stronger models concentrate **75%–77%** of retained prompt attention directly onto primary quantitative tables (`db_lookup`: 38%–44%, `stats_lookup`: 31%–39%), whereas `Granite 4.2 8B` exhibits substantially flatter attribution (`db_lookup`: 10%, `stats_lookup`: 18%), consistent with its higher error and truncation rates.

---

## 4. Provenance Archive and Phase 2 Adversarial Readiness

To support downstream model training and attribution research, **1,521 unique multi-round chains** (**4,426** aligned SafeTensors capture files, **152.4 GB** total) are packaged as self-contained provenance bundles on ALCF Eagle (`manifest.json`, round transcripts/verdicts, Flowcept workflow graphs, decode-attention joins, SafeTensors tensors, and `block_attention.json` summaries):

- `Granite 4.2 8B`: 431 unique chains (70.1 GB) — 228-chain + full 418-chain suites complete.
- `Nemotron 3.5 30B-A3B`: 431 unique chains (49.4 GB) — 228-chain + full 418-chain suites complete.
- `Qwen 3.5 35B-A3B`: 431 unique chains (24.3 GB) — 228-chain + full 418-chain suites complete.
- `Qwen 3.8 27B`: 228 unique chains (8.7 GB) — 228-chain complete; 203 expanded-suite delta chains queued.

**Active & Queued Polaris Work (318.5 / 25,000 node-hours spent; 98.7% allocation remaining):**

1. **Granite capture-granularity completion (`×`):** Remaining 7 Granite overhead blocks are actively draining via backfill and queued multi-node jobs.
2. **Qwen 3.8 expanded 418-chain delta (`×`):** Queued on Polaris `small` (10 nodes × 3h, 108+ h eligible wait).
3. **Phase 2 Adversarial Poisoning Suite (`×`):** Aligned with the Oak Ridge/poisoning-team protocol (**9 token-parity perturbation arms × 1,932 chains per model = 7,728 chains total** across schema, QC, rules, alias, format, relocation, floor-raise, injection, and null controls), fully validated for strict per-model token parity and queued across all four models under Full Stack instrumentation.

---

## 5. Summary of Conclusions

- **Production Readiness:** Flowcept workflow provenance is effectively zero-overhead and ready for default-on deployment across dense and MoE scientific agents.
- **Attention Capture Guidance:** Default sparse attention capture (`top_pct=1%–10%`, declared ranges, `layer_stats=false`) preserves model accuracy, fits within standard 1×/2× A100 memory envelopes, and cuts archival storage up to 84× with no added latency over dense capture.
- **Immediate Milestones:** Upon completion of the queued Polaris jobs, this report and repository branch will be updated with finalized Granite sensitivity CIs, Qwen 3.8's 418-chain evaluation, and Phase 2 poison-push vs. tampered-span attention attribution results.
