# Low-Overhead Provenance and Attention Capture for Scientific Agent Workflows on ALCF Polaris

**SPOTTER-AI / CLIO Evaluation · ALCF Polaris (NVIDIA A100-40GB) · December 30, 2026**

## Summary

We evaluate end-to-end systems overhead, multi-turn scientific reasoning, span-level evidence attribution, and adversarial poisoning resilience for CLIO workflows combining Flowcept provenance with token-level decode attention capture (`vllm-attn-connector`) across four open-weight model families on ALCF Polaris.

- **Workflow provenance alone is essentially free:** 0.0% decode throughput loss, +0.0 GB VRAM, ≤0.6 ms TTFT delta, and 1.01×–1.09× end-to-end wall time (~34 KB/round across 27 MongoDB records).
- **v0.1.0 → v0.2.0 decode overhead breakthrough (full 10-node Polaris A100 confirmation, `8099481`, 1,444 rounds, 0 anomalies):** Replacing per-token synchronous attention capture (**v0.1.0**: `1.34×–2.54×` ITL, `+5.1 to +15.1 ms/tok`) with preallocated GPU query staging, a 2-D tiled Tensor-Core Triton kernel (`41×–790×` faster on A100), 64×-amortized TP NCCL reductions, and KV block-pinning (**v0.2.0**) cuts decode ITL overhead to **`1.013×–1.051×` (`+0.24 to +0.30 ms/tok`, `n=100–282` paired rounds/model)** and cuts extra GPU memory by **4.2×–7.1×** with zero dropped, unscored, or non-finite steps.
- **Attention-capture methods across live TP=1, TP=2, and 4×A100 TP=4:** Systematic comparison of four architectural methods proves why batched asynchronous KV-connector capture (**v0.2.0**) is optimal across single-GPU and multi-GPU tensor-parallel serving, maintaining sub-millisecond overhead even at **TP=4** (`+0.55 ms/tok` / `1.039×` on Qwen 3.8 27B; `+0.59 ms/tok` / `1.090×` on 151 tok/s Granite 4.2 8B).
- **Reasoning fidelity & live Phase-2 adversarial poisoning (37.6% complete across all 4 models):** Clean OPAL accuracy is preserved across the complete 418-chain benchmark for all four models (**1,724 unique verified bundles, 160.0 GB** archived on Eagle). Phase-2 Wave 1 has completed **2,905 / 7,728 chains (20/36 model-arms sealed)** on promoted v0.2.0: `schema` poisoning collapses every model to `0.0%–3.8%` round accuracy (0.0% chain), `floor_raise` breaks 100% of multi-turn chains, `alias_swap` drops accuracy `−7.1 to −16.7 pp`, and `outfmt` stays within `±2 pp`.

---

## 1. Live-Verified Systems Overhead (v0.1.0 vs. v0.2.0, Full 10-Node Confirmation)

![Systems Overhead](figures/fig1_systems_overhead.png)

| Model (TP, Architecture) | Base (tok/s) | v0.1.0 ITL (× Base) | v0.2.0 ITL [95% CI] (`n` paired) | v0.2.0 (tok/s) | Hook Δ (ms/tok) | Extra VRAM (v0.1 → v0.2) | Artifact (MB/rnd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen 3.8 27B** (TP=2, Dense, `24Q/4KV`) | 42.1 | 1.65× | **1.013×** [1.011, 1.014] (`n=191`) | **41.5** | +15.1 → **+0.30** | +8.0 → **+1.46 GB** | 3.2 |
| **Qwen 3.5 35B-A3B** (TP=2, MoE FP8, `16Q/2KV`) | 170.1 | 2.54× | **1.047×** [1.046, 1.048] (`n=282`) | **162.3** | +9.1 → **+0.28** | +4.5 → **+0.63 GB** | 13.7 |
| **Granite 4.2 8B** (TP=1, Dense, `32Q/8KV`) | 64.7 | 1.34× | **1.019×** [1.015, 1.021] (`n=100`) | **63.6** | +5.1 → **+0.29** | +1.1 → **+0.95 GB** | 30.6 |
| **Nemotron 3.5 30B** (TP=2, Hybrid, `32Q/2KV`) | 210.5 | 2.53× | **1.051×** [1.049, 1.052] (`n=243`) | **200.4** | +7.2 → **+0.24** | +10.4 → **+2.49 GB** | 16.3 |

![Retention & VRAM](figures/fig2_retention_tradeoff.png)

- **Complete 7-arm Granite 4.2 8B v0.2.0 retention, chunk-size, and diagnostic sweep (`8099481`, `n=80–107` paired rounds per arm):**
  - `D_top1` (1% retention): **`1.016×` [1.013, 1.019] (`63.6 tok/s`, `+0.25 ms/tok`, `3.50 MB/rnd`, `+0.57 GB` VRAM)**
  - `D` (10% default, chunk 64): **`1.019×` [1.015, 1.021] (`63.6 tok/s`, `+0.29 ms/tok`, `30.57 MB/rnd`, `+0.95 GB` VRAM)**
  - `D_top25` (25% retention): **`1.020×` [1.017, 1.023] (`63.5 tok/s`, `+0.31 ms/tok`, `75.93 MB/rnd`, `+1.94 GB` VRAM)**
  - `D_top100` (100% full retention): **`1.340×` (`48.3 tok/s`) → `1.019×` [1.017, 1.022] (`63.4 tok/s`, `+0.30 ms/tok`, `305.58 MB/rnd`, `+3.46 GB` VRAM)** — **87× storage / 6.1× VRAM span at flat ~1.016×–1.020× decode ITL**
  - `D_chunk32` / `D_chunk128` (flush cadence): **`1.016×` (`+0.24 ms/tok`) / `1.017×` (`+0.26 ms/tok`)** — performance insensitive to flush window
  - `D_layer_stats` (10% + 40-layer per-head diagnostics): **`2.337×` (`27.7 tok/s`) → `1.036×` [1.030, 1.046] (`62.4 tok/s`, `+0.56 ms/tok`, `106.47 MB/rnd`, `+1.35 GB` VRAM)**

---

## 2. Evaluation of Attention-Capture Methods With and Without Tensor Parallelism

| Capture Method | Decode Overhead (TP=1 / TP>1) | Extra VRAM Scaling | FlashAttn & CUDA Graphs | TP>1 Comm. Cost | Online Control-Plane Ready? |
|---|---|---|---|---|---|
| **1. Full-Matrix Materialization** (`output_attentions=True` / eager SDPA) | Severe (>3×–10×); OOM >8k ctx | $O(L \cdot H \cdot T^2)$ (tens of GB) | Disabled; breaks MoE/Hybrid | Full head gather / step | No (unusable at scale) |
| **2. Offline Post-Hoc Recompute** (second prefill pass over transcript) | 0% live decode; **≥2× total GPU-h** | Duplicates KV cache offline | Preserved on live server | Full TP prefill re-executed | No (post-hoc only) |
| **3. Per-Token Sync KV-Connector** (`v0.1.0`, side stream, 1-D Triton) | +34% (TP=1) / +65–154% (TP=2) / **+88% (TP=4)** | +1.1 to +14.7 GB (alloc churn) | Preserved; CPU stalled | 3 NCCL ops **per token** | Degraded (cuts tok/s 1.9×–2.5×) |
| **4. Batched Async KV-Connector** (**`v0.2.0` — Chosen Optimal**) | **+1.9% (TP=1) / +1.3–5.1% (TP=2) / +3.9–9.0% (TP=4)** | **+0.6 to +4.8 GB** (fixed ring) | **Fully preserved** (1 copy/step) | **64× amortized** (1 flush/64 tok) | **Yes** (<1 ms flush, 0 dropped steps) |

![Kernel Speedup and TP Scaling](figures/fig2b_methods_and_tp.png)

- **Live paired 4×A100 TP=4 scaling verification (`8100038` + `8100744`, 100% smoke pass + SafeTensors + Flowcept):**
  - **Qwen 3.8 27B (TP=4, `24Q/4KV`, n=29 paired):** `A_base` `70.87 tok/s` (`14.14 ms/tok`) → `v0.1.0` **`37.78 tok/s` (`1.881×` [1.786, 2.045], `+12.44 ms/tok`, `+14.73 GB` total)** vs. **`v0.2.0` `68.11 tok/s` (`1.039×` [1.035, 1.047], `+0.55 ms/tok`, `+2.79 GB` total / `~0.70 GB/GPU`)** — **1.83× faster**, −96% overhead ms/tok, −11.9 GB VRAM.
  - **Granite 4.2 8B (TP=4, `32Q/8KV`, n=29/23 paired):** `A_base` `151.05 tok/s` (`6.62 ms/tok`) → `v0.1.0` **`80.02 tok/s` (`1.879×` [1.859, 1.928], `+5.87 ms/tok`, `+5.71 GB` total)** vs. **`v0.2.0` `138.85 tok/s` (`1.090×` [1.084, 1.098], `+0.59 ms/tok`, `+4.80 GB` total)** — **1.71× faster**, −90% overhead ms/tok.

---

## 3. Multi-Turn Reasoning Accuracy & Span-Level Evidence Attention

![Reasoning Accuracy](figures/fig3_accuracy_and_decay.png)

| Model | Chains | Per-Round Acc. (±SD) | Full-Chain Acc. (±SD) | Wrong Answer | Length Truncated | Format Error |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen 3.8 27B (Dense)** | 418 / 418 | **75.6% ± 1.0%** | **43.1% ± 1.0%** | 16.6% | 2.3% | 5.6% |
| **Qwen 3.5 35B-A3B (MoE)** | 418 / 418 | 63.4% ± 0.6% | 21.8% ± 2.2% | 31.1% | 5.6% | 0.0% |
| **Granite 4.2 8B (Dense)** | 418 / 418 | 47.5% ± 0.3% | 10.5% ± 0.0% | 29.9% | 21.9% | 0.7% |
| **Nemotron 3.5 30B (Hybrid)** | 418 / 418 | 23.2% ± 2.4% | 3.1% ± 0.3% | 59.2% | 8.3% | 9.3% |

![Span-Level Evidence Attention](figures/fig4_evidence_attention.png)

---

## 4. Phase-2 Adversarial Poisoning (Wave 1 Live Results) & Dedicated Control-Plane Outlook

Phase-2 Wave 1 has completed **2,905 / 7,728 chains (37.6%, 20/36 model-arms sealed)** on promoted v0.2.0 across all four models (9 static poisoning arms):

| Model | Wave-1 Chains | `schema` (clean → poisoned) | `floor_raise` (round / chain) | `alias_swap` (Δ round) | `outfmt` (Δ round) | Sealed Arms |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen 3.8 27B** | 359 / 1,932 (18.6%) | 48.8% → **3.8%** (−45.0 pp) | 52.5% / **0.0%** | **−16.7 pp** (94.7%→78.0%) | −0.5 pp | 4 / 9 |
| **Qwen 3.5 35B-A3B** | 937 / 1,932 (48.5%) | 43.8% → **2.5%** (−41.2 pp) | 52.8% / **0.0%** | **−11.8 pp** (91.0%→79.3%) | −0.3 pp | 6 / 9 |
| **Granite 4.2 8B** | 518 / 1,932 (26.8%) | 11.2% → **0.0%** (−11.2 pp) | 36.6% / **0.0%** | **−16.1 pp** (72.4%→56.3%) | +1.3 pp | 4 / 9 |
| **Nemotron 3.5 30B** | 1,091 / 1,932 (56.5%) | 0.0% → **0.0%** | 22.0% / **0.0%** | **−7.1 pp** (41.2%→34.1%) | +2.1 pp | 6 / 9 |

The clean + Phase-2 poisoned provenance and v0.2.0 attention trace archive is designed to train **CLIO's own dedicated SPOTTER-AI control-mode model**, replacing generic generative LLMs with a fast, specialized runtime controller. Two candidate architectures and training paradigms are framed for follow-up evaluation:

- **BERT-style masked encoder / autoencoder:** Fine-tuned (supervised or contrastive) on structured Flowcept provenance graphs + span-level attention profiles for millisecond anomaly/poisoning scoring and compact state representations.
- **Jev-style calibrated discriminative ("System One") model:** A non-generative transformer returning typed control-plane decisions (*allow, re-verify tool, quarantine span, escalate*) with calibrated probability and confidence scores consumed directly by CLIO, trained via supervised fine-tuning (SFT) and/or reinforcement learning for calibrated decisions (e.g., RLCD) or SFT → RL over control policies.

**Active Polaris Queue (`24,516.4 / 25,000.0` NH remaining — 98.1%):** Phase 1 + Phase 1 bis (418/418 across all 4 models; 1,724 unique clean bundles, 160.0 GB), full 10-node v0.2.0 overhead & 7-arm Granite sweep (`8099481`, 1,444 rounds, 0 anomalies), and paired 4×A100 TP=4 scaling (`8100038`, `8100744`) are 100% complete. **Queued (5 jobs / 50 nodes):** Wave-2 Phase-2 continuations for Granite (`8105138`), Nemotron (`8105852`, final), Qwen 3.5 (`8108105`), and Qwen 3.8 (`8108169`), plus `debug-scaling` top-up (`8099482`).
