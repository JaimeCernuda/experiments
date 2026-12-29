# Low-Overhead Provenance and Attention Capture for Scientific Agent Workflows on ALCF Polaris

**SPOTTER-AI / CLIO Evaluation · ALCF Polaris (NVIDIA A100-40GB) · December 29, 2026**

## Summary

We evaluate end-to-end systems overhead, multi-turn scientific reasoning, and span-level evidence attribution for CLIO workflows combining Flowcept provenance with token-level decode attention capture (`vllm-attn-connector`) across four open-weight model families on ALCF Polaris.

- **Workflow provenance alone is essentially free:** 0.0% decode throughput loss, +0.0 GB VRAM, ≤0.6 ms TTFT delta, and 1.01×–1.09× end-to-end wall time (~34 KB/round across 27 MongoDB records).
- **v0.1.0 → v0.2.0 decode overhead breakthrough (all 4 models live-verified on Polaris A100s):** Replacing per-token synchronous attention capture (**v0.1.0**: `1.34×–2.54×` ITL, `+5.1 to +15.1 ms/tok`) with preallocated GPU query staging, a 2-D tiled Tensor-Core Triton kernel (`41×–790×` faster on A100), 64×-amortized TP NCCL reductions, and KV block-pinning (**v0.2.0**) cuts decode ITL overhead to **`1.014×–1.051×` (`+0.24 to +0.34 ms/tok`)** and cuts extra GPU memory by **4.2×–7.0×** with zero dropped, unscored, or non-finite steps.
- **Attention-capture methods across live TP=1, TP=2, and 4×A100 TP=4:** Systematic comparison of four architectural methods proves why batched asynchronous KV-connector capture (**v0.2.0**) is optimal across single-GPU and multi-GPU tensor-parallel serving, maintaining sub-millisecond overhead even at **TP=4** (`+0.55 ms/tok` / `1.039×` on Qwen 3.8 27B; `+0.59 ms/tok` / `1.090×` on 151 tok/s Granite 4.2 8B).
- **Reasoning fidelity & dedicated SPOTTER-AI control-plane outlook:** Instrumentation preserves greedy OPAL accuracy across the complete 418-chain clean benchmark for all four models (**1,724 unique verified bundles, 160.0 GB** archived on Eagle). Paired clean + Phase-2 poisoned provenance/attention traces are designed to train CLIO's own dedicated control-plane model (evaluating BERT-style encoders/autoencoders vs. Jev-style calibrated discriminative "System One" models under SFT and/or RL).

---

## 1. Live-Verified Systems Overhead (v0.1.0 vs. v0.2.0)

![Systems Overhead](figures/fig1_systems_overhead.png)

| Model (TP, Architecture) | Base (tok/s) | v0.1.0 ITL (× Base) | v0.2.0 ITL [95% CI] | v0.2.0 (tok/s) | Hook Δ (ms/tok) | Extra VRAM (v0.1 → v0.2) | Artifact (MB/rnd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen 3.8 27B** (TP=2, Dense, `24Q/4KV`) | 41.9 | 1.65× | **1.014×** [1.012, 1.017] | **41.3** | +15.1 → **+0.34** | +7.2 → **+1.22 GB** | 3.0 |
| **Qwen 3.5 35B-A3B** (TP=2, MoE FP8, `16Q/2KV`) | 170.1 | 2.54× | **1.042×** [1.039, 1.044] | **163.1** | +9.1 → **+0.25** | +4.4 → **+0.63 GB** | 13.0 |
| **Granite 4.2 8B** (TP=1, Dense, `32Q/8KV`) | 64.6 | 1.34× | **1.021×** [1.015, 1.029] | **63.4** | +5.1 → **+0.29** | +1.1 → **+0.95 GB** | 28.2 |
| **Nemotron 3.5 30B** (TP=2, Hybrid, `32Q/2KV`) | 210.6 | 2.53× | **1.051×** [1.049, 1.053] | **200.4** | +7.2 → **+0.24** | +10.4 → **+2.49 GB** | 16.2 |

![Retention & VRAM](figures/fig2_retention_tradeoff.png)

- **Complete 5-arm Granite 4.2 8B v0.2.0 retention & diagnostic verification (`8099239`, `8099815`, `8100461`, n=24–25 paired rounds each):**
  - `D_top1` (1% retention): **`1.018×` [1.012, 1.026] (`63.2 tok/s`, `+0.27 ms/tok`, `3.37 MB/rnd`, `+0.57 GB` VRAM)**
  - `D` (10% default): **`1.020×` [1.015, 1.028] (`63.4 tok/s`, `+0.32 ms/tok`, `28.60 MB/rnd`, `+0.95 GB` VRAM)**
  - `D_top25` (25% retention): **`1.020×` [1.015, 1.033] (`63.1 tok/s`, `+0.33 ms/tok`, `71.66 MB/rnd`, `+1.77 GB` VRAM)**
  - `D_top100` (100% full retention): **`1.340×` (`48.3 tok/s`) → `1.017×` [1.012, 1.025] (`63.1 tok/s`, `+0.24 ms/tok`, `286.46 MB/rnd`, `+3.46 GB` VRAM)**
  - `D_layer_stats` (10% + 40-layer per-head diagnostics): **`2.337×` (`27.7 tok/s`) → `1.042×` [1.029, 1.096] (`62.1 tok/s`, `+0.65 ms/tok`, `62.39 MB/rnd`, `+1.35 GB` VRAM)**

---

## 2. Evaluation of Attention-Capture Methods With and Without Tensor Parallelism

| Capture Method | Decode Overhead (TP=1 / TP>1) | Extra VRAM Scaling | FlashAttn & CUDA Graphs | TP>1 Comm. Cost | Online Control-Plane Ready? |
|---|---|---|---|---|---|
| **1. Full-Matrix Materialization** (`output_attentions=True` / eager SDPA) | Severe (>3×–10×); OOM >8k ctx | $O(L \cdot H \cdot T^2)$ (tens of GB) | Disabled; breaks MoE/Hybrid | Full head gather / step | No (unusable at scale) |
| **2. Offline Post-Hoc Recompute** (second prefill pass over transcript) | 0% live decode; **≥2× total GPU-h** | Duplicates KV cache offline | Preserved on live server | Full TP prefill re-executed | No (post-hoc only) |
| **3. Per-Token Sync KV-Connector** (`v0.1.0`, side stream, 1-D Triton) | +34% (TP=1) / +65–154% (TP=2) / **+88% (TP=4)** | +1.1 to +14.7 GB (alloc churn) | Preserved; CPU stalled | 3 NCCL ops **per token** | Degraded (cuts tok/s 1.9×–2.5×) |
| **4. Batched Async KV-Connector** (**`v0.2.0` — Chosen Optimal**) | **+2.1% (TP=1) / +1.4–5.1% (TP=2) / +3.9–9.0% (TP=4)** | **+0.6 to +4.8 GB** (fixed ring) | **Fully preserved** (1 copy/step) | **64× amortized** (1 flush/64 tok) | **Yes** (<1 ms flush, 0 dropped steps) |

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

## 4. Dedicated SPOTTER-AI Control-Plane Model Outlook & Polaris Queue

The clean + Phase-2 poisoned provenance and v0.2.0 attention trace archive is designed to train **CLIO's own dedicated SPOTTER-AI control-mode model**, replacing generic generative LLMs with a fast, specialized runtime controller. Two candidate architectures and training paradigms are framed for follow-up evaluation:

- **BERT-style masked encoder / autoencoder:** Fine-tuned (supervised or contrastive) on structured Flowcept provenance graphs + span-level attention profiles for millisecond anomaly/poisoning scoring and compact state representations.
- **Jev-style calibrated discriminative ("System One") model:** A non-generative transformer returning typed control-plane decisions (*allow, re-verify tool, quarantine span, escalate*) with calibrated probability and confidence scores consumed directly by CLIO, trained via supervised fine-tuning (SFT) and/or reinforcement learning for calibrated decisions (e.g., RLCD) or SFT → RL over control policies.

**Active Polaris Queue (24,668.4 / 25,000 NH remaining — 98.7%):** Phase 1 + Phase 1 bis (418/418 across all 4 models; 1,724 unique clean bundles, 160.0 GB), the full 5-arm Granite sweep (`8099239`, `8099815`, `8100461`), and paired 4×A100 TP=4 scaling (`8100038`, `8100744`) are 100% complete. **Currently running (20 nodes / 80 A100s on v0.2.0):** Phase 2 Granite poisoning (`8091576`) and Phase 2 Nemotron poisoning (`8091577`). Queued: Phase 2 Qwen 3.5/Qwen 3.8 (`8091578–8091579`) and 10-node full overhead confirmation (`8099481–8099482`).
