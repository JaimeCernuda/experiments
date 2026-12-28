# Systems Overhead and Reasoning Evaluation of Provenance- and Attention-Instrumented Scientific Workflows on ALCF Polaris

**SPOTTER-AI / CLIO Evaluation**  
ALCF Polaris (NVIDIA A100-40GB) · December 28, 2026

---

## Abstract

We evaluate the systems overhead, reasoning accuracy, and span-level attribution behavior of coupling workflow provenance (Flowcept) with token-level decode attention capture (`vllm-attn-connector`) across four open-weight language model families executing the multi-round OPAL scientific reasoning benchmark on ALCF Polaris. Workflow provenance alone is effectively free, adding 0.0% decode throughput loss, 0.0 GB GPU memory, and 1.01×–1.09× end-to-end wall time (~34 KB/round). By contrast, current decode attention capture incurs +4.8 to +13.9 ms/token, reducing decode throughput by 25–37% on dense models (1.33×–1.52× wall time) and 58–61% on high-throughput Mixture-of-Experts (MoE) models (2.42×–2.44× wall time). A retention-ratio sweep on Granite 4.2 8B demonstrates that reducing stored prompt tokens by 84× (from 100% to 1%, 280.1 MB down to 3.3 MB/round) leaves decode latency completely unchanged (1.30×–1.33×). Code-level profiling of `vllm-attn-connector` reveals why: although GPU kernels are queued onto a side stream, per-layer Python/Triton dispatch (~160–400 eager operations per token), per-token tensor-parallel NCCL collectives, and single-process engine execution (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) stall the vLLM worker thread between CUDA-graph replays. Across reasoning evaluations, instrumentation preserves accuracy within run-to-run variance, with Qwen 3.8 27B leading at 76.6% per-round (48.9% full-chain) accuracy, while all four models collapse sharply in Round 4 (4.2%–14.4%). Finally, span-aligned attribution confirms that top models focus heavily on structured database and statistical evidence tables, establishing an end-to-end foundation for upcoming adversarial poisoning evaluations once the connector's synchronous per-token path is refactored.

---

## 1. Experimental Methodology

We evaluate four pinned model checkpoints spanning dense, sparse MoE, and hybrid Mamba-Transformer architectures on ALCF Polaris A100-40GB nodes under `vllm==0.27.0` with greedy decoding (`temperature=0`) and long-term memory disabled (verified as strictly one LLM invocation per round):

- **Qwen 3.8 27B** (Dense BF16, 2×A100 TP=2)
- **Qwen 3.5 35B-A3B** (MoE FP8, 2×A100 TP=2)
- **Granite 4.2 8B** (Dense BF16, 1×A100 TP=1)
- **Nemotron 3.5 30B-A3B** (Hybrid Mamba-Transformer MoE BF16, 2×A100 TP=2)

Systems overhead is measured via matched `(replicate, chain, round)` pairs across a stratified 30-chain × 3-replicate subset (90 chains/block) with repeated uninstrumented baseline blocks (`Start`, `Mid`, `End`) confirming a measurement drift floor of ±1.2% wall time and ±0.4% decode throughput. Reasoning accuracy is evaluated on the OPAL multi-round scientific benchmark (418 chains complete for Qwen 3.5, Granite 4.2, and Nemotron 3.5; 228/418 chains complete for Qwen 3.8 with the remaining 190 queued). Active partial sweeps and pending runs are marked with `*` in figures and tables.

---

## 2. Systems Overhead and Root-Cause Bottleneck Diagnosis

### 2.1 Workflow Provenance vs. Full-Stack Instrumentation

**Figure 1** (`figures/fig1_systems_overhead.png`) and **Table 1** separate workflow provenance overhead (Flowcept only) from full-stack instrumentation (Flowcept + default Top-10% decode attention capture).

| Model (Deployment) | Base Decode (tok/s) | Drift Check (End/Start) | Prov. Only Wall | Full Stack Wall | Full Decode (tok/s) | Added Hook Cost | Extra VRAM | Capture Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen 3.8 27B (Dense, 2×A100) | 42.1 | 1.01× | 1.05× | 1.52× | 26.6 (−37%) | +13.9 ms/tok | +8.0 GB | 3.0 MB/rnd |
| Qwen 3.5 35B-A3B (MoE FP8, 2×A100) | 170.1 | 1.00× | 1.04× | 2.44× | 70.7 (−58%) | +8.3 ms/tok | +4.5 GB | 13.0 MB/rnd |
| Granite 4.2 8B (Dense, 1×A100) | 64.5 | 1.00× | 1.01× | 1.33× | 49.3 (−25%) | +4.8 ms/tok | +1.3 GB | 28.2 MB/rnd |
| Nemotron 3.5 30B (Hybrid, 2×A100) | 210.5 | 1.00× | 1.09× | 2.42× | 82.6 (−61%) | +7.4 ms/tok | +10.4 GB | 16.2 MB/rnd |

Flowcept workflow provenance adds virtually zero inference penalty: 0.0% decode throughput loss across all four models, +0.0 GB GPU memory, ≤0.6 ms TTFT delta, and 1.01×–1.09× wall time (~0.5–1.0 s/round for 27 MongoDB documents, ~34 KB/round). By contrast, enabling attention capture imposes an Amdahl-governed per-token penalty of +4.8 to +13.9 ms/token. Fast MoE models (4.7–5.9 ms/token baseline step time) absorb the steepest relative slowdown (2.42×–2.44×) because a ~7–8 ms/token instrumentation cost exceeds the model's own decode step.

### 2.2 Storage and Memory Scale 84× with Retention; Decode Latency Does Not

**Figure 2** (`figures/fig2_retention_tradeoff.png`) evaluates Granite 4.2 8B across prompt-token retention ratios from 1% to 100% plus optional per-layer diagnostics. Lowering retention from 100% to 1% cuts SafeTensors storage by **84×** (280.1 → 3.3 MB/round) and extra GPU memory by **46×** (+4.6 → +0.1 GB), yet end-to-end wall-time slowdown remains completely flat at **1.30×–1.33×** across every retention setting (fixed-chunk configurations without declared ranges likewise sit on the same 1.30×–1.32× plateau). Enabling per-layer diagnostics increases wall time sharply to **2.29×** (−57.2% tok/s).

### 2.3 Code-Level Root Cause and Path to Near-Zero Async Overhead

Direct inspection of `vllm-attn-connector` (`connector.py`, `kernels.py`) and CLIO's vLLM launcher (`native_vllm.py`) explains why current capture fails to behave asynchronously:

1. **Synchronous per-token Python/Triton dispatch on the worker thread:** Although `score_step()` (`connector.py:669–860`) places GPU kernels on a side stream, the Python loop over all attention layers executes synchronously on vLLM's main worker thread after every single decode token. Each layer allocates a fresh scratch buffer (`kernels.py:113`) and launches ~10 eager PyTorch/Triton kernels (160–400 Python ops/token), blocking the next CUDA-graph replay (which itself needs <0.2 ms CPU time).
2. **Per-token tensor-parallel collectives:** Under TP=2, `_reduce_row()` (`connector.py:1188–1205`) invokes three NCCL collectives (`all_reduce` + two `all_gather`s) on *every* decode token, serializing both GPUs and contending with vLLM's forward-pass collectives.
3. **Hard GPU-to-CPU stalls under per-layer diagnostics:** Line 820 executes `float(lmax.sum())` inside the per-layer loop, forcing 40 `cudaStreamSynchronize()` stalls per decode token on Granite 4.2 8B and producing the 2.29× wall-time jump.
4. **Process-model asymmetry:** `native_vllm.py:186` sets `VLLM_ENABLE_V1_MULTIPROCESSING=0` for attention variants, collapsing the HTTP server and GPU engine into one Python process.

**Engineering fix:** Because the CUDA-graphed probe already copies decode queries into a persistent GPU buffer (`probe.py`), the connector should append each token's compact query vector into a preallocated GPU ring buffer during decode—requiring zero per-layer Python loops and zero per-token NCCL calls—and defer batched `q·K^T` scoring, TP reduction, and top-k selection to request completion (or periodic 64-token windows) on a background stream/worker. Eliminating `float()` host syncs and re-enabling v1 multiprocessing removes the remaining stalls.

---

## 3. Multi-Turn Scientific Reasoning Performance

**Figure 3** (`figures/fig3_accuracy_and_decay.png`) summarizes overall accuracy pooled across instrumentation modes alongside per-round decay across conversation turns, and **Table 2** details failure-mode composition.

| Model | Evaluated Chains | Per-Round Acc. (±SD across modes) | Full-Chain Acc. (±SD across modes) | Wrong Answer | Length Truncated | Format Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen 3.8 27B* | 228 / 418 | 76.6% ± 1.0% | 48.9% ± 1.0% | 20.1% | 2.8% | 0.0% |
| Qwen 3.5 35B-A3B | 418 / 418 | 63.4% ± 0.6% | 21.8% ± 2.2% | 26.8% | 6.3% | 0.0% |
| Granite 4.2 8B | 418 / 418 | 47.5% ± 0.3% | 10.5% ± 0.0% | 27.2% | 23.3% | 0.4% |
| Nemotron 3.5 30B | 418 / 418 | 23.2% ± 2.4% | 3.1% ± 0.3% | 66.9% | 7.9% | 0.3% |

*Instrumentation invariance:* Paired baseline vs. full-stack runs on the 228 matched chains differ by ≤1.5 percentage points for the top three models (SD 0.3–1.0 pp), confirming that provenance and attention instrumentation do not materially alter model reasoning.

*Multi-round compounding:* Every model suffers severe degradation by Round 4 (4.2%–14.4% accuracy), where synthesis across earlier turns is required. Failure profiles diverge sharply by architecture: Granite 4.2 8B loses nearly one-quarter of all rounds (23.3%) to generation-length truncation, whereas Nemotron 3.5 30B terminates cleanly but produces incorrect answers on 66.9% of rounds (below the 35.9% majority-class baseline).

---

## 4. Span-Level Evidence Attention Attribution

**Figure 4** (`figures/fig4_evidence_attention.png`) reports the median prompt attention mass each model allocates to the five structured evidence categories in the OPAL prompts, extracted directly from verified Condition D bundles (`1,521` unique chains, `4,426` SafeTensors artifacts, `152.43 GB` archived on ALCF Eagle).

Three models—Qwen 3.8 27B, Qwen 3.5 35B-A3B, and Nemotron 3.5 30B—concentrate high prompt attention on structured numerical evidence, placing 38%–44% median mass on Database Records and 31%–46% on Statistical Summaries, plus 13%–18% on Quality Control tables. Notably, Nemotron 3.5 attends strongly to the right evidence tables (39% Database, 46% Statistics) despite scoring only 23.2% accuracy, showing that attending to relevant spans is necessary but insufficient for multi-step synthesis. Conversely, Granite 4.2 8B allocates far less attention to structured evidence (10% Database, 18% Statistics, 6% QC), diffusing attention over prompt framing in line with its high truncation rate.

---

## 5. Ongoing Work and Next Steps

1. **Connector optimization (priority for publication):** Refactor `vllm-attn-connector` to buffer decode queries on GPU and execute batched scoring off the decode critical path, eliminating the +4.8 to +13.9 ms/token synchronous Python/NCCL bottleneck before final camera-ready overhead curves.
2. **Queued Polaris completions:** Complete the 7 partial Granite capture-granularity blocks, Qwen 3.8's remaining 190 OPAL chains, and the four-model Phase 2 adversarial poisoning evaluation (318.5 / 25,000 node-hours spent; 98.7% remaining).
