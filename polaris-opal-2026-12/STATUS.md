# OPAL Extended Benchmark 2026-12 — Status

- **Updated:** 2026-12-29 07:50 UTC
- **Complete 5-Arm Granite v0.2.0 Retention & Diagnostic Sweep LIVE-VERIFIED (`8099239`, `8099815`, `8100461`, n=24–25 paired rounds each):**
  - `D_top1` (1%): **`1.018×` [1.012, 1.026] (`+0.27 ms/tok`, `3.37 MB/rnd`, `+0.57 GB` VRAM)**
  - `D` (10%): **`1.020×` [1.015, 1.028] (`+0.32 ms/tok`, `28.60 MB/rnd`, `+0.95 GB` VRAM)**
  - `D_top25` (25%): **`1.020×` [1.015, 1.033] (`+0.33 ms/tok`, `71.66 MB/rnd`, `+1.77 GB` VRAM)**
  - `D_top100` (100%): v0.1.0 `1.340×` → **`1.017×` [1.012, 1.025] (`+0.24 ms/tok`, `286.46 MB/rnd`, `+3.46 GB` VRAM)**
  - `D_layer_stats` (10% + 40L diag): v0.1.0 `2.337×` → **`1.042×` [1.029, 1.096] (`+0.65 ms/tok`, `62.39 MB/rnd`, `+1.35 GB` VRAM)**
- **4×A100 TP=4 Scaling LIVE-VERIFIED (`8100038`, 100% smoke pass + SafeTensors + Flowcept):**
  - `qwen3.8-27b` (TP=4, `24Q/4KV`, n=29 paired): `A_base` `70.87 tok/s` → **v0.2.0 `68.11 tok/s` (`1.039×` [1.035, 1.047], `+0.55 ms/tok`, `+2.79 GB` total / ~0.70 GB/GPU)**; identical TP=4 smoke prompt took `25.2 s` on v0.1.0 vs. `13.3 s` on v0.2.0 (**1.89× slower**).
  - `granite-4.2-8b` (TP=4, `32Q/8KV`, n=23 paired): `A_base` `151.05 tok/s` → **v0.2.0 `138.85 tok/s` (`1.090×` [1.087, 1.098], `+0.59 ms/tok`, `+6.39 GB` med total)**.
- **Queued TP=4 v0.1.0 companion (`8100744`, `debug`, 2n × 1h)** + 10-node v0.2.0 confirmation (`8099482`, `8099481`) + Phase 1 bis Qwen 3.8 (`8089661`) + Phase 2 (`8091576–79`).
- **Host:** `polaris-login-02`
- **Allocation:** `SPOTTER-AI` (17499 / 17507) — **24,672.2** node-hours remaining, **327.8** spent across 73 jobs (10% floor = **2,500.0** node-hours)
- **Root:** `/lus/eagle/projects/SPOTTER-AI/jcernuda/clio-opal-2026-12` (`508G / 2.0T` Eagle used, `1.6T` free; Phase 1 + P1bis bundles = `137G`, HF models = `165G`)
- **Benchmark CSVs:**
  - Phase 1 (228 chains / 683 rows): `$ROOT/operator/spotter-ai-opal.csv` (verified sha256 `f76f3fecb543c9295b127891af8add5b951b0458c548af7a0d5fbfbdc3c7915c`)
  - Phase 1 bis + Amal-aligned Phase 2 (Oak Ridge `b501871`, 418 chains / 1,256 rows): `$ROOT/operator/bis/spotter-ai-opal-418.csv` (verified sha256 `e96256095ec73728a8e017d8ec96588a34b6554a001d84bdd4b7b8d14592f755`; 215 byte-for-byte identical Phase 1 chains reused, 203 delta chains to run)
- **Pinned Latest Compatible Stack (all clean local commits, zero upstream pushes):**
  - `clio-agent`: `v0.9.7.8` (`local/opal-bench-2026-12` @ `d08381f61`)
  - `vllm-attn-connector`: **v0.2.0 batched-async** (`local/opal-bench-2026-12` @ `aab42e8`, promoted to `$ROOT/build/connector/`; v0.1.0 archived to `$ROOT/build/connector-v1/`)
  - `amal-opal-experiments`: `local/polaris-4model-parity` @ `746f989` (from `GueroudjiAmal/Opal_experiments@07faa0d`, 36/36 model-arm pairs verified at 0 unbalanced token parity)
  - `vllm==0.27.0` (aligned across `native-cuda` and `native-cuda-attention`)

## Current Phase
- **`vllm-attn-connector` v0.2.0 Performance Fix — LIVE-VERIFIED ON POLARIS A100s (`8099239`), Full 10-Block v0.2.0 Sweep Queued:**
  - **Root cause fixed:** Re-engineered `connector.py` + `kernels.py` (`aab42e8`) to eliminate per-token eager scoring, per-token TP NCCL collectives, `PAD_B=1024` padding on `block_size=784`, and `float()` CPU sync stalls in `layer_stats`: fused `torch._foreach_copy_` staging into 64-step preallocated GPU ring buffers, 2-D tiled Tensor-Core Triton kernel (`decode_attention_batch`), 64× amortized TP NCCL reduction, and vLLM `delay_free_blocks=True` + `get_finished()` block-pinning handshake.
  - **A100 Triton microbenchmark (64-step window, `test_batched_equivalence.py` PASS `<5e-4` bf16 / `<1e-5` fp32):**
    - Granite 4.2 8B (`L=40, T=2048`): `117.28 ms` → **`2.84 ms`** (**41.3× faster**)
    - Qwen 3.5 35B MoE TP=2 (`L=10, T=2048`): `30.45 ms` → **`0.68 ms`** (**44.6× faster**)
    - Qwen 3.8 27B TP=2 (`L=16, T=2048, bs=784`): `733.40 ms` → **`0.93 ms`** (**789.8× faster**)
  - **Live end-to-end CLIO + vLLM + Flowcept + Attention Capture (`8099239` & `8099495`, paired vs Baseline `A_start`, 0 unscored/dropped/nonfinite steps across all 4 models):**
    - `qwen3.8-27b` (TP=2, `bs=784`, n=31): vLLM ITL `1.646×` (v0.1.0, `25.63 tok/s`) → **`1.014×` (+1.4%, `41.32 tok/s` vs `41.92 tok/s` Baseline)**; extra VRAM `+7,376 MiB` → **`+1,252 MiB` (5.9× less)**.
    - `granite-4.2-8b` (TP=1, n=24): vLLM ITL `1.340×` (v0.1.0, `48.69 tok/s`) → **`1.021×` (+2.1%, `63.37 tok/s` vs `64.58 tok/s` Baseline)**; extra VRAM `+1,124 MiB` → **`+970 MiB`**.
    - `qwen3.5-35b-a3b-fp8` (TP=2, n=62): vLLM ITL `2.544×` (v0.1.0, `66.84 tok/s`) → **`1.042×` (+4.2%, `163.11 tok/s` vs `170.07 tok/s` Baseline)**; extra VRAM `+4,484 MiB` → **`+646 MiB` (6.9× less)**.
    - `nemotron-3.5-lightning-30b-a3b` (TP=2, n=81): vLLM ITL `2.527×` (v0.1.0, `83.42 tok/s`) → **`1.051×` (+5.1%, `200.43 tok/s` vs `210.56 tok/s` Baseline)**; extra VRAM `+10,690 MiB` → **`+2,552 MiB` (4.2× less)**.
  - **Full v0.2.0 Overhead & Granite Retention Sweep** (`evidence/phase1/overhead_v2/`, keeping v0.1.0 intact in `evidence/phase1/overhead/` for Before/After comparison): queued in `small` (`8099481`, 10n × 3h), `debug-scaling` (`8099482`, 10n × 1h), and 2-node `debug` backfill (`8099815`: Granite `D_layer_stats` + `D_top100`).
- **Phase 1 Accuracy & Provenance Bundles — 100% COMPLETE (`912/912` A, `912/912` D, `912/912` verified bundles):**
  - `granite-4.2-8b`: **228/228 A** (`48.6%` row / `14.0%` chain), **228/228 D** (`49.0%` row / `14.0%` chain), **228/228 bundles COMPLETE**.
  - `nemotron-3.5-lightning-30b-a3b`: **228/228 A** (`28.3%` row / `3.9%` chain), **228/228 D** (`24.9%` row / `3.5%` chain), **228/228 bundles COMPLETE**.
  - `qwen3.5-35b-a3b-fp8`: **228/228 A** (`67.6%` row / `27.2%` chain), **228/228 D** (`66.8%` row / `24.1%` chain), **228/228 bundles COMPLETE**.
  - `qwen3.8-27b`: **228/228 A** (`75.8%` row / `48.2%` chain), **228/228 D** (`77.3%` row / `49.6%` chain), **228/228 bundles COMPLETE**.
- **Phase 1 bis (203 delta chains from Oak Ridge `b501871`, unified 418-chain clean baseline — 3/4 models 100% COMPLETE):**
  - `granite-4.2-8b`: **COMPLETE (`418/418` unified D & verified bundles; `47.5%` row / `10.5%` chain across `1,256` rows)**.
  - `nemotron-3.5-lightning-30b-a3b`: **COMPLETE (`418/418` unified D & verified bundles; `23.2%` row / `3.1%` chain across `1,256` rows)**.
  - `qwen3.5-35b-a3b-fp8`: **COMPLETE (`418/418` unified D & verified bundles; `63.4%` row / `21.8%` chain across `1,256` rows)**.
  - `qwen3.8-27b`: queued in `small` (`8089661`, 10n × 3h — will run on promoted v0.2.0).
- **Amal-aligned Phase 2 (9 static poisoning arms × 4 models, 1,932 chains/model, 36/36 verified 0 unbalanced):** All 4 model starter jobs **QUEUED in `small`** (`8091576` Granite, `8091577` Nemotron, `8091578` Qwen 3.5, `8091579` Qwen 3.8; 10n × 3h each — all will run on promoted v0.2.0).

## Completed
- **Allocation & storage:** Verified `SPOTTER-AI` (25,000.0 NH available; 10% floor = 2,500.0 NH), canonical Lustre root (`2.0 TB` free), and PBS queues (`debug`, `capacity`, `preemptable`).
- **Benchmark split:** Verified `spotter-ai-opal.csv` (exact sha256, 683 rows / 228 chains) in `$ROOT/operator/` (mode `700`/`600`), split once into `$ROOT/data/opal_prompts.csv` (prompts only) and `$ROOT/operator/opal_answers.json` (mode `600`, scorer only). Saved fixed-seed 30-chain overhead subset (`$ROOT/data/overhead_chains_30.json`, seed `20261210`, warmup `exp67-chain-2-01`).
- **Staged repositories (all on local branch `local/opal-bench-2026-12`, zero upstream pushes):**
  - `$ROOT/src/clio-agent` (from `main` @ `993bd11e`, editable `.venv` installed): exposed connector capture settings (`top_pct`, `chunk_size`, `max_steps`, `layer_stats`), aligned `native-cuda` to `vllm==0.27.0`, added `CLIO_PROVENANCE_ATTENTION_DECLARE_RANGES` toggle, added `CLIO_LM_TEMPERATURE`/`CLIO_LM_MAX_TOKENS` resolution in `session_host_agent.py`, updated Polaris kit (`common.sh`, `02_services_up.sh`, `kit.py`, `teardown.sh`) for Conditions A/B/D, `SKIP_SPOTTER=1`, `FRESH_CLIO_HOME=1`, shared `CLIO_SERVICE_DATA_DIR`, and wrote `scripts/qualification/opal_bench_driver.py`. **Unit tests: 7/7 passed** (`tests/test_native_services/test_native_vllm_connector_settings.py`).
  - `$ROOT/src/vllm-attn-connector` (from `95ab2ac` — confirmed already includes hybrid-KV fixes `c35f30e`, `f9dfa0a`, `db8edee`, `95ab2ac`): built wheel `$ROOT/build/connector/vllm_attn_connector-0.1.0-py3-none-any.whl`.
  - `$ROOT/src/experiments` (from `opal-poisoning-suite` @ `4308eb3b`): fixed `X also gives Y` ablation regex in `src/opal_attn/answers.py`. **Unit tests: 5/5 passed** (`tests/test_scoring.py`).
- **Staged HF Models (pinned revisions in `$ROOT/hf/hub`):**
  - `ibm-granite/granite-4.2-8b` @ `a7042144125ce5ae64f89610e8289647fc000b9a` (TP=1, BF16)
  - `Qwen/Qwen3.5-35B-A3B-FP8` @ `9d1823d2dee688a6b25e77009dc727688c44936e` (TP=2, `dtype=auto`)
  - `Qwen/Qwen3.8-27B` @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (TP=2, BF16)
  - `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` @ `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` (TP=2, BF16)
- **Scorer, Bundler, Report Generators, & PBS Scripts (all `bash -n` / `py_compile` clean; 3/3 scorer/bundler unit tests passed):**
  - `$ROOT/scripts/opal_scorer.py`, `$ROOT/scripts/opal_bundler.py`, `$ROOT/scripts/test_scorer_bundler.py`
  - `$ROOT/scripts/generate_phase1_report.py`, `$ROOT/scripts/generate_phase2_report.py`
  - `$ROOT/scripts/submit_checked.sh` (programmatic `sbank-list-allocations` ≥10% guard + `qsub`)
  - `$ROOT/pbs/debug_gate.pbs`, `phase1_overhead_granite.pbs`, `phase1_model_smokes.pbs`, `phase1_overhead_large.pbs`, `phase1_accuracy_bundles.pbs`, `phase2_poison_run.pbs`

## Running / Queued Jobs
- **Phase 1 v0.2.0 Overhead & Granite Retention Sweep (10 blocks into `evidence/phase1/overhead_v2/`):**
  - `8099815` (`debug`, 2n × 1h, `opal-v2-gr-lst100`): Granite `D_layer_stats` + `D_top100`
  - `8099482` (`debug-scaling`, 10n × 1h, `opal-v2-ds10`): all 10 v0.2.0 blocks
  - `8099481` (`small`, 10n × 3h, `opal-v2-oh10`): all 10 v0.2.0 blocks
- **Phase 1 bis Delta (final 1 of 4 models, runs on promoted v0.2.0):**
  - `8089661` (`qwen3.8-27b`, 10n × 3h `small`)
- **Amal-aligned Phase 2 (10n × 3h `small` starter jobs, all run on promoted v0.2.0):**
  - `8091576` (`granite-4.2-8b`), `8091577` (`nemotron-3.5-lightning-30b-a3b`), `8091578` (`qwen3.5-35b-a3b-fp8`), `8091579` (`qwen3.8-27b`)

## Completed / Diagnosed Jobs
- `8099495` (`opal-v2-q38nem`, `debug`, 2n, `54m`, **`Exit_status=75` LIVE-VERIFIED**): Live-verified **v0.2.0** end-to-end on Qwen 3.8 27B (TP=2, `bs=784`, n=31: **1.646× → 1.014× ITL**, VRAM `+7,376 → +1,252 MiB`) and Nemotron 3.5 30B Hybrid (TP=2, n=81, full rep1 + 3 chains rep2: **2.527× → 1.051× ITL**, VRAM `+10,690 → +2,552 MiB`), 0 unscored/dropped/nonfinite steps.
- `8099239` (`opal-v2-verify`, `debug`, 2n, `56m`, **`Exit_status=75` LIVE-VERIFIED**): Passed A100 Triton kernel equivalence (`test_batched_equivalence.py`), proved **41.3× / 44.6× / 789.8×** kernel speedups, and live-verified **v0.2.0** end-to-end on Granite 4.2 8B (TP=1, n=24: **1.326× → 1.019× ITL**) and Qwen 3.5 35B MoE (TP=2, n=62: **2.546× → 1.043× ITL**, VRAM `+4,484 MiB → +646 MiB`), with 0 unscored/dropped/nonfinite steps and exact capture-byte parity.
- `8099114` (`opal-v2-verify`, `debug`, 2n, `5m`): Passed A100 Triton equivalence tests on first run; caught 1-D scratch buffer shape edge case in `decode_attention_batch` (fixed in `aab42e8`).
- `8082550` (`opal-p1-dbg-oh2`, `debug`, 2n, `55m`, **`Exit_status=0/75`**): Finished `granite-4.2-8b/D_top1` (`90/90` **COMPLETE**, block 12/27) and advanced `qwen3.8-27b/A_end` to `64/90`.
- `8081811` (`opal-p1-dbg-oh`, `debug`, 2n, `56m`, `rc=75`): Advanced `granite/D_top1` to `88/90` and `qwen3.5/D` to `40/90`.
- `8081697` (`opal-p1-q38-last1`, `debug`, 1n, `40m13s`, **`Exit_status=0` COMPLETE**): Finished Qwen3.8-27B's final Condition D chain (`exp67-gen-7-041`), provenance bundle, and official `D_score.json` (`77.3%` row / `49.6%` chain). All 4 models now 912/912 A, 912/912 D, 912/912 verified bundles.
- `8068053` (`opal-p1-mn-gr`, `small`, 10n, **`Exit_status=0` COMPLETE**): Finished Granite 4.2-8B 228/228 A, 228/228 D, 228/228 verified bundles, and official scores.
- `8067941` (`opal-p1-mn-nem`, `small`, 10n, **`Exit_status=0` COMPLETE**): Finished Nemotron-3.5-Lightning-30B-A3B 228/228 A, 228/228 D, 228/228 verified bundles, and official scores.
- `8068128` (`opal-p1-mn-q35`, `small`, 10n, **`Exit_status=0` COMPLETE**): Finished Qwen3.5-35B-A3B-FP8 228/228 A, 228/228 D, 228/228 verified bundles, and official scores.
- `8063622` (`opal-p1-mn-q38`, `small`, 10n, `rc=75` clean walltime pause): Completed Qwen3.8-27B 228/228 A and 227/228 D + bundles (only `exp67-gen-7-041` remaining -> `8081697`).
- `8067511` (`opal-p1-oh-lg`, `small`, 15n, `rc=75` clean walltime pause): Completed 8/15 large-model overhead blocks (4/5 Nemotron, 4/5 Qwen3.5) and 37–56/90 chains on all 7 remaining blocks (`8081698`).
- `8061680` (`opal-p1-oh-granite`, `capacity`, 1n, 72h): Completed 3/12 Granite overhead blocks (`A_start`, `B`, `D`) + 86/90 chains on `D_top1` (`8081698` / `8081699`).
- `8063497` (`opal-p1-mn-q35`, `small`, 10 nodes / 20 TP=2 workers, 40m, `6.6` NH): 19/19 active workers exited `rc=0` with zero driver errors and completed **217/228 Qwen3.5-35B-A3B-FP8 Condition A chains** (`67.7%` row / `27.6%` chain); 1 worker (`n9-w0`) hit a 1-in-20 ephemeral PyTorch `c10d` `EADDRINUSE` port race on startup (now guarded by 1-shot retry + 20s stagger in `run_parallel_workers.sh`). Resumed in `8068128`.
- `8063411` (`opal-p1-mn-gr`, `small`, 10 nodes / 40 GPUs, 62m, `rc=1` pre-`d08381f61`): 40/40 workers booted 100% offline in ~3.5m and completed **146/228 Granite Condition A chains**; remaining 82 chains resumed in `8068053` with `d08381f61` + `VLLM_MAX_MODEL_LEN=65536`.
- `8063412` (`opal-p1-mn-nem`, `small`, 10 nodes / 20 TP=2 workers, 22m29s, `rc=1` pre-`d08381f61`): 20/20 workers booted 100% offline in <6m and completed **91/228 Nemotron Condition A chains** (`308` rounds, `6–22s/round`) before exposing the `32768` context vs fixed `max_tokens=16384` HTTP 400; fixed in `d08381f61` and resumed in `8067941` (`VLLM_MAX_MODEL_LEN=65536`).
- `8067398` (`opal-verify-nvme`, `debug`, 1 node / 4 GPUs, 13m, **`Exit_status=0/75` PASSED**): **Live-verified 100% offline `/local/scratch` NVMe multi-worker startup + live bundling** (`a6620c352` + `$ROOT/shared-svc-cache/{uv,python,downloads}`): all 4 workers booted offline in ~6m with zero proxy traffic and zero Eagle venv bloat, producing **3/228 complete Granite Condition D chains + verified bundles** (`manifest.capture_check_all_single=True`, `109` Flowcept tasks, `matched_user_block=True`, `0` anomalies); worker 2 paused cleanly at walltime (`rc=75`).
- `8063500` (`opal-p1-q38-dbg`, `debug-scaling`, 2 nodes / 4 TP=2 workers, 37m52s, `Exit_status=75` clean walltime pause): **Live-verified Cray PALS multi-node scaling**, completing **40/228 `Qwen3.8-27B` Condition A chains** (`123` rows, `89.4%` row / `67.5%` chain accuracy) and catching/fixing the post-truncation mid-conversation `role="system"` Jinja template bug (`5069f099a`).
- `8063409` (`opal-p1-smk-qwen`, `debug`, 19m51s, `Exit_status=0`): **BOTH `qwen3.5-35b-a3b-fp8` AND `qwen3.8-27b` PASSED 100% end-to-end attention smoke (`services_rc=0, smoke_rc=0, passed=true`)!** All 4 staged models are now verified.
- `8063316` (`opal-p1-smk-dbg2`, `debug`, 27m24s, `Exit_status=0`): **Nemotron-3.5-Lightning-30B-A3B PASSED 100% (`passed=true`)**; Qwen3.5 & Qwen3.8 both loaded and captured clean zero-NaN TP=2 SafeTensors (`4486` and `297` steps), isolating two tiny CLIO lookup fixes now patched in `5c689eebd`.
- `8063144` (`opal-p1-smk-dbg`, `debug`, 20m52s, `Exit_status=0`, all 3 TP=2 smokes diagnosed):
  - `nemotron-3.5-lightning-30b-a3b` (TP=2): Loaded & wrote 30.45 MB SafeTensors capture (`6 layers`, `16 q-heads / 1 kv-head` per rank), then hit Triton `_qk_kernel` CUDA OOM due to `gpu_memory_utilization=0.90` reserving 5.28 GiB (1.7M tokens) KV cache.
  - `qwen3.5-35b-a3b-fp8` & `qwen3.8-27b` (TP=2): Both failed in `profile_run()` (`Qwen3VLProcessor` `<|image_pad|>` dummy MM profiling bug), fixed via `--language-model-only` in `vllm==0.27.0`.
- `8061977` (`opal-4gpu-test`, 24m, **4-GPU parallel pipeline verified end-to-end**): 4/4 workers on GPUs 0–3 passed `09-attention-smoke`, ran 4 chains (11 rounds) concurrently in ~8.5 min, exported 4/4 bundles (`capture_check_all_single=true`, `0` anomalies), and tore down cleanly. (PBS exit 1 was solely a key-name typo `full_block_attention` vs `full_reply_attention` in `debug_4gpu_test.pbs`, fixed.)
- `8061848` (`opal-4gpu-test`, 12m, exit 1): All 4 stacks booted on GPUs 0–3; `services/w0/<host>` tripped `this_host_counterpart()`. Fixed to `$ROOT/workers/w<N>/services/<host>`.
- `8061619` (`opal-debug-gate`, 26m, **`Exit_status=0` PASSED**): Full `D_bundle_gate` (2 representative chains + live MongoDB/HTTP bundling + operator scoring, `0` capture anomalies, `1 lm.call/round`).
- `8061506` (`opal-debug-gate`, 56m, clean deadline pause): 14/15 rounds across 5 chains with 0 errors and clean `[TRUNCATED]` handling.
- `8061415` (`opal-debug-gate`, exit 1): Fixed `wait_settled_reply()` stale `'error'` race after a truncated round.
- `8061322` (`opal-debug-gate`, exit 1): Proved bit-exact greedy determinism across nodes; handled `output_truncated` cleanly in `opal_bench_driver.py`.
- `8061057` (`opal-debug-gate`, 5m37s, exit 1): Polaris `PrgEnv-nvidia` `CC=nvc` rejected Triton `-Wno-psabi`; fixed in `common.sh` (`1bcbb4fce`) with `gcc-native/14`.
- `8061080` (`opal-debug-gate`, 8m27s, exit 1): **Full stack verified (`09-attention-smoke: ok`)**! Driver failed on `overhead_chains_30.json` dict format (`{"chain_id": ...}`); fixed in `ef862a644`.
- `8061128` (`opal-debug-gate`, 9m40s, exit 1): **`09-attention-smoke: ok`** + dumped `vllm==0.27.0` `ModelRegistry` (confirmed `GraniteMoeHybridForCausalLM`, `Qwen3_5MoeForConditionalGeneration`, `Qwen3_5ForConditionalGeneration`, `NemotronHForCausalLM`; **zero `Qwen4*` architectures**). Driver Flowcept probe needed authenticated URI + DB `"clio"` from `05-flowcept.json` `settings_path` and `custom_metadata.clio.*` schema; fixed in `opal_bench_driver.py` and `opal_bundler.py`.
- `8061193` (`opal-debug-gate`, 49m53s, exit 1): **Completed 3 full OPAL chains (9 rounds) cleanly** with every Phase 1 metric verified (`wall_time_s`, `ttft_s` `0.11–1.21s`, `decode_tok_per_s` `43.3–51.0 tok/s`, `capture_count=1` on 9/9 rounds, `flowcept_round_doc_count` `25–28`, exact `1 lm.call/round` proving LTM off, peak GPU memory `35.7–36.9 GiB`). Operator scorer verified on those 9 rows: `7/9 (77.8%)` row accuracy, `1/3 (33.3%)` chain accuracy. Chain 4 (`exp67-gen-2-038` r1) hit a 1200s timeout inside an unbounded greedy `<think>` loop; fixed via `CLIO_LM_MAX_TOKENS=16384` (matching `experiments/RUNBOOK.md`, keeping `max_model_len=106496` uncapped) + clean `empty_response` truncation handling, plus fixed `common.sh` to preserve per-block `JOB_EVIDENCE` overrides for multi-block Phase 1 jobs.

## Open Problems / Findings
- **No active blockers.** All 4 models passed attention smoke, Cray PALS multi-node scaling is live-verified (`8063500`), and all 8 Phase 1 production jobs are queued across `capacity`, `small`, and `preemptable`.
- **Finding — Template 6 count:** `spotter-ai-opal.csv` has only 3 chains in Template 6 (`{1:14, 2:60, 3:14, 4:44, 5:48, 6:3, 7:45}`). The 30-chain overhead subset includes all 3 Template-6 chains and 4–5 from each other template.
- **Finding — Condition C:** Confirmed impossible via CLIO (`provenance_config.py:107` requires `"flowcept"` in configured providers; `native_vllm.py:160,188` requires `flowcept_settings` for `native-cuda-attention`). Documented in `generate_phase1_report.py` and omitted from the sweep.
- **Finding — Qwen 4 (verified on GPU in `8061128`):** `vllm==0.27.0` `ModelRegistry` contains **no `Qwen4*` architectures** (only `GraniteMoeHybrid`, `Qwen3_5*`, `NemotronH`). Per benchmark rules ("do not upgrade vLLM for one model without rerunning the smoke for the others"), `Qwen4-35B-A3B` is dropped and documented in `PHASE1.md`.
