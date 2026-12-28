# Benchmarks

The Phase 3 timings below used BGE-small. Current builds use [Qwen3-Embedding-0.6B](SPEC.md#local-inference).

Recorded performance baselines for `hrr`, with immutable machine-readable run records under `experiments/results/bench/` and `experiments/results/eval/`. Heavy raw eval outputs (full candidate lists) and scratch snapshots live in gitignored `.hrr/runs/<run-id>/`.

## Phase 3: CPU vs. CUDA inference baseline

Measured on commit `e65f144` (`--release --locked --features embeddings`) against the real `.hrr` corpus (`11,327` chunks, `2` tenants, `4` sources, snapshot size `19,716,608` bytes / ~18.8 MiB). Exact vector scoring runs on CPU in all modes.

- **Benchmark run record:** [20261225T0422Z-e65f144-p3-query-and-build.json](../experiments/results/bench/20261225T0422Z-e65f144-p3-query-and-build.json)
- **Eval run records (35 dev questions, 50-question draft set `d83b5e2b71c1`):**
  - CPU: [20261225T0422Z-e65f144-dev-baseline-cpu.json](../experiments/results/eval/20261225T0422Z-e65f144-dev-baseline-cpu.json)
  - CUDA: [20261225T0422Z-e65f144-dev-baseline-cuda.json](../experiments/results/eval/20261225T0422Z-e65f144-dev-baseline-cuda.json)

### Hardware and runtime

| Component | Value |
|---|---|
| CPU | 12th Gen Intel Core i7-12650H (10 cores / 16 threads) |
| RAM | 15 GiB |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU (6,144 MiB VRAM, driver `620.85.02`) |
| OS / Kernel | Linux `7.3.10-4-omarchy` |
| Rust | `rustc 1.98.1 (48a229cea 2026-09-01)` |
| ONNX Runtime | `/usr/lib/voxtype/cuda-13/libonnxruntime.so.1.24.4` |
| cuDNN | `libcudnn.so.9` (loaded via `LD_LIBRARY_PATH=/tmp/hrr-cuda-check/runtime/nvidia/cudnn/lib`) |
| Model | `BAAI/bge-small-en-v1.5` (`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`) |

Every CUDA run reported `device = "cuda+cpu"`, meaning ONNX Runtime ran kernels on both CUDA and CPU during the profiled warm-up.

### Cold start and warm single-query latency

3 repeats per device. Each repeat measures encoder startup (including CUDA warm-up) separately, runs 20 warm-up queries, then measures 200 sequential `embed_query` calls. Table shows medians across the 3 repeats (and max peak VRAM).

| Requested | Actual | Startup (ms) | First query (ms) | Mean (ms) | p50 (ms) | p95 (ms) | Peak RSS (MiB) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cpu` | `cpu` | 306.6 | 4.40 | 4.30 | 4.27 | 4.55 | 338.2 | 0 |
| `cuda` | `cuda+cpu` | 526.4 | 2.39 | 1.74 | 1.63 | 1.97 | 880.0 | 390 |

### Full-corpus indexing throughput (`11,327` chunks)

Single build per configuration against `.hrr/corpus.sqlite3`. CPU was measured at batch sizes `1` and `16`; CUDA was swept across `1, 8, 16, 32, 64`.

| Requested | Actual | Batch size | Wall time (s) | Chunks/s | Peak RSS (MiB) | Peak VRAM (MiB) | Snapshot size (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cuda` | `cuda+cpu` | 1 | 44.79 | 252.9 | 879.3 | 388 | 18.80 |
| `cuda` | `cuda+cpu` | 8 | 46.30 | 244.6 | 882.8 | 644 | 18.80 |
| `cuda` | `cuda+cpu` | 16 | 47.80 | 237.0 | 878.7 | 644 | 18.80 |
| `cuda` | `cuda+cpu` | 32 | 50.07 | 226.2 | 878.7 | 1,156 | 18.80 |
| `cuda` | `cuda+cpu` | 64 | 49.28 | 229.8 | 883.4 | 2,188 | 18.80 |
| `cpu` | `cpu` | 1 | 266.29 | 42.5 | 341.0 | 0 | 18.80 |
| `cpu` | `cpu` | 16 | 373.38 | 30.3 | 454.5 | 0 | 18.80 |

### Full-corpus vector drift (`cpu-b16` vs. `cuda-b16`)

Compared row-by-row across all `11,327` `f32[384]` vectors (TF32 disabled):

| Metric | Value |
|---|---:|
| Min cosine | `0.9999999999994194` |
| p01 cosine | `0.9999999999996678` |
| Median cosine | `0.9999999999998082` |
| Mean cosine | `0.9999999999998017` |
| Max abs element diff | `2.98e-7` |

### End-to-end `hrr eval` comparison (3 repeats, 35 dev questions)

Median per-question latencies across 3 repeats of `experiments/baseline.toml` (`cpu-b16` vs. `cuda-b16` snapshots). Retrieval metrics matched identically on both devices (`0/35` candidate-order diffs in `bm25`, `vector`, and `hybrid`).

| Mode | CPU p50 (ms) | CPU p95 (ms) | CUDA p50 (ms) | CUDA p95 (ms) | Recall@5 | Hit@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.32 | 0.55 | 0.22 | 0.38 | 0.597 | 0.613 | 0.501 | 0.501 |
| `vector` | 5.54 | 8.18 | 2.54 | 3.93 | 0.694 | 0.710 | 0.543 | 0.560 |
| `hybrid` | 5.97 | 8.69 | 3.00 | 4.61 | 0.742 | 0.774 | 0.557 | 0.589 |
| `hybrid_packed` | 9.88 | 14.17 | 6.05 | 8.45 | 0.742 | 0.774 | 0.545 | 0.589 |

Note: `bm25` does not use CUDA; the small difference reflects run-to-run host scheduling and cache state.

- End-to-end `eval` wall time: CPU median `1.03 s` (`341.2 MiB` peak RSS), CUDA median `1.10 s` (`879.0 MiB` peak RSS, `390 MiB` max peak VRAM).
- PyTorch reference tests (previous check on commit `e65f144`): cosine agreement `1.000000000` for single passage, padded passage, longer passage, and query on both CPU and CUDA.

## Key takeaways

1. **Batch size 1 won on both devices because batches are not length-sorted.** Mixing short and long passages pads every row in the batch to the longest one, wasting attention compute and inflating VRAM (`388 MiB` at batch 1 vs. `2,188 MiB` at batch 64). Length-bucketing is a clear future optimization before increasing batch size.
2. **CUDA is ~6x-8.3x faster for indexing and ~2.6x faster for warm queries** (`1.63 ms` vs. `4.27 ms` p50), at the cost of **~1.7x slower cold start** (`526 ms` vs. `307 ms`), **~2.6x more RAM** (`880 MiB` vs. `338 MiB`), and **`388-2,188 MiB` VRAM**.
3. **Numerical agreement is effectively exact** with TF32 disabled (`min cosine 0.9999999999994194`, `0/35` ranking diffs).
4. **The Phase 3 hardware table above is historical** (35-question dev subset of the original 50-question draft set, `256`-token chunks). For the audited 150-question `human_verified` results at the `512`-token default and Phase 4 retrieval quality sweeps, see [EXPERIMENTS.md](EXPERIMENTS.md).
