# Retrieval Experiments (Phase 4)

Controlled, single-knob experiments on the **105-question dev split** (`93` answerable, `12` unanswerable, `~1.08%` per answerable question) from [evals/questions.jsonl](../evals/questions.jsonl), run against the `11,327`-chunk corpus (`experiments/baseline.toml`, `--release --locked --features embeddings --device cuda`, actual placement `cuda+cpu`).

Speed, RAM/VRAM, and hardware baselines live in [BENCHMARKS.md](BENCHMARKS.md). Immutable JSON records for every run live under `experiments/results/eval/`. The `45`-question `held_out` split stays untouched until the final frozen configuration.

## Baseline (105 dev questions, post-eval-audit)

- **CPU:** [20261225T0431Z-98fb620-dev-150set-cpu.json](../experiments/results/eval/20261225T0431Z-98fb620-dev-150set-cpu.json)
- **CUDA:** [20261225T0431Z-98fb620-dev-150set-cuda.json](../experiments/results/eval/20261225T0431Z-98fb620-dev-150set-cuda.json)

| Mode | Recall@5 | Hit@5 | MRR | nDCG@5 | Duplicate slots |
|---|---:|---:|---:|---:|---:|
| `bm25` | 0.5161 | 0.5376 | 0.4000 | 0.4015 | 0 |
| `vector` | 0.5323 | 0.5484 | 0.4099 | 0.4206 | 0 |
| `hybrid` (`d=50, k=60, w=1:1`) | **0.6183** | **0.6452** | **0.4400** | **0.4611** | 0 |
| `hybrid_packed` (`budget=1024`) | 0.6183 | 0.6452 | 0.4152 | 0.4611 | 0 |

## Sweep 1: Candidate depth, RRF `k`, and fusion weights

**Hypothesis:** Raising candidate depth past `50`, tuning RRF `k`, or tilting weights slightly toward vector search might improve `paraphrase` and `concept` recall without hurting exact-match categories.

**Setup:** Changed one parameter at a time relative to `depth=50, k=60, bm25_weight=1.0, vector_weight=1.0`. All runs used `result_limit=5`, `budget=1024`, and the same corpus/vector snapshot (`device=cuda+cpu`).

| Group | Run ID | Depth | `w` (BM25:Vec) | `k` | R@5 | H@5 | MRR | nDCG@5 | Packed MRR | p50 (ms) | `error_code` R@5 | `concept` R@5 | `identifier` R@5 | `paraphrase` R@5 | `multi_pass.` R@5 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | [p4-base-d50-k60-w1-1](../experiments/results/eval/20261225T0502Z-ee9b32e-p4-base-d50-k60-w1-1.json) | 50 | `1:1` | 60 | **0.6183** | **0.6452** | 0.4400 | 0.4611 | 0.4152 | 2.52 | 1.000 | 0.800 | 0.750 | 0.250 | 0.250 |
| depth | [p4-depth10](../experiments/results/eval/20261225T0502Z-ee9b32e-p4-depth10.json) | 10 | `1:1` | 60 | 0.5914 | 0.6129 | 0.4202 | 0.4430 | 0.3989 | 2.75 | 1.000 | 0.850 | 0.688 | 0.188 | 0.200 |
| depth | [p4-depth100](../experiments/results/eval/20261225T0502Z-ee9b32e-p4-depth100.json) | 100 | `1:1` | 60 | 0.6183 | 0.6452 | 0.4391 | 0.4611 | 0.4152 | 2.73 | 1.000 | 0.800 | 0.750 | 0.250 | 0.250 |
| rrf_k | [p4-k10](../experiments/results/eval/20261225T0502Z-ee9b32e-p4-k10.json) | 50 | `1:1` | 10 | 0.6129 | 0.6344 | 0.4375 | 0.4584 | 0.4127 | 2.60 | 1.000 | 0.850 | 0.750 | 0.250 | 0.200 |
| rrf_k | [p4-k20](../experiments/results/eval/20261225T0502Z-ee9b32e-p4-k20.json) | 50 | `1:1` | 20 | 0.6183 | 0.6452 | 0.4415 | 0.4626 | 0.4172 | 2.56 | 1.000 | 0.800 | 0.750 | 0.250 | 0.250 |
| rrf_k | [p4-k100](../experiments/results/eval/20261225T0502Z-ee9b32e-p4-k100.json) | 50 | `1:1` | 100 | 0.6183 | 0.6452 | 0.4405 | 0.4611 | 0.4152 | 2.56 | 1.000 | 0.800 | 0.750 | 0.250 | 0.250 |
| weights | [p4-w2-1](../experiments/results/eval/20261225T0502Z-ee9b32e-p4-w2-1.json) | 50 | `2:1` | 60 | 0.5645 | 0.5806 | 0.4372 | 0.4386 | 0.4018 | 2.57 | 1.000 | 0.800 | 0.625 | 0.188 | 0.150 |
| weights | [p4-w1p5-1](../experiments/results/eval/20261225T0502Z-ee9b32e-p4-w1p5-1.json) | 50 | `1.5:1` | 60 | 0.5860 | 0.6129 | **0.4485** | 0.4548 | 0.4172 | 2.59 | 1.000 | 0.800 | 0.688 | 0.188 | 0.250 |
| weights | [p4-w1-1p5](../experiments/results/eval/20261225T0502Z-ee9b32e-p4-w1-1p5.json) | 50 | `1:1.5` | 60 | 0.5860 | 0.6129 | 0.4299 | 0.4474 | 0.4059 | 2.65 | **0.333** | 0.900 | 0.813 | 0.250 | 0.250 |
| weights | [p4-w1-2](../experiments/results/eval/20261225T0502Z-ee9b32e-p4-w1-2.json) | 50 | `1:2` | 60 | 0.5860 | 0.6129 | 0.4282 | 0.4468 | 0.4041 | 2.55 | **0.333** | 0.900 | 0.813 | 0.250 | 0.250 |
| weights | [p4-w1-3](../experiments/results/eval/20261225T0502Z-ee9b32e-p4-w1-3.json) | 50 | `1:3` | 60 | 0.6075 | 0.6344 | 0.4480 | **0.4706** | **0.4289** | 2.60 | **0.333** | **0.950** | **0.813** | **0.313** | 0.250 |

### What we learned

1. **Equal weights (`1:1`) sit right on the sharp edge for exact error codes.** Tilting vector weight even to `1:1.5` boosts `concept` (`0.80 -> 0.90-0.95`), `identifier` (`0.75 -> 0.81`), and `paraphrase` (`0.25 -> 0.31` at `1:3`), **but collapses `error_code` Recall@5 from `1.000` to `0.333`.** Because `E0382`-style error codes rely on BM25 rank 1 while vector misses them (`0.111`), any weight `> 1` for vector lets vector-only noise outvote BM25's exact match.
2. **Candidate depth `50` is the plateau.** Depth `10` loses `2.7` points of Recall@5 (`0.618 -> 0.591`), while depth `100` changes nothing except slightly higher latency (`2.73` vs `2.52 ms` p50).
3. **RRF `k` barely matters between `20` and `100`.** `k=20` gained `+0.0015` MRR/nDCG over `k=60` (well within noise), while `k=10` dipped slightly (`R@5 0.613`).

### Decision

Keep the defaults **`candidate_limit = 50`, `rrf_k = 60`, `bm25_weight = 1.0`, `vector_weight = 1.0`**. Next Phase 4 experiments should focus on **what goes into the indexes** rather than fusion math:
1. 4-way context ablation (plain text vs. BM25-only vs. vector-only vs. both) on frozen chunk ranges.
2. Chunk size (`128 / 256 / 512`) and overlap sweeps.
3. Inspecting `paraphrase` (`0.25`) and `multi_passage` (`0.25`) misses alongside manual review of the 150 draft questions.
