# Retrieval Experiments (Phase 4)

The original BGE-small sweeps below predate the [Qwen3 comparison](#embedding-model-comparison). The RRF default is evaluated in [Sweep 10](#sweep-10-rrf-weights-with-nemotron-reranking).

> **Sweep 8 baseline scores before reranking (`human_verified`, 150 questions):** `max_tokens=512`, `overlap=0`, heading context in both BM25 and vectors (`keyword_context=true`), `d=50`, `fusion=minmax`, `alpha=0.5`, `budget=2048` (`corpus_fingerprint=95d1aaaeafdb`, `questions_blake3=82cf9b5a2ad8`, CPU).
> - **`dev` (105, `hybrid` raw):** R@5 **`0.7043`**, Hit@5 **`0.7527`**, MRR **`0.5568`**, nDCG@5 **`0.5813`** (0 lost / 0 gained packed)
> - **`held_out` (45, `hybrid` raw):** R@5 **`0.7051`**, Hit@5 **`0.7436`**, MRR **`0.5151`**, nDCG@5 **`0.5664`** (0 lost / 0 gained packed)
>
> See [Sweep 8: Min-max convex fusion vs. RRF](#sweep-8-min-max-convex-fusion-vs-rrf) for full tables. Earlier sweeps below document the tuning path on previous labels and defaults.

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
3. Inspecting `paraphrase` (`0.25`) and `multi_passage` (`0.25`) misses alongside manual review of the 150 draft questions (completed during Phase 2 closure; see the re-measurement section below).

## Sweep 2: 4-way context ablation (frozen chunk ranges)

**Hypothesis:** Adding title/heading `context_prefix` helps both BM25 and vector retrieval.

**Setup:** Copied `.hrr/corpus.sqlite3` into `.hrr/runs/phase4-ctx/plain/` and ran `UPDATE chunks SET context_prefix = ''` so all `11,327` chunks kept identical byte ranges, revisions, and original text. Built a plain BM25 index (`0.16 s`) and a plain CUDA vector snapshot (`41.69 s`, batch size `1`), then evaluated all 4 combinations with `depth=50, k=60, w=1:1, budget=1024` (leaving `.hrr/` and production code untouched).

| Context | Run ID | BM25 R@5 | Vector R@5 | Hybrid R@5 | Hybrid H@5 | Hybrid MRR | Hybrid nDCG@5 | Packed R@5 | Packed MRR | `lost` | `error_code` | `concept` | `identifier` | `paraphrase` | `multi_pass.` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` (plain both) | [p4-ctx-none](../experiments/results/eval/20261225T0507Z-60c9c24-p4-ctx-none.json) | 0.4892 | 0.4892 | 0.6129 | 0.6344 | 0.4447 | 0.4627 | 0.6022 | 0.4215 | 1 | 1.000 | 0.800 | 0.688 | 0.250 | 0.300 |
| `bm25_only` | [p4-ctx-bm25-only](../experiments/results/eval/20261225T0507Z-60c9c24-p4-ctx-bm25-only.json) | **0.5161** | 0.4892 | 0.6237 | 0.6559 | 0.4486 | 0.4678 | 0.6022 | 0.4229 | 2 | 1.000 | 0.850 | 0.688 | 0.250 | 0.300 |
| **`vector_only`** | [p4-ctx-vector-only](../experiments/results/eval/20261225T0507Z-60c9c24-p4-ctx-vector-only.json) | 0.4892 | **0.5323** | **0.6667** | **0.6882** | **0.4746** | **0.5026** | **0.6613** | **0.4566** | 1 | **1.000** | **0.850** | **0.750** | **0.375** | **0.300** |
| `both` (default) | [p4-ctx-both](../experiments/results/eval/20261225T0507Z-60c9c24-p4-ctx-both.json) | **0.5161** | **0.5323** | 0.6183 | 0.6452 | 0.4400 | 0.4611 | 0.6183 | 0.4152 | 0 | **1.000** | 0.800 | **0.750** | 0.250 | 0.250 |

### Per-question wins/losses (`vector_only` vs. `both`, Hybrid Recall@5)

- **7 wins, 2 losses, 84 ties** across 93 answerable dev questions.
- **Wins:** `dev-19` (`paraphrase`, `0->1`), `dev-31` (`multi_passage`, `0.5->1`), `dev-57` (`concept`, `0->1`), `dev-68` (`paraphrase`, `0->1`), `dev-69` (`paraphrase`, `0->1`), `dev-91` (`procedure`, `0->1`), `dev-96` (`multi_passage`, `0->0.5`).
- **Losses:** `dev-72` (`paraphrase`, `1->0`), `dev-94` (`multi_passage`, `0.5->0`).

### What we learned

1. **Heading context helped each method *individually* (`bm25`: `0.489 -> 0.516`, `vector`: `0.489 -> 0.532`), yet `vector_only` won *hybrid* by `+4.84` points R@5 (`0.618 -> 0.667`).**
2. **Why:** In BM25, repeating the same title/heading prefix across every chunk in a chapter makes all chunks in that chapter match heading terms together, crowding out exact body matches and hurting diversity in RRF fusion. Leaving BM25 body-only keeps BM25 sharper and more complementary to BGE (which *does* benefit from heading context: `concept 0.75 -> 0.95`).
3. **Every category tied or improved** under `vector_only` hybrid (`error_code` held `1.000`, `identifier` held `0.750`, `paraphrase` jumped `+12.5` pts from `0.250 -> 0.375`, `concept` rose `0.800 -> 0.850`, `multi_passage` rose `0.250 -> 0.300`).

### Candidate decision

**Strong candidate to adopt** (`vector_only` context) after verifying it alongside the remaining Phase 4 experiments (chunk sizes `128 / 256 / 512`, overlap) and confirming on the `45`-question `held_out` split once frozen. Note: implementing `vector_only` as a real config option requires separating BM25 and vector context flags in the index builders and updating corpus/index fingerprints (not yet changed in production code).

## Sweep 3: Chunk size (`128 / 256 / 512` tokens)

**Hypothesis:** Smaller chunks (`128`) improve precision on targeted lookups while larger chunks (`512`) preserve fuller explanations and context at the risk of exceeding the `1,024`-token packing budget.

**Setup:** Added `--max-tokens` (`16..=512`, default `256`) to `hrr ingest`. Re-ingested all 5 sources into separate temp data dirs under `.hrr/runs/phase4-chunks/` with default `both` context, built fresh BM25 and CUDA (`b1`) vector snapshots, and evaluated the 105-question dev split with `depth=50, k=60, w=1:1, budget=1024`.

| Max tokens | Run ID | Chunks | Ingest (s) | Vec build (s) | Vec size (MiB) | BM25 R@5 | Vector R@5 | Hybrid R@5 | Hybrid MRR | Hybrid nDCG@5 (`excl`) | Packed R@5 | Packed MRR | `lost` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | [p4-chunk-128](../experiments/results/eval/20261225T0512Z-e251035-p4-chunk-128.json) | 21,189 | 9.07 | 60.92 | 35.18 | 0.1237 | 0.1183 | 0.1720 | 0.1135 | 0.4383 (`66`) | 0.1720 | 0.1088 | 0 |
| 256 (base) | [p4-ctx-both](../experiments/results/eval/20261225T0507Z-60c9c24-p4-ctx-both.json) | 11,327 | — | 44.79 | 18.80 | 0.5161 | 0.5323 | 0.6183 | 0.4400 | 0.4611 (`0`) | 0.6183 | 0.4152 | 0 |
| **512** | [p4-chunk-512](../experiments/results/eval/20261225T0512Z-e251035-p4-chunk-512.json) | **8,000** | 8.03 | **43.63** | **13.29** | **0.5484** | **0.6022** | **0.6720** | **0.5097** | **0.5314** (`0`) | **0.6344** | **0.4780** | 5 |

*Baseline `256` vector build time (`44.79 s`) and size (`18.80 MiB`) come from the Phase 3 benchmark ([BENCHMARKS.md](BENCHMARKS.md)).*

### Category Recall@5 (raw `hybrid`)

| Category | `128` | `256` | `512` |
|---|---:|---:|---:|
| `error_code` (9) | 0.556 | **1.000** | **1.000** |
| `concept` (20) | 0.300 | 0.800 | **0.900** |
| `identifier` (16) | 0.063 | 0.750 | **0.813** |
| `comparison` (11) | 0.000 | **0.636** | **0.636** |
| `procedure` (11) | 0.273 | 0.636 | **0.727** |
| `paraphrase` (16) | 0.000 | 0.250 | **0.313** |
| `multi_passage` (10) | 0.100 | **0.250** | **0.250** |

### What we learned

1. **`128` tokens broke full-span containment.** Because 66 of 93 answerable questions have labeled spans longer than a `128`-token chunk (~96 body tokens after context), `nDCG@5` excluded 66 questions (`ndcg_excl=66`) and strict full-span `Recall@5` collapsed to `0.172` while nearly doubling chunks (`21,189`) and snapshot size (`35.18 MiB`).
2. **`512` tokens beat `256` on every single metric and category** (`+5.4` pts raw `R@5`, `+7.0` pts `MRR`, `+7.0` pts `nDCG@5`) while shrinking the vector index by 29% (`13.29 MiB` vs `18.80 MiB`).
3. **Important packing tradeoff:** under `budget=1024`, `512`-token chunks cannot all fit in the top 5, so packing skipped **5 covered spans** (`lost=5`), pulling `packed R@5` down from `0.6720 -> 0.6344` (still beating `256`'s `0.6183`, with `packed MRR` `+6.3` pts higher).
4. **Label caveat:** the 150-question evidence spans in Sweeps 1-7 were drafted against `256`-token chunks, which inherently penalizes `128` for splitting spans. (44 broken spans were subsequently fixed and marked `human_verified`; see the re-measurement section below.)

### Next experiment to combine the two big wins

Test **`512`-token chunks + `vector_only` context** (the two strongest discoveries so far, both `+5` pts individually!) and compare `budget = 1024` vs `2048` before running the final frozen `45`-question `held_out` evaluation.

## Sweep 4: Combined `512`-token chunks + `vector_only` context (`budget = 1024 / 2048`)

**Hypothesis:** Combining `512`-token chunks (Sweep 3) with `vector_only` context (Sweep 2) stacks the gains, and raising the packing budget to `2,048` eliminates the `512`-token packing losses.

**Setup:** Re-ingested all 5 sources with `--max-tokens 512` (`8,000` chunks) into `.hrr/runs/phase4-combo/ctx/`, built its CUDA vector snapshot (`43.31 s`), copied `corpus.sqlite3` into `plain/` with `context_prefix = ''`, and evaluated all 4 combinations with `depth=50, k=60, w=1:1`.

| Config | Run ID | Budget | Raw R@5 | Raw H@5 | Raw MRR | Raw nDCG@5 | Packed R@5 | Packed MRR | `lost` / `gain` | `error_code` | `concept` | `identifier` | `paraphrase` | `multi_pass.` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `256` + `both` (orig base) | [p4-ctx-both](../experiments/results/eval/20261225T0507Z-60c9c24-p4-ctx-both.json) | 1024 | 0.6183 | 0.6452 | 0.4400 | 0.4611 | 0.6183 | 0.4152 | `0 / 0` | 1.000 | 0.800 | 0.750 | 0.250 | 0.250 |
| `512` + `both` | [p4-512-both-b1024](../experiments/results/eval/20261225T0518Z-ca57ab5-p4-512-both-b1024.json) | 1024 | 0.6720 | 0.6882 | **0.5097** | 0.5314 | 0.6344 | 0.4780 | `5 / 0` | 1.000 | 0.900 | 0.813 | 0.313 | 0.250 |
| `512` + `both` | [p4-512-both-b2048](../experiments/results/eval/20261225T0518Z-ca57ab5-p4-512-both-b2048.json) | 2048 | 0.6720 | 0.6882 | **0.5097** | 0.5314 | 0.6720 | 0.4882 | `0 / 0` | 1.000 | 0.900 | 0.813 | 0.313 | 0.250 |
| `512` + `vector_only` | [p4-512-veconly-b1024](../experiments/results/eval/20261225T0518Z-ca57ab5-p4-512-veconly-b1024.json) | 1024 | **0.7258** | **0.7419** | 0.5031 | **0.5467** | 0.6667 | 0.4758 | `8 / 1` | **1.000** | **0.900** | **0.875** | **0.500** | **0.350** |
| **`512` + `vector_only`** | [p4-512-veconly-b2048](../experiments/results/eval/20261225T0518Z-ca57ab5-p4-512-veconly-b2048.json) | 2048 | **0.7258** | **0.7419** | 0.5031 | **0.5467** | **0.7258** | **0.4903** | **`0 / 0`** | **1.000** | **0.900** | **0.875** | **0.500** | **0.350** |

### What we learned

1. **The two wins stacked almost additively:** `256 + both` (`0.6183`) -> `512 + both` (`0.6720`, `+5.4`) -> `512 + vector_only` (`0.7258`, **`+10.75` pts total Recall@5**, `+9.67` pts Hit@5, `+8.56` pts nDCG@5!).
2. **`paraphrase` doubled** (`0.250 -> 0.500`), `identifier` jumped to `0.875`, `multi_passage` rose to `0.350`, `concept` hit `0.900`, and `error_code` stayed `1.000`.
3. **Packing budget matters at `512`:** at `budget = 1024`, `512 + vector_only` lost `8` spans (`gained 1`), reducing `packed R@5` to `0.6667` (still `+4.84` pts over the original baseline). At `budget = 2048`, **zero spans were lost** (`packed R@5 = 0.7258`, `packed MRR = 0.4903`).
4. **Next step before adopting:** wire a clean `vector_only` context option into the production index builders (updating corpus/index fingerprints), freeze **`max_tokens=512, vector_only, budget=2048, depth=50, k=60, w=1:1`**, and run the untouched **`45`-question `held_out` split** once to confirm the gain generalizes.

## Sweep 5: Unanswerable rejection thresholds and miss audit

**Hypothesis:** A score cutoff on raw vector cosine similarity, BM25, or hybrid RRF can reject unanswerable questions without hurting answerable recall.

**Setup:** Analyzed saved per-question `top_score` distributions from [p4-512-veconly-b2048](../experiments/results/eval/20261225T0518Z-ca57ab5-p4-512-veconly-b2048.json) (`93` answerable vs. `12` unanswerable dev questions). Record saved to [p4-rejection-thresholds](../experiments/results/eval/20261225T0529Z-1f323d4-p4-rejection-thresholds.json).

| Signal | Answerable range (min / med / max) | Unanswerable range (min / med / max) | Sample operating point | Unanswerable rejected | Answerable kept |
|---|---|---|---|---:|---:|
| `bm25` | `6.43 / 21.36 / 39.60` | `9.23 / 12.59 / 24.07` | `score >= 15.0` | `10 / 12` (83.3%) | `78 / 93` (83.9%) |
| `vector` (cosine) | `0.590 / 0.827 / 0.921` | `0.628 / 0.692 / 0.804` | `score >= 0.72` | `7 / 12` (58.3%) | `82 / 93` (88.2%) |
| `hybrid` (RRF) | `0.0164 / 0.0323 / 0.0328` | `0.0164 / 0.0275 / 0.0328` | `score >= 0.028` | `7 / 12` (58.3%) | `80 / 93` (86.0%) |

### What we learned

1. **Do not reject using RRF score.** Because RRF discards raw similarity magnitude, in-domain wrong-workspace questions (`dev-105`, `dev-34`, `dev-101`, `dev-104`) can still hit rank 1 in both lists and tie the theoretical maximum (`0.0328`).
2. **Vector cosine separates off-topic queries (`Terraform`, `React`: `0.63-0.69`),** rejecting `7/12` unanswerable questions at `0.72` while keeping `88.2%` of answerable questions (`Recall@5 0.6022 -> 0.5806` for vector alone). The 4 questions slipping past `0.72` are all in-domain Rust questions asked in the *wrong* workspace (`0.74-0.80`).
3. **Remaining `27 / 93` hybrid misses** break down as `multi_passage` (8), `paraphrase` (8), `comparison` (4), `procedure` (3), `concept` (2), `identifier` (2).
   - `7 / 27` missed evidence spans contain `<!-- ... -->` HTML comments.
   - `3 / 27` contain `r[...]` Rust Reference rule markers.
   - Several (`dev-02`, `dev-41`, `dev-64`, `dev-67`, `dev-69`, `dev-71`) already hit the **exact right file** in the top 3 on a different chunk.
   - `dev-75` pulled `cargo-book/CHANGELOG.md` twice into the top 3 ahead of `guide/build-performance.md`.

### Decision

Do **not** enable a hard RRF rejection cutoff. Keep `vector` cosine thresholding optional for later downstream callers. Next tests to run one by one:
1. **HTML comment stripping** inside index text on frozen `512 + vector_only` chunks.
2. **Chunk overlap** (`~64` tokens on `512`-token chunks) to see if boundary hits help `multi_passage` and same-file misses.

## Sweep 6: HTML comment stripping (frozen `512`-token chunks)

**Hypothesis:** Blanketing embedded `<!-- ... -->` HTML comments (`7 / 27` missed evidence spans contained them) removes indexing noise and improves BM25/vector ranking.

**Setup:** Re-ingested `512`-token corpus (`8,000` chunks), replaced all bytes inside `1,089` HTML comments across `214` documents with spaces (preserving newlines and exact byte lengths so `[start_byte, end_byte)` stayed frozen), rebuilt the CUDA vector snapshot (`42.87 s`), and evaluated both `512 + vector_only` and `512 + both` at `budget=2048, depth=50, k=60, w=1:1`.

| Config | Run ID | BM25 R@5 | Vector R@5 | Hybrid R@5 | Hybrid H@5 | Hybrid MRR | Hybrid nDCG@5 |
|---|---|---:|---:|---:|---:|---:|---:|
| `512 + vector_only` (raw) | [p4-512-veconly-b2048](../experiments/results/eval/20261225T0518Z-ca57ab5-p4-512-veconly-b2048.json) | 0.5430 | 0.6022 | **0.7258** | **0.7419** | **0.5031** | **0.5467** |
| `512 + vector_only` (no HTML) | [p4-512-veconly-nohtml](../experiments/results/eval/20261225T0533Z-68f5da4-p4-512-veconly-nohtml.json) | 0.5430 | **0.6129** | **0.7258** | **0.7419** | 0.5016 | 0.5457 |
| `512 + both` (raw) | [p4-512-both-b2048](../experiments/results/eval/20261225T0518Z-ca57ab5-p4-512-both-b2048.json) | 0.5484 | 0.6022 | **0.6720** | **0.6882** | **0.5097** | **0.5314** |
| `512 + both` (no HTML) | [p4-512-both-nohtml](../experiments/results/eval/20261225T0533Z-68f5da4-p4-512-both-nohtml.json) | 0.5484 | **0.6129** | **0.6720** | **0.6882** | 0.5095 | **0.5314** |

### Decision

**Skip HTML-comment stripping.** Even after removing `1,089` comments across `214` documents, BM25 and hybrid had **0 wins and 0 losses** (vector alone flipped 1 question, `dev-79`: `0.6022 -> 0.6129`), and hybrid MRR/nDCG shifted by `< 0.002`. Not worth adding stripping complexity (revisit only if a future corpus has heavy HTML comment spam).

## Sweep 7: Chunk overlap (`overlap = 0` vs `64` on `512`-token chunks)

**Hypothesis:** Repeating up to `64` trailing prose tokens from the previous chunk inside the same section prevents boundary misses and helps `multi_passage` and same-file lookups.

**Setup:** Added opt-in `--overlap-tokens` (`default = 0`, preserving the default `config_hash` when `0`) to `Chunker` and `hrr ingest`. Re-ingested all 5 sources with `--max-tokens 512 --overlap-tokens 64` (`8,000` chunks, **`4,059` overlapped pairs**, `15.06 s` ingest vs `8.03 s` at `0`), rebuilt the CUDA vector snapshot (`48.75 s` vs `43.31 s`), and evaluated both `vector_only` heading context and `both` at `budget=2048, depth=50, k=60, w=1:1`.

| Config | Overlap | Run ID | BM25 R@5 | Vector R@5 | Hybrid R@5 | Hybrid H@5 | Hybrid MRR | Hybrid nDCG@5 | `paraphrase` | `multi_pass.` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`512 + vector_only` ctx** | **0** | [p4-512-veconly-b2048](../experiments/results/eval/20261225T0518Z-ca57ab5-p4-512-veconly-b2048.json) | **0.5430** | **0.6022** | **0.7258** | **0.7419** | 0.5031 | **0.5467** | **0.500** | **0.350** |
| `512 + vector_only` ctx | 64 | [p4-512-ov64-veconly](../experiments/results/eval/20261225T0540Z-fc4cdd4-p4-512-ov64-veconly.json) | **0.5430** | 0.5699 | 0.6720 | 0.6882 | **0.5073** | 0.5321 | 0.438 | 0.250 |
| **`512 + both` ctx** | **0** | [p4-512-both-b2048](../experiments/results/eval/20261225T0518Z-ca57ab5-p4-512-both-b2048.json) | **0.5484** | **0.6022** | **0.6720** | **0.6882** | **0.5097** | **0.5314** | 0.313 | **0.250** |
| `512 + both` ctx | 64 | [p4-512-ov64-both](../experiments/results/eval/20261225T0540Z-fc4cdd4-p4-512-ov64-both.json) | 0.5376 | 0.5699 | 0.6559 | 0.6774 | 0.4871 | 0.5094 | 0.313 | 0.200 |

### Decision

**Keep `overlap_tokens = 0`.** Extending `4,059` consecutive chunks by up to `64` tokens slowed ingest (`8.0 -> 15.1 s`) and vector builds (`43.3 -> 48.8 s`), hurt standalone vector recall (`0.602 -> 0.570`), and dropped `512 + vector_only` hybrid Recall@5 by **`5.4` points** (`0.726 -> 0.672`), especially `multi_passage` (`0.35 -> 0.25`) and `paraphrase` (`0.50 -> 0.44`). Repeating tail text blurs adjacent chunk boundaries and lets neighboring slices crowd each other out.

## Summary of frozen candidate configuration for production + `held_out`

- `max_tokens = 512`, `overlap_tokens = 0`
- Heading context: **vector only** (implemented via `hrr ingest --no-keyword-context`, keeping `Title > Heading` in SQLite for BGE embeddings while indexing body text only in BM25; bound per `data_dir` in `corpus_settings`)
- `candidate_limit = 50`, `rrf_k = 60`, `bm25_weight = 1.0`, `vector_weight = 1.0`, `budget = 1024` and `2048` both checked on `held_out`
- Keep raw HTML comments (no stripping), no hard RRF rejection cutoff
- **Dev score:** Recall@5 **`0.7258`** (`+10.75` pts vs original `0.6183`), Hit@5 **`0.7419`**, MRR **`0.5031`** (`0.4903` packed), nDCG@5 **`0.5467`**, `0` lost spans at `b=2048`, `-29%` vector snapshot size (`13.29 MiB` vs `18.80 MiB`).

## Final 3-way `held_out` check (`45` unseen questions, `39` answerable, `6` unanswerable)

Run **once** after freezing all parameters, using the real production `--max-tokens 512 --no-keyword-context` flags (`7.92 s` ingest, `44.28 s` CUDA vector build, `device=cuda+cpu`).

| Config | Run ID | BM25 R@5 | Vector R@5 | Raw Hybrid R@5 | Raw Hybrid H@5 | Raw MRR | Raw nDCG@5 | Packed R@5 | Packed MRR | `lost / gain` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Default (`256 + both`, `b=1024`) | [heldout-default-256-both-b1024](../experiments/results/eval/20261225T0546Z-8f7177c-heldout-default-256-both-b1024.json) | 0.3974 | 0.3462 | 0.4744 | 0.4872 | 0.3583 | 0.3583 | 0.4744 | 0.3286 | `0 / 0` |
| Winner (`512 + no-kw-ctx`, `b=1024`) | [heldout-winner-512-nokwctx-b1024](../experiments/results/eval/20261225T0546Z-8f7177c-heldout-winner-512-nokwctx-b1024.json) | **0.5000** | **0.3974** | **0.5385** | **0.5641** | **0.3856** | **0.3962** | **0.5385** | **0.3611** | `1 / 1` |
| Winner + budget (`512 + no-kw-ctx`, `b=2048`) | [heldout-winner-512-nokwctx-b2048](../experiments/results/eval/20261225T0546Z-8f7177c-heldout-winner-512-nokwctx-b2048.json) | **0.5000** | **0.3974** | **0.5385** | **0.5641** | **0.3856** | **0.3962** | **0.5385** | 0.3598 | **`0 / 0`** |

### Honest takeaway

- **The gain genuinely generalized to unseen documents:** every single metric improved over the default (`+10.3` pts BM25 R@5, `+5.1` pts Vector R@5, **`+6.4` pts Hybrid R@5**, **`+7.7` pts Hybrid H@5**, `+2.7` pts MRR, `+3.8` pts nDCG@5, `+3.3` pts packed MRR).
- **Realism check (`dev` vs `held_out`):** roughly 60% of the `dev` R@5 gain (`+6.4` of `+10.8` pts) held up on harder unseen `held_out` documents (`0.474 -> 0.539` vs `0.618 -> 0.726`).
- **Budget `1024` vs `2048` on `held_out`:** both tied at `packed R@5 = 0.5385` and `H@5 = 0.5641`; `b=2048` eliminated all packing skips (`lost=0`, vs `lost=1 / gained=1` at `b=1024`).
- **Note:** `heldout-default-256-both-b1024` was captured right before removing the legacy `kw-ctx=1|` fingerprint prefix in `src/corpus/read.rs`; retrieval behavior and scores are identical.

## Re-measurement on `human_verified` labels (`512` tokens, vector-only heading context, `budget=2048`)

After auditing all 150 draft questions (`llm_draft_verified_offsets` -> `human_verified`, `questions_blake3 = b04eed83594a`), fixing all 44 broken spans (wrong topic, missing answer, truncated fence, mismatched file, or oversized span), and rebuilding `.hrr` at the `512`-token default (`8,000` chunks, `corpus_fingerprint = 058cc76f214f`, `device=cuda+cpu`), both splits were re-evaluated with the frozen configuration.

*Note: because `held_out` labels were corrected after the original Phase 4 run above, these `held_out` numbers are a re-measurement on corrected ground truth, not a fresh untouched split.*

| Split | Mode | Run ID | R@5 | Hit@5 | MRR | nDCG@5 | nDCG excl. | p50 / p95 (ms) | `lost / gain` |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `dev` (105) | `bm25` | [verified-512-nokwctx-dev-b2048](../experiments/results/eval/20261225T0652Z-0ff50c6-verified-512-nokwctx-dev-b2048.json) | 0.5538 | 0.5806 | 0.4424 | 0.4712 | 5 | 0.19 / 0.30 | - |
| `dev` (105) | `vector` | [verified-512-nokwctx-dev-b2048](../experiments/results/eval/20261225T0652Z-0ff50c6-verified-512-nokwctx-dev-b2048.json) | 0.6129 | 0.6344 | 0.4723 | 0.5201 | 5 | 2.39 / 3.34 | - |
| `dev` (105) | **`hybrid` (raw)** | [verified-512-nokwctx-dev-b2048](../experiments/results/eval/20261225T0652Z-0ff50c6-verified-512-nokwctx-dev-b2048.json) | **0.7151** | **0.7527** | **0.5250** | **0.5934** | 5 | 2.65 / 3.52 | `0 / 0` |
| `dev` (105) | `hybrid_packed` | [verified-512-nokwctx-dev-b2048](../experiments/results/eval/20261225T0652Z-0ff50c6-verified-512-nokwctx-dev-b2048.json) | 0.7151 | 0.7527 | 0.5154 | 0.5934 | 5 | - | `0 / 0` |
| `held_out` (45) | `bm25` | [verified-512-nokwctx-heldout-b2048](../experiments/results/eval/20261225T0652Z-0ff50c6-verified-512-nokwctx-heldout-b2048.json) | 0.6026 | 0.6410 | 0.4365 | 0.4858 | 3 | 0.21 / 0.32 | - |
| `held_out` (45) | `vector` | [verified-512-nokwctx-heldout-b2048](../experiments/results/eval/20261225T0652Z-0ff50c6-verified-512-nokwctx-heldout-b2048.json) | 0.5128 | 0.5641 | 0.3902 | 0.4265 | 3 | 2.19 / 3.21 | - |
| `held_out` (45) | **`hybrid` (raw)** | [verified-512-nokwctx-heldout-b2048](../experiments/results/eval/20261225T0652Z-0ff50c6-verified-512-nokwctx-heldout-b2048.json) | **0.7051** | **0.7436** | **0.4969** | **0.5769** | 3 | 2.55 / 3.93 | `0 / 0` |
| `held_out` (45) | `hybrid_packed` | [verified-512-nokwctx-heldout-b2048](../experiments/results/eval/20261225T0652Z-0ff50c6-verified-512-nokwctx-heldout-b2048.json) | 0.7051 | 0.7436 | 0.4816 | 0.5769 | 3 | - | `0 / 0` |

### Key deltas vs draft-label `512` runs

- **`held_out` Hybrid jumped sharply:** R@5 `0.5385 -> 0.7051` (**`+16.7` pts**), Hit@5 `0.5641 -> 0.7436` (**`+18.0` pts**), MRR `0.3856 -> 0.4969` (**`+11.1` pts**), nDCG@5 `0.3962 -> 0.5769` (**`+18.1` pts**). BM25 and Vector also climbed `+10.3` and `+11.5` pts R@5.
- **`dev` and `held_out` now align:** Hybrid R@5 gap shrank from `18.7` pts (`0.7258` vs `0.5385`) to **`1.0` pt** (`0.7151` vs `0.7051`).
- **`nDCG@5` boundary exclusions:** `5` `dev` items (`dev-07, 09, 21, 45, 75`) and `3` `held_out` items (`hold-19, 26, 31`) cross a `512`-token chunk boundary, so `nDCG@5` excludes them (`Recall@5`, `Hit@5`, and `MRR` have zero exclusions).
- **Packing:** zero spans lost or gained at `budget=2048` on both splits.

## Sweep 8: Min-max convex fusion vs. RRF

Evaluated on the latest `kwctx-true-512` corpus (`max_tokens=512`, `keyword_context=true`, `8,000` chunks, `corpus_fingerprint=95d1aaaeafdb`) and `evals/questions.jsonl` (`questions_blake3=82cf9b5a2ad8`, after `882f46b` and `3a964f0` whitespace-gap bridging), `budget=2048`, `device=cpu`.

| Split | Method | Run ID | R@5 | Hit@5 | MRR | nDCG@5 | Packed MRR | `error_code` | `concept` | `paraphrase` | `multi_pass.` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev` (105) | `rrf` (`k=60, w=1:1`) | [p4-kwctx1-rrf-dev-b2048](../experiments/results/eval/20261226T0908Z-56d0dad-p4-kwctx1-rrf-dev-b2048.json) | 0.6989 | 0.7419 | 0.5475 | **0.5818** | 0.5287 | **0.889** | 0.925 | 0.188 | **0.350** |
| `dev` (105) | **`minmax` (`alpha=0.5`)** | [p4-kwctx1-minmax-a05-dev-b2048](../experiments/results/eval/20261226T0908Z-56d0dad-p4-kwctx1-minmax-a05-dev-b2048.json) | **0.7043** | **0.7527** | **0.5568** | 0.5813 | **0.5416** | 0.667 | **0.975** | **0.281** | **0.350** |
| `held_out` (45) | `rrf` (`k=60, w=1:1`) | [p4-kwctx1-rrf-heldout-b2048](../experiments/results/eval/20261226T0908Z-56d0dad-p4-kwctx1-rrf-heldout-b2048.json) | 0.6795 | 0.7179 | **0.5170** | 0.5649 | **0.4893** | **0.750** | **0.688** | **0.500** | **0.250** |
| `held_out` (45) | **`minmax` (`alpha=0.5`)** | [p4-kwctx1-minmax-a05-heldout-b2048](../experiments/results/eval/20261226T0908Z-56d0dad-p4-kwctx1-minmax-a05-heldout-b2048.json) | **0.7051** | **0.7436** | 0.5151 | **0.5664** | 0.4880 | **0.750** | **0.688** | **0.500** | **0.250** |

### What we learned

- **Adopted `--fusion minmax --alpha 0.5` as default** (keeping `--fusion rrf` available).
- On `dev` (sweep `alpha` from `0.1` to `0.9`), `alpha=0.5` peaked cleanly: **5 wins, 4 losses** vs. RRF (`+0.5` R@5, `+1.1` Hit@5, `+0.9` MRR, `+1.3` packed MRR). The 2 `error_code` losses (`dev-49`, `dev-50`) are BM25 rank-2 hits absent from vector top 50, where noisy rank-1 vector hits pushed them down under min-max normalization.
- On `held_out`, `minmax (alpha=0.5)` had **1 win (`hold-11`, `procedure`: `0.0 -> 1.0`), 0 losses**, tying RRF on every other category including `error_code` (`0.750`), with `0` spans lost or gained after packing.

## Sweep 9. Nemotron reranking

On the same Sweep 8 corpus and questions, reran the 105 dev queries with CUDA, depth 50 per retriever, five results and a 2,048-token budget. The baseline scores matched Sweep 8. No held-out questions were used. Recall and Hit use 93 answerable questions. All rows retained the same evidence before and after packing.

| Fusion | Rerank depth | Recall@5 | Hit@5 | Raw MRR | nDCG@5 | Packed MRR | Packed p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Min-max (α = 0.5) | Off | 0.7043 | 0.7527 | 0.5568 | 0.5813 | 0.5416 | 7 / 10 |
| Min-max | 10 | 0.7366 | 0.7742 | 0.6416 | 0.6638 | 0.6292 | 637 / 779 |
| Min-max | 20 | 0.7634 | 0.7957 | 0.6372 | 0.6630 | 0.6262 | 1,186 / 1,509 |
| Min-max | 50 | 0.7849 | 0.8280 | 0.6309 | 0.6567 | 0.6217 | 2,841 / 3,433 |
| RRF (k = 60) | Off | 0.6989 | 0.7419 | 0.5475 | 0.5818 | 0.5287 | 7 / 9 |
| RRF | 50 | 0.8065 | 0.8495 | 0.6411 | 0.6708 | 0.6324 | 2,580 / 3,062 |

At depth 50, recall improved on 14 questions and declined on six for min-max (+8.06 percentage points). RRF improved on 14 and declined on three (+10.75 points). Exploratory paired 95% bootstrap intervals for the gains were +0.54 to +15.59 points and +4.30 to +17.74 points respectively (20,000 resamples of the 93 answerable questions, NumPy seed 42, percentile intervals, no adjustment for multiple comparisons). These comparisons do not establish a winner between fusion methods.

Timings exclude model loading. ONNX Runtime reported mixed CUDA and CPU placement on the RTX 3060 Laptop. The early runs started with four pairs per batch and GPU load varied. The final min-max depth-50 run used two pairs, longest first, and a 3,840 MiB reranker arena limit. It reproduced the earlier quality metrics without allocation retries. Sampled process VRAM reached 3,244 MiB. Treat timings as indicative. This sweep adopted min-max with depth 20. This gained 5.91 percentage points of recall over min-max alone and retained higher MRR than depth 50.

After preparing assets as described in the [README](../README.md), run against the Sweep 8 data directory with its existing vector snapshot. Substitute `rrf` for `minmax` to change fusion. Omit `--rerank-depth` to use depth 20. The fusion-only baselines above were measured before mandatory reranking.

```sh
cargo run --release --locked --features embeddings -- eval --config experiments/baseline.toml --data-dir .hrr/runs/kwctx-true-512 --budget 2048 --device cuda --fusion minmax --rerank-depth 50 --json
```

## Cached LLM search labels

On full `dev` (105 questions, 93 answerable), compared heading-only 512-token chunks, heading-only 464-token chunks, and those same 464-token passages with Qwen3.5-4B labels in both indexes. Used min-max fusion (alpha 0.5), 50 candidates per retriever, Nemotron depth 20, five results, and a 2,048-token packing budget.

| Input | BM25 R@5 / MRR | Vector R@5 / MRR | Hybrid R@5 / MRR | Packed R@5 / MRR |
|---|---:|---:|---:|---:|
| 512, heading only | 0.5914 / 0.5104 | 0.6290 / 0.4896 | 0.7634 / 0.6372 | 0.7634 / 0.6262 |
| 464, heading only | 0.5860 / 0.4782 | 0.6183 / 0.4825 | 0.7527 / 0.6170 | 0.7527 / 0.6065 |
| 464 base, label inside 512 | 0.6022 / 0.4608 | 0.6290 / 0.5050 | 0.7688 / 0.6300 | 0.7688 / 0.6199 |

On identical ranges, the labels raised vector MRR by 0.0225 and candidate Recall@50 by 0.0484. BM25 recall rose and MRR fell. Against the heading-only 512-token baseline, the labeled configuration gained 0.0054 hybrid Recall@5 and lost 0.0072 hybrid MRR. A fresh rebuild from the frozen cache reproduced the labeled scores, with all 8,266 rendered chunks within 512 tokens and all source ranges intact. Generating the original 6,635 unique labels took about 68 minutes. The frozen rebuild reused every label. Held-out questions were excluded.

### Separate BM25 label field

The current BM25 default weights the label field at `0.25` relative to heading and passage at `1.0`. These BM25-only runs used the same 8,266 passages and fitted labels across configurations, with 50 candidates and five results. Combined text is the former single-field baseline. The original comparison tested `0.25` and `0.50` on both splits. The `0.40` run was a follow-up on the same splits.

| BM25 input | Label weight | Dev Recall@5 / Hit@5 / MRR / nDCG@5 | Held-out Recall@5 / Hit@5 / MRR / nDCG@5 |
|---|---:|---:|---:|
| Heading and passage | 0 | 0.5860 / 0.6344 / 0.4782 / 0.4920 | 0.6282 / 0.6667 / 0.4849 / 0.5251 |
| Combined text | Combined | 0.6022 / 0.6559 / 0.4608 / 0.4885 | 0.6667 / 0.6923 / 0.4944 / 0.5573 |
| Separate label | 0.25 | 0.6129 / 0.6667 / 0.4833 / 0.5042 | 0.6667 / 0.6923 / 0.5573 / 0.6045 |
| Separate label | 0.40 | 0.6237 / 0.6774 / 0.4840 / 0.5081 | 0.6410 / 0.6667 / 0.5289 / 0.5736 |
| Separate label | 0.50 | 0.6183 / 0.6667 / 0.4879 / 0.5087 | 0.6795 / 0.7179 / 0.5295 / 0.5897 |

At `0.40`, error-code Hit@5 was unchanged on dev (8/9) and held-out (3/4). That weight attained the highest dev Recall@5 and Hit@5 among these runs. On held-out, it ranked evidence earlier on average than combined text but had one fewer question with a top-five hit. The `0.25` weight had the highest held-out MRR and nDCG@5 among the tested weights, with the same top-five hit count as combined text. The CLI reproduced the prototype’s aggregate results at `0.25` on both splits.

## Sweep 10. RRF weights with Nemotron reranking

Compared min-max (`alpha=0.5`), equal RRF, and mirrored BM25 and vector tilts on the 105 development questions (93 answerable). All runs used the same 8,266 labeled chunks, BM25 label-field weight `0.25`, BGE vector snapshot, 50 candidates per retriever, Nemotron depth 20, five results, and a 2,048-token budget. RRF used `k=60`. BGE and Nemotron ran on the RTX 3060 Laptop with mixed CUDA and CPU placement. The held-out split was excluded.

Weights are BM25:vector. Reranked scores are measured before packing. Packed scores are measured on the passages returned within the budget.

| Fusion | Reranked Recall@5 / MRR | Packed Recall@5 | Packed Hit@5 | Packed MRR | Packed nDCG@5 |
|---|---:|---:|---:|---:|---:|
| [Min-max 0.5](../experiments/results/eval/20261227T0711Z-b136de3-reranked-rrf-minmax.json) | 0.7634 / 0.6290 | 0.7634 | 75/93 | 0.6185 | 0.6647 |
| [RRF 1:1](../experiments/results/eval/20261227T0711Z-b136de3-reranked-rrf-equal.json) | 0.7634 / 0.6345 | 0.7634 | 76/93 | 0.6262 | 0.6690 |
| [RRF 1:0.7](../experiments/results/eval/20261227T0711Z-b136de3-reranked-rrf-bm25.json) | 0.7634 / 0.6362 | 0.7634 | 76/93 | 0.6276 | 0.6698 |
| [RRF 0.7:1](../experiments/results/eval/20261227T0711Z-b136de3-reranked-rrf-vector.json) | 0.7419 / 0.6152 | 0.7419 | 73/93 | 0.6052 | 0.6480 |

Equal RRF gained two top-five hits and lost one versus min-max. The BM25 tilt preserved every question's packed recall and hit outcome versus equal RRF. Its packed MRR gain came from moving the first relevant passage for `dev-69` from rank 5 to rank 3. Both configurations hit 8/9 error-code and 14/16 identifier questions. The vector tilt lost three hits, including two error-code queries. Packing changed no labeled span coverage in any run.

Keep equal weights as the default. With RRF, `0.5:0.5` expresses the same balance as `1:1` and halves the fusion scores. Use `--bm25-weight 1 --vector-weight 0.7` to opt into the tested BM25 tilt. The results describe this labeled snapshot on development questions.

To reproduce, use the [contextual ingestion setup](SPEC.md#contextual-ingestion), build the vector snapshot, and point `--data-dir` at that directory. Each run record includes its command, corpus and question fingerprints, and per-question scores.

### Lower vector weights

Kept BM25 at `1.0` and lowered the vector weight in two `0.1` steps from `0.7` on the same snapshot. Both steps tied the baseline on packed Recall@5 (`0.7634`), Hit@5 (`76/93`), MRR (`0.62760`), and nDCG@5 (`0.6698`). The tie held per question on all four metrics.

| BM25:vector | MRR before packing | Packed MRR |
|---|---:|---:|
| [1:0.7](../experiments/results/eval/20261227T0711Z-b136de3-reranked-rrf-bm25.json) | 0.63616 | 0.62760 |
| [1:0.6](../experiments/results/eval/20261227T0722Z-b136de3-reranked-rrf-bm25-v0p6.json) | 0.63607 | 0.62760 |
| [1:0.5](../experiments/results/eval/20261227T0722Z-b136de3-reranked-rrf-bm25-v0p5.json) | 0.63605 | 0.62760 |

The small drops before packing came from two questions whose first relevant passages were already below rank five. The development results give no reason to lower the vector weight further.

## Embedding model comparison

We kept the contextual passages and original queries fixed for 16 development paraphrases. Exact vector search used the same tenant and source filters, without BM25, rewrites or reranking.

| Encoder | Hit@5 | Hit@50 | MRR@50 |
|---|---:|---:|---:|
| BGE-small | 5/16 | 10/16 | 0.1208 |
| BGE-base | 7/16 | 9/16 | 0.2650 |
| Qwen3-Embedding-0.6B | 8/16 | 11/16 | 0.2816 |

Qwen3 retained all ten top-50 hits and recovered one more. The comparison used the earlier snapshot before HTML scaffolding removal, with PyTorch BF16 for Qwen3. Its 140 seconds on an RTX 3060 Laptop GPU covered encoding 6,635 distinct passages and 16 queries. This was a bulk benchmark. The production encoder uses FP16 ONNX and indexes every occurrence.

### Qwen3 production check

The Rust FP16 ONNX build indexed 8,266 occurrences from 463 documents with cached labels and scaffolding removal. On the same 16 development paraphrases it scored 8/16 Hit@5, 11/16 Hit@50 and 0.2712 MRR@50. Warm vector retrieval took 9.43 ms at p50 and 10.12 ms at p95 in this small run, excluding model and index startup.

The RTX 3060 Laptop build used mixed CUDA and CPU execution. A batch of 16 triggered a memory retry. The default of 8 completed in 161 seconds without a retry. Matching all rows by source location across the two builds gave a minimum cosine agreement of 0.99996.

## Rust Book development evidence audit

The 37 `workspace-a` / `rust-book` development questions were checked against the source. The scoped run used the existing indexes, 50 candidates per retriever, five results, and a 1,024-token packing budget. Before and after reports had identical ordered candidates, scores, and packed alternate citations for all modes. RRF used equal weights and `k=60`. Min-max alpha is the BM25 weight. Depth is the Nemotron reranking depth.

| Fusion | Depth | Alpha | Raw Recall@5 | Raw Hit@5 | Raw MRR | Raw nDCG@5 | Packed Recall@5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RRF | 1 | N/A | 0.6757 → 0.6712 | 0.7297 → 0.7297 | 0.6227 → 0.6099 | 0.6686 → 0.5985 | 0.6757 → 0.6712 |
| RRF | 20 | N/A | 0.7568 → 0.8198 | 0.7838 → 0.8649 | 0.6845 → 0.7223 | 0.7414 → 0.7296 | 0.7297 → 0.8108 |
| Min-max | 1 | 0.5 | 0.6757 → 0.7072 | 0.7297 → 0.7568 | 0.5821 → 0.5728 | 0.6421 → 0.5919 | 0.6757 → 0.6982 |
| Min-max | 20 | 0.3 | 0.7973 → 0.8108 | 0.8378 → 0.8378 | 0.6985 → 0.6861 | 0.7665 → 0.6992 | 0.7973 → 0.8108 |
| Min-max | 20 | 0.4 | 0.7703 → 0.8108 | 0.8108 → 0.8378 | 0.6875 → 0.7021 | 0.7476 → 0.7108 | 0.7703 → 0.8108 |
| Min-max | 20 | 0.5 | 0.7703 → 0.8108 | 0.8108 → 0.8378 | 0.6859 → 0.7022 | 0.7462 → 0.7108 | 0.7703 → 0.8108 |
| Min-max | 20 | 0.6 | 0.7838 → 0.8333 | 0.8108 → 0.8649 | 0.6872 → 0.7029 | 0.7561 → 0.7247 | 0.7838 → 0.8243 |
| Min-max | 20 | 0.7 | 0.7568 → 0.8198 | 0.7838 → 0.8649 | 0.6800 → 0.7220 | 0.7414 → 0.7296 | 0.7568 → 0.8108 |
| Min-max | 40 | 0.5 | 0.7703 → 0.8514 | 0.8108 → 0.8919 | 0.6886 → 0.7266 | 0.7448 → 0.7407 | 0.7432 → 0.8243 |
| Min-max | 60 | 0.5 | 0.7703 → 0.8514 | 0.8108 → 0.8919 | 0.6878 → 0.7131 | 0.7448 → 0.7291 | 0.7432 → 0.8243 |

With the original labels and only the scoring fix, RRF depth 20 changed raw Recall@5 from 0.7568 to 0.7838. Dev-09 was the only question whose metrics changed in that control. Hybrid citations at ranks 1 and 2 complete the span across a stripped listing tag. With the audited labels, the nDCG@5 denominator changed from 31 to 32 questions with a single-chunk ideal.

The operational RefCell example (dev-15) and the implementation-block summary (dev-71) each satisfy their own question independently of the original passage. In dev-15, the paragraph at byte 10,545 introduces the strategy, while the later paragraph explains how to borrow mutably and change the value through an immutable receiver. For dev-72, finding the tail-expression rule alone leaves the parameter requirement uncovered.

At RRF depth 20, the first five results still miss the operative RefCell paragraph (dev-15), the field-init shorthand syntax in prose (dev-18), the vector type-inference example (dev-67), and the full Option handling example (dev-70). The concurrency question (dev-69) has thread-safety evidence but lacks the required thread creation and garbage-collection passages. The dev-67 label interprets the prompt as asking about a container value’s inferred type. A function returning that container still needs a declared return type.

Two remaining label misses need care when interpreting the aggregate. Dev-16 retrieves a general explanation of reference validity while missing the labeled dangling-reference passage. Dev-78 retrieves the chapter overview while missing the labeled passage on what a package contains.

## 6-lane multi-view oracle and multi-query Nemotron reranking

Stopped dev-set tuning after running two `embeddings`-gated prototypes ([multiview_rerank.rs](../examples/multiview_rerank.rs) and [multiview_mq_rerank.rs](../examples/multiview_mq_rerank.rs)) against the 37 `workspace-a` / `rust-book` development questions (`paraphrase=10`, `multi_subquery=23`, `alpha=0.6`, `bs=1` from PR #3, `budget=1024`, `device=cuda+cpu`, `oom_retries=0`), scored with strict `hrr::score_question` and cached 6-lane rankings (`bm25_orig`, `vec_orig`, `bm25_v1`, `vec_v1`, `bm25_v2`, `vec_v2`). Core `src/`, CLI, and library APIs were left unchanged.

### Single-query candidate selection (all 9 arms on identical Nemotron logits)

Because `batch_size = 1` makes each `(question, passage)` logit independent of the shortlist, the deduplicated union (`3,837` pairs) was scored once and replayed across all selectors.

| Arm | AvgN | PoolR | Raw R@5 / H@5 / MRR | Pack R@5 / H@5 / MRR | Para Pool / Pack | p50 / p95 ms | vs `orig_30` (Pack / Raw) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `orig_30` | 30.0 | 77.0% | 71.6% / 75.7% / 0.648 | 71.6% / 75.7% / 0.644 | 65.0% / 55.0% | 1331.5 / 1567.4 | baseline |
| `union_d40` | 103.4 | 83.8% | 71.6% / 75.7% / 0.607 | 68.9% / 73.0% / 0.596 | 90.0% / 45.0% | 4333.9 / 6852.1 | +0/-1/=36 / +0/-0/=37 |
| `anchored_v1_30` | 30.0 | 76.1% | 72.5% / 78.4% / 0.647 | 71.6% / 75.7% / 0.641 | 61.7% / 55.0% | 1353.7 / 1546.9 | +0/-0/=37 / +1/-0/=36 |
| `anchored_v1_12_30` | 30.0 | 76.1% | 72.5% / 78.4% / 0.647 | 71.6% / 75.7% / 0.641 | 61.7% / 55.0% | 1315.3 / 1558.6 | +0/-0/=37 / +1/-0/=36 |
| `rr_6lane_30` | 30.0 | 77.0% | 72.5% / 78.4% / 0.633 | 71.6% / 75.7% / 0.628 | 65.0% / 55.0% | 1335.2 / 1575.8 | +0/-0/=37 / +1/-0/=36 |
| `rrf6_30` | 30.0 | 77.0% | 72.5% / 78.4% / 0.633 | 71.6% / 75.7% / 0.628 | 65.0% / 55.0% | 1303.6 / 1584.2 | +0/-0/=37 / +1/-0/=36 |
| `rrf_family_30` | 30.0 | 75.7% | 69.8% / 75.7% / 0.609 | 68.9% / 73.0% / 0.601 | 65.0% / 45.0% | 1296.8 / 1579.4 | +0/-1/=36 / +1/-1/=35 |
| `max_family_06_30` | 30.0 | 76.1% | 72.5% / 78.4% / 0.633 | 71.6% / 75.7% / 0.628 | 61.7% / 55.0% | 1333.5 / 1603.4 | +0/-0/=37 / +1/-0/=36 |
| `max_family_04_30` | 30.0 | 73.4% | 68.9% / 73.0% / 0.605 | 68.9% / 73.0% / 0.601 | 51.7% / 45.0% | 1272.1 / 1526.7 | +0/-1/=36 / +0/-1/=36 |

Even handing Nemotron the entire 6-lane union (`83.8%` pool / `90.0%` paraphrase pool) tied `orig_30` on raw Recall@5 (`71.6%`) and regressed packed Recall@5 (`68.9%`), MRR (`0.596`), and paraphrase packed Recall@5 (`45.0%`). In the 6 `union_d40` rank misses (`dev-15`, `dev-67`, `dev-69`, `dev-72`, `dev-78`, `dev-90`), a focused `v1` sub-query flipped the pairwise gold-minus-distractor logit gap from negative to positive on 5 of 6 (`dev-67`, `dev-69`, `dev-72`, `dev-78`, `dev-90`). Only `dev-15` stayed negative on all wordings. `dev-16` ranked `#5` raw and was dropped by the `1024`-token packing budget.

### Multi-query Nemotron reranking (`k=10` RRF, `6,720` newly scored `v1` pairs, `oom_retries=0`)

Reused cached `orig` logits (and exact `v1 == orig` queries such as `dev-16`, verifying identical order and packing). Primary aggregation was predeclared as `weighted_rrf` (`0.5 * orig_rrf + 0.5 * mean(v1_rrf)`) against `orig_30:orig_only` (bar: `>= +2.7 pp` packed Recall@5, MRR drop `<= 0.01`, no non-paraphrase regression).

| Arm | AvgN | Raw/DedP | PoolR | Raw R@5 / H@5 / MRR | Pack R@5 / H@5 / MRR | Para Pool / Pack | NonPara Pack | p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig_30:orig_only` | 30.0 | 30.0 / 30.0 | 77.0% | 71.6% / 75.7% / 0.648 | 71.6% / 75.7% / 0.644 | 65.0% / 55.0% | 77.8% | 1331.5 / 1567.4 |
| `orig_30:v1_only` | 30.0 | 48.6 / 48.6 | 77.0% | 73.9% / 78.4% / 0.566 | 73.0% / 75.7% / 0.559 | 65.0% / 55.0% | 79.6% | 2511.5 / 3111.3 |
| `orig_30:max_logit` | 30.0 | 78.6 / 73.8 | 77.0% | 72.5% / 78.4% / 0.636 | 71.2% / 78.4% / 0.637 | 65.0% / 58.3% | 75.9% | 3822.2 / 4672.2 |
| `orig_30:weighted_rrf` | 30.0 | 78.6 / 73.8 | 77.0% | 73.9% / 78.4% / 0.653 | 73.9% / 78.4% / 0.654 | 65.0% / 58.3% | 79.6% | 3822.2 / 4672.2 |
| `orig_30:best_view_rrf` | 30.0 | 78.6 / 73.8 | 77.0% | 71.2% / 75.7% / 0.655 | 69.8% / 75.7% / 0.652 | 65.0% / 48.3% | 77.8% | 3822.2 / 4672.2 |
| `rrf6_30:orig_only` | 30.0 | 30.0 / 30.0 | 77.0% | 72.5% / 78.4% / 0.633 | 71.6% / 75.7% / 0.628 | 65.0% / 55.0% | 77.8% | 1303.6 / 1584.2 |
| `rrf6_30:weighted_rrf` | 30.0 | 78.6 / 73.8 | 77.0% | 73.4% / 78.4% / 0.638 | 71.6% / 75.7% / 0.632 | 65.0% / 55.0% | 77.8% | 3664.4 / 4717.0 |
| `rrf6_30:best_view_rrf` | 30.0 | 78.6 / 73.8 | 77.0% | 69.4% / 73.0% / 0.640 | 66.2% / 70.3% / 0.624 | 65.0% / 35.0% | 77.8% | 3664.4 / 4717.0 |
| `union_d40:orig_only` | 103.4 | 103.4 / 103.4 | 83.8% | 71.6% / 75.7% / 0.607 | 68.9% / 73.0% / 0.596 | 90.0% / 45.0% | 77.8% | 4333.9 / 6852.1 |
| `union_d40:weighted_rrf` | 103.4 | 273.5 / 259.1 | 83.8% | 71.6% / 75.7% / 0.617 | 68.9% / 73.0% / 0.605 | 90.0% / 45.0% | 77.8% | 12245.5 / 20325.5 |
| `union_d40:best_view_rrf` | 103.4 | 273.5 / 259.1 | 83.8% | 68.5% / 73.0% / 0.619 | 63.5% / 67.6% / 0.597 | 90.0% / 25.0% | 77.8% | 12245.5 / 20325.5 |
| `orig_full:orig_only` | 79.8 | 79.8 / 79.8 | 77.0% | 71.6% / 75.7% / 0.627 | 68.9% / 73.0% / 0.617 | 65.0% / 45.0% | 77.8% | 3613.2 / 4342.2 |

### Findings and decision

1. **Verdict (strict):** `orig_30:weighted_rrf` improved packed Recall@5 by `+2.3 pp` (`+2` wins on `dev-69` and `dev-90`, `0` losses), MRR by `+0.010`, and non-paraphrase packed Recall@5 by `+1.9 pp`, landing `0.4 pp` shy of the `+2.7 pp` bar (`REJECT`). `rrf6_30:weighted_rrf` (`+0.0 pp`) and `union_d40:weighted_rrf` (`-2.7 pp`, lost `dev-16` in packing) also failed the bar.
2. **Compute-matched takeaway:** spending ~74–80 pairs on multi-query reranking of 30 candidates (`orig_30:weighted_rrf`: `73.9%`, `0.654` MRR, `3.82 s` p50) beat widening the pool to `orig_full` (`68.9%`, `0.617` MRR, `3.61 s` p50) by **`+5.0 pp` packed Recall@5 and `+0.037` MRR**.
3. **Consensus beat winner-take-all:** on the 23 multi-subquery questions, `weighted_rrf` beat `best_view_rrf` on every pool (`orig_30`: `71.0%` vs `64.5%`; `rrf6_30`: `67.4%` vs `58.7%`; `union_d40`: `67.4%` vs `58.7%`).
4. **Open problems recorded:** `dev-15`, `dev-67`, and `dev-72` ev#0 were absent from all 30-candidate pools and still unrecovered in `union_d40`. Packing at `budget=1024` dropped already-retrieved raw top-5 hits on `dev-16` (`union_d40`), `dev-69` (`rrf6_30:weighted_rrf` raw `66.7%` -> packed `0.0%`), and `dev-78` (`best_view_rrf` raw `100.0%` -> packed `50.0%`). Timings above sum cached `batch_size = 1` per-pair latencies and exclude Ollama `v1` query planning.
5. **Stopping point:** no further tuning on `n=37`. If revisited later, start with `1024`-token packing drops and validate frozen `orig_30:weighted_rrf` (with warmed end-to-end timing) on a held-out set before changing `src/`.
