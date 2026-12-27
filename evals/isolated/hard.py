"""Run the harder multi-fact isolated evaluation tier against an isolated hrr index.

Compares four arms over the exact same five raw slots (before packing; hybrid
includes Nemotron reranking) using the same underlying retriever mode in every arm:
  1. original:            top 5 hits from the full question query
  2. subquery_rrf:        independent subquery retrieval merged with RRF (k=60, depth 50)
  3. subquery_rrf_depth5: RRF sensitivity check (k=60, top 5 per subquery)
  4. subquery_coverage:   coverage-aware merge favoring distinct subqueries

Subqueries are extractive clauses taken strictly from the original question words
plus grammar (`extractive_query_only`) and never use answer hints or labels for
ranking. Reviewable artifacts (numbered passages, per-case rankings, raw per-query
ranks, and summary) are saved under `.hrr/isolated-hard/` by default.
"""

import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RRF_K = 60
CANDIDATE_LIMIT = 50
RRF_SENSITIVITY_DEPTH = 5
TOP_SLOTS = 5
COVERAGE_TOP_K = 5
SPLIT_SOURCE = "extractive_query_only"
ARMS = ("original", "subquery_rrf", "subquery_rrf_depth5", "subquery_coverage")
GRAMMAR_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "its", "my", "of", "on",
    "or", "should", "that", "the", "this", "to", "what", "when", "where",
    "which", "why", "with",
})
TOKEN_RE = re.compile(r"[a-z0-9_.\-#\[\]]+")
INVENTORY_SHA256 = "fadef253690e3203a0c2c060c65574e32059562b7164b103abb9b2f94e9af243"

DOCUMENTS = """
rust-lang-cargo/commands/cargo-clippy.md
rust-lang-cargo/commands/cargo-fmt.md
rust-lang-cargo/getting-started/first-steps.md
rust-lang-cargo/guide/creating-a-new-project.md
rust-lang-cargo/guide/dependencies.md
rust-lang-cargo/guide/project-layout.md
rust-lang-cargo/guide/tests.md
rust-lang-cargo/guide/working-on-an-existing-project.md
rust-lang-cargo/reference/future-incompat-report.md
rust-lang-cargo/reference/timings.md
rust-lang-book/ch14-01-release-profiles.md
rust-lang-book/ch14-04-installing-binaries.md
rust-lang-book/ch14-05-extending-cargo.md
rust-lang-cargo/guide/cargo-toml-vs-cargo-lock.md
rust-lang-cargo/guide/cargo-home.md
rust-lang-cargo/guide/build-performance.md
rust-lang-cargo/guide/continuous-integration.md
rust-lang-cargo/commands/cargo-report-future-incompatibilities.md
rust-lang-book/ch01-03-hello-cargo.md
rust-lang-book/ch11-02-running-tests.md
rust-lang-book/ch11-03-test-organization.md
rust-lang-book/ch14-03-cargo-workspaces.md
""".split()


def index(work):
    docs = work / "docs"
    for rel in DOCUMENTS:
        dst = docs / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "corpora" / rel, dst)

    def hrr(*args):
        return subprocess.run(
            [ROOT / "target/release/hrr", *args, "--data-dir", work / "data", "--json"],
            cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True,
        ).stdout

    hrr("ingest", docs, "--tenant", "pilot", "--source", "manuals")
    return hrr


def inventory(work):
    db = sqlite3.connect(work / "data/corpus.sqlite3")
    try:
        rows = db.execute("""
            SELECT relative_path, lower(hex(revision)), start_byte, end_byte
            FROM chunks ORDER BY relative_path, start_byte
        """).fetchall()
    finally:
        db.close()

    digest = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    if digest != INVENTORY_SHA256:
        raise ValueError(
            f"Corpus or chunk boundaries changed (got {digest}, expected {INVENTORY_SHA256}). "
            "Rejudge the passages first."
        )
    return dict(enumerate(rows, 1))


def tokenize_clause(text):
    return {tok.strip(".") for tok in TOKEN_RE.findall(text.lower()) if tok.strip(".")}


def load_cases(chunks):
    qbytes = (HERE / "hard_questions.jsonl").read_bytes()
    questions_sha256 = hashlib.sha256(qbytes).hexdigest()
    cases = []
    for line in qbytes.decode().splitlines():
        case = json.loads(line)
        facts = case["facts"]
        if case.get("split_source") != SPLIT_SOURCE:
            raise ValueError(
                f"Case {case['id']} must set split_source={SPLIT_SOURCE!r} "
                f"(got {case.get('split_source')!r})"
            )
        if not case.get("subqueries") or len(case["subqueries"]) < 2:
            raise ValueError(f"Case {case['id']} must provide at least 2 subqueries")
        allowed_tokens = tokenize_clause(case["question"]) | GRAMMAR_WORDS
        for idx, subq in enumerate(case["subqueries"]):
            extra = sorted(tokenize_clause(subq) - allowed_tokens)
            if extra:
                raise ValueError(
                    f"Case {case['id']} subquery {idx} introduces non-extractive tokens: {extra}"
                )
        if any(not ids or not set(ids) <= chunks.keys() for ids in facts.values()):
            raise ValueError(f"Invalid evidence chunk ID in {case['id']}")
        if case.get("partial") and not case.get("absent_facts"):
            raise ValueError(f"Partial case {case['id']} must list absent_facts")
        if not case.get("partial") and case.get("absent_facts"):
            raise ValueError(f"Non-partial case {case['id']} cannot list absent_facts")
        cases.append(case)
    return cases, questions_sha256


def eval_entries(cases, chunks):
    """Build batched hrr eval input containing each original query and its subqueries."""
    entries = []
    for case in cases:
        union = sorted(set().union(*case["facts"].values())) if case["facts"] else []
        evidence = []
        for number in union:
            path, revision, start, end = chunks[number]
            evidence.append(dict(
                source="manuals", path=path, revision=revision,
                start_byte=start, end_byte=end, grade=3,
            ))

        def entry(entry_id, text):
            return dict(
                id=entry_id, split="dev", category="hard",
                origin="isolated_hard", tenant="pilot", sources=["manuals"],
                question=text, answerable=bool(evidence), evidence=evidence,
            )

        entries.append(entry(f"{case['id']}::orig", case["question"]))
        for idx, subq in enumerate(case["subqueries"]):
            entries.append(entry(f"{case['id']}::sub::{idx}", subq))
    return entries


def rrf_merge(sublists, k=RRF_K, limit=TOP_SLOTS):
    scores = collections.defaultdict(float)
    for hits in sublists:
        for rank, number in enumerate(dict.fromkeys(hits), 1):
            scores[number] += 1.0 / (k + rank)
    return sorted(scores, key=lambda n: (-scores[n], n))[:limit]


def coverage_merge(sublists, limit=TOP_SLOTS, top_k=COVERAGE_TOP_K):
    """Two-phase coverage-aware merge over subquery rankings.

    Phase 1 ensures each subquery has a hit in the selected set that ranks
    within that subquery's own top-k; if a selected hit already satisfies
    another subquery's top-k, that subquery is treated as covered so slots are
    not wasted on redundant neighbors.
    Phase 2 fills remaining slots round-robin across subqueries.
    """
    selected = []
    seen = set()
    top_sets = [set(hits[:top_k]) for hits in sublists]

    for idx, hits in enumerate(sublists):
        if len(selected) >= limit:
            return selected
        if seen.intersection(top_sets[idx]):
            continue
        for number in hits:
            if number not in seen:
                seen.add(number)
                selected.append(number)
                break

    queues = [iter(hits) for hits in sublists]
    while len(selected) < limit:
        added = False
        for queue in queues:
            for number in queue:
                if number not in seen:
                    seen.add(number)
                    selected.append(number)
                    added = True
                    break
            if len(selected) >= limit:
                return selected
        if not added:
            break
    return selected


def score_facts(facts, ranks):
    seen = set()
    for rank, number in enumerate(ranks[:TOP_SLOTS], 1):
        seen.add(number)
        if facts and all(seen.intersection(ids) for ids in facts.values()):
            return rank, []
    return None, [fact for fact, ids in facts.items() if not seen.intersection(ids)]


def write_passages(out_dir, work, chunks):
    lines = []
    for number, (path, rev, start, end) in chunks.items():
        text = (work / "docs" / path).read_bytes()[start:end].decode()
        lines.append(f"=== CHUNK {number} | {path} [{start}, {end}) | rev={rev[:12]} ===\n{text}\n")
    (out_dir / "passages.txt").write_text("\n".join(lines))


def evaluate_mode(mode_report, cases, numbers):
    by_id = {}
    for item in mode_report["per_question"]:
        ranks = [numbers[(h["path"], h["revision"], h["start_byte"], h["end_byte"])]
                 for h in item["candidates"]]
        by_id[item["id"]] = ranks

    per_case = []
    full_totals = {arm: [] for arm in ARMS}
    partial_totals = {arm: [] for arm in ARMS}

    for case in cases:
        orig_ranks = by_id[f"{case['id']}::orig"]
        sublists = [by_id[f"{case['id']}::sub::{i}"] for i in range(len(case["subqueries"]))]
        merged = {
            "original": orig_ranks[:TOP_SLOTS],
            "subquery_rrf": rrf_merge([hits[:CANDIDATE_LIMIT] for hits in sublists]),
            "subquery_rrf_depth5": rrf_merge([hits[:RRF_SENSITIVITY_DEPTH] for hits in sublists]),
            "subquery_coverage": coverage_merge(sublists),
        }
        arm_results = {}
        facts = case["facts"]
        absent = case["absent_facts"]
        for arm in ARMS:
            ranks = merged[arm]
            comp_rank, missing = score_facts(facts, ranks)
            found = len(facts) - len(missing)
            total_reqs = len(facts) + len(absent)
            arm_results[arm] = {
                "top5": ranks,
                "found_facts": found,
                "answerable_facts": len(facts),
                "total_requirements": total_reqs,
                "complete_rank": None if case["partial"] else comp_rank,
                "missing_answerable": missing,
                "absent_facts": absent,
            }
            if case["partial"]:
                partial_totals[arm].append((found / len(facts), found / total_reqs))
            else:
                full_totals[arm].append((
                    comp_rank is not None,
                    found / len(facts),
                    (1.0 / comp_rank) if comp_rank is not None else 0.0,
                ))

        per_case.append({
            "id": case["id"],
            "partial": case["partial"],
            "split_source": case["split_source"],
            "subquery_count": len(case["subqueries"]),
            "subqueries": case["subqueries"],
            "arms": arm_results,
        })

    summary = {"full": {}, "partial": {}}
    for arm in ARMS:
        rows = full_totals[arm]
        n = len(rows)
        comp = sum(r[0] for r in rows)
        cov = sum(r[1] for r in rows) / n if n else 0.0
        mrr = sum(r[2] for r in rows) / n if n else 0.0
        summary["full"][arm] = {
            "questions": n,
            "complete": comp,
            "complete_at_5": comp / n if n else 0.0,
            "coverage_at_5": cov,
            "completion_mrr_at_5": mrr,
        }
        prows = partial_totals[arm]
        pn = len(prows)
        summary["partial"][arm] = {
            "questions": pn,
            "answerable_coverage_at_5": sum(r[0] for r in prows) / pn if pn else 0.0,
            "total_req_coverage_at_5": sum(r[1] for r in prows) / pn if pn else 0.0,
        }

    return {
        "status": mode_report["status"],
        "summary": summary,
        "raw_ranks": by_id,
        "per_case": per_case,
    }


def render_summary(results, modes, reranker, elapsed_s, questions_sha256):
    lines = [
        "# Isolated Hard Tier Summary",
        "",
        f"- Documents: {len(DOCUMENTS)}, Inventory SHA-256: `{INVENTORY_SHA256}`",
        f"- Questions SHA-256: `{questions_sha256}`",
        f"- Candidate depth: {CANDIDATE_LIMIT}, scored raw slots: {TOP_SLOTS} (before packing; hybrid includes reranking)",
        f"- Reranker: `{reranker}`",
        f"- Subquery split provenance: `{SPLIT_SOURCE}` (no answer hints or labels used for ranking)",
        f"- RRF constant `k`: {RRF_K}, sensitivity depth: {RRF_SENSITIVITY_DEPTH}, coverage-merge phase-1 `top_k`: {COVERAGE_TOP_K}",
        f"- Wall time: {elapsed_s:.1f}s",
        "",
        "## Fully answerable questions",
        "",
        "| Mode | Arm | Complete@5 | Coverage@5 | Completion MRR@5 |",
        "|---|---|---:|---:|---:|",
    ]
    for mode in modes:
        for arm in ARMS:
            s = results[mode]["summary"]["full"][arm]
            lines.append(
                f"| {mode} | {arm} | {s['complete']}/{s['questions']} ({s['complete_at_5']:.1%}) "
                f"| {s['coverage_at_5']:.1%} | {s['completion_mrr_at_5']:.3f} |"
            )

    lines += [
        "",
        "## Partially answerable questions (scored separately)",
        "",
        "| Mode | Arm | Answerable coverage@5 | All-requirement coverage@5 |",
        "|---|---|---:|---:|",
    ]
    for mode in modes:
        for arm in ARMS:
            s = results[mode]["summary"]["partial"][arm]
            lines.append(
                f"| {mode} | {arm} | {s['answerable_coverage_at_5']:.1%} | {s['total_req_coverage_at_5']:.1%} |"
            )

    lines += ["", "## Per-case raw top-5 hits", ""]
    for mode in modes:
        lines.append(f"### {mode}")
        for case in results[mode]["per_case"]:
            tag = " [PARTIAL]" if case["partial"] else ""
            lines.append(f"- `{case['id']}`{tag} ({case['subquery_count']} subqueries)")
            for arm in ARMS:
                a = case["arms"][arm]
                if case["partial"]:
                    status = (
                        f"{a['found_facts']}/{a['answerable_facts']} answerable "
                        f"({a['found_facts']}/{a['total_requirements']} total); "
                        f"missing={a['missing_answerable']}; absent={a['absent_facts']}"
                    )
                else:
                    status = (
                        f"complete@{a['complete_rank']}" if a["complete_rank"]
                        else f"incomplete ({a['found_facts']}/{a['answerable_facts']}), missing={a['missing_answerable']}"
                    )
                lines.append(f"  - {arm}: {a['top5']} -> {status}")
        lines.append("")
    return "\n".join(lines)


def run(work, out_dir, modes, show_chunks, device):
    started = time.monotonic()
    hrr = index(work)
    chunks = inventory(work)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_passages(out_dir, work, chunks)
    if show_chunks:
        print((out_dir / "passages.txt").read_text())
        return

    cases, questions_sha256 = load_cases(chunks)
    entries = eval_entries(cases, chunks)
    qpath = work / "queries.jsonl"
    qpath.write_text("".join(json.dumps(e) + "\n" for e in entries))

    config = work / "config.toml"
    modes_toml = ", ".join(json.dumps(m) for m in modes)
    config.write_text(
        f"questions_path = {json.dumps(str(qpath))}\n"
        f"candidate_limit = {CANDIDATE_LIMIT}\n"
        f"result_limit = {CANDIDATE_LIMIT}\n"
        f"modes = [{modes_toml}]\n"
    )

    if any(m in ("vector", "hybrid") for m in modes):
        vec_args = ["build-vectors"]
        if device:
            vec_args.extend(["--device", device])
        hrr(*vec_args)

    eval_args = ["eval", "--config", config]
    if device:
        eval_args.extend(["--device", device])
    raw = json.loads(hrr(*eval_args))
    elapsed = time.monotonic() - started

    mode_reports = {r["mode"]: r for r in raw["modes"]}
    missing_modes = [m for m in modes if m not in mode_reports]
    if missing_modes:
        raise RuntimeError(f"Missing mode reports from hrr eval: {missing_modes}")
    failed_modes = {m: mode_reports[m].get("status") for m in modes if mode_reports[m].get("status") != "ok"}
    if failed_modes:
        raise RuntimeError(f"One or more hrr eval modes failed: {failed_modes}")

    numbers = {row: n for n, row in chunks.items()}
    mode_results = {m: evaluate_mode(mode_reports[m], cases, numbers) for m in modes}

    payload = {
        "inventory_sha256": INVENTORY_SHA256,
        "questions_sha256": questions_sha256,
        "documents": DOCUMENTS,
        "candidate_limit": CANDIDATE_LIMIT,
        "rrf_sensitivity_depth": RRF_SENSITIVITY_DEPTH,
        "top_slots": TOP_SLOTS,
        "rrf_k": RRF_K,
        "coverage_top_k": COVERAGE_TOP_K,
        "split_source": SPLIT_SOURCE,
        "reranker": raw.get("reranker"),
        "elapsed_s": elapsed,
        "modes": mode_results,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")

    summary_md = render_summary(mode_results, modes, raw.get("reranker"), elapsed, questions_sha256)
    (out_dir / "summary.md").write_text(summary_md + "\n")
    print(summary_md)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", action="store_true", help="write and print numbered passages and exit")
    parser.add_argument(
        "--modes", nargs="+", choices=("bm25", "vector", "hybrid"),
        default=["bm25", "vector", "hybrid"],
        help="retriever modes to evaluate (default: bm25 vector hybrid)",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None,
                        help="optional device override passed to build-vectors and eval")
    parser.add_argument("--out-dir", type=Path, default=ROOT / ".hrr" / "isolated-hard",
                        help="directory for reviewable audit files")
    args = parser.parse_args()

    (ROOT / ".hrr").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / ".hrr") as directory:
        run(Path(directory), args.out_dir, args.modes, args.chunks, args.device)
