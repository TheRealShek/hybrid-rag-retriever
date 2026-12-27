"""Run the fixed, exhaustively judged passage set against an isolated hrr index."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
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
""".split()


def index(work):
    docs = work / "docs"
    docs.mkdir()
    for path in DOCUMENTS:
        shutil.copyfile(ROOT / "corpora" / path, docs / Path(path).name)

    def hrr(*args):
        return subprocess.run(
            [ROOT / "target/release/hrr", *args, "--data-dir", work / "data", "--json"],
            cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True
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
    if digest != "51aac599ae352fa838293fbbac419551c1eac878f619931acbf026c8caa25bfa":
        raise ValueError("Corpus or chunk boundaries changed. Rejudge the passages first.")
    return dict(enumerate(rows, 1))


def questions(chunks):
    for line in (HERE / "questions.jsonl").read_text().splitlines():
        case = json.loads(line)
        facts = case["facts"]
        if any(not ids or not set(ids) <= chunks.keys() for ids in facts.values()):
            raise ValueError(f"Invalid evidence for {case['id']}")

        # hrr supplies rankings only. Flatten shared evidence once for its input.
        evidence = []
        for number in sorted(set().union(*facts.values())):
            path, revision, start, end = chunks[number]
            evidence.append(dict(source="manuals", path=path, revision=revision,
                                 start_byte=start, end_byte=end, grade=3))

        for style in ("exact", "plain"):
            yield dict(id=f"{case['id']}-{style}", split="dev", category=style,
                       origin="isolated", tenant="pilot", sources=["manuals"],
                       question=case[style], answerable=bool(facts), evidence=evidence), facts


def score(facts, ranks):
    seen = set()
    for rank, number in enumerate(ranks[:5], 1):
        seen.add(number)
        if all(seen.intersection(ids) for ids in facts.values()):
            return rank, []
    return None, [fact for fact, ids in facts.items() if not seen.intersection(ids)]


def report(mode, labels, chunks):
    numbers = {row: n for n, row in chunks.items()}
    totals = {"exact": [], "plain": []}
    if mode["status"] != "ok" or sorted(q["id"] for q in mode["per_question"]) != sorted(labels):
        raise ValueError(f"Incomplete results for {mode['mode']}")

    print(mode["mode"])
    for result in mode["per_question"]:
        key = result["id"]
        facts = labels[key]
        ranks = [numbers[(h["path"], h["revision"], h["start_byte"], h["end_byte"])]
                 for h in result["candidates"][:5]]
        if not facts:
            print(key, ranks, "unanswerable, unscored, top score", result["top_score"])
            continue

        rank, missing = score(facts, ranks)
        totals[result["category"]].append((rank is not None, 1 - len(missing) / len(facts),
                                          1 / rank if rank else 0))
        print(key, ranks, f"complete at {rank}" if rank else f"missing {missing}")

    for style, rows in totals.items():
        complete, coverage, reciprocal = map(sum, zip(*rows))
        print(f"{style} complete@5={complete}/{len(rows)} "
              f"coverage@5={coverage/len(rows):.1%} completion MRR@5={reciprocal/len(rows):.3f}")


def run(work, show_chunks):
    hrr = index(work)
    chunks = inventory(work)
    if show_chunks:
        for number, (path, _, start, end) in chunks.items():
            text = (work / "docs" / path).read_bytes()[start:end].decode()
            print(f"{number} {path} [{start}, {end})\n{text}\n")
        return

    cases = list(questions(chunks))
    path = work / "queries.jsonl"
    path.write_text("".join(json.dumps(q) + "\n" for q, _ in cases))
    config = work / "config.toml"
    config.write_text(f'questions_path = {json.dumps(str(path))}\n'
                      'modes = ["bm25", "vector", "hybrid"]\n')

    hrr("build-vectors")
    results = json.loads(hrr("eval", "--config", config))
    print("Raw top five before packing. Hybrid includes reranking:", results["reranker"])
    for mode in results["modes"]:
        report(mode, {q["id"]: facts for q, facts in cases}, chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", action="store_true", help="print numbered passages and exit")
    args = parser.parse_args()

    (ROOT / ".hrr").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / ".hrr") as directory:
        run(Path(directory), args.chunks)
