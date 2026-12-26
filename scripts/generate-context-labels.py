#!/usr/bin/env python3
"""Generate search labels from a heading-only hrr corpus at 464 tokens."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import fcntl
import hashlib
from http.client import HTTPConnection
from itertools import islice
import json
from pathlib import Path
import re
import sqlite3


MODEL = "qwen3.5:4b"
OPTIONS = {"num_ctx": 4096, "num_predict": 64, "temperature": 0, "seed": 42}
PROMPT = """Write a search label under 25 words. Use a short phrase naming the feature and developer task shown.
Copy technical names exactly. Describe a diagnostic by its message; include a fix only if the passage shows it.
If the passage lists options, name the selection task and its main options.
Return the label only.

Examples:
Passage: The `TcpListener::accept` method waits for an incoming connection.
Label: Accepting incoming TCP connections with TcpListener::accept
Passage: error[E0425]: cannot find value `count` in this scope
Label: E0425 when a value name is out of scope
Passage: The allocator options are `System` and `Global`.
Label: Choosing between the System and Global allocator options
"""
FIELDS = ("source_id", "relative_path", "start_byte", "end_byte", "content_hash", "heading")


def request(endpoint, payload=None):
    connection = HTTPConnection("127.0.0.1", 11434, timeout=120)
    try:
        connection.request(
            "GET" if payload is None else "POST",
            f"/api/{endpoint}",
            body=None if payload is None else json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Ollama {endpoint} returned HTTP {response.status}")
            return json.load(response)
    finally:
        connection.close()


def chunks(database):
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        yield from connection.execute("""
            SELECT c.source_id, c.relative_path, c.start_byte, c.end_byte, c.content_hash,
                   c.heading_path_json, c.context_prefix,
                   substr(d.original, c.start_byte + 1, c.end_byte - c.start_byte)
            FROM chunks c
            JOIN documents d USING (tenant_id, source_id, relative_path, revision)
            ORDER BY c.source_id, c.relative_path, c.start_byte, c.tenant_id
        """)


def generate(item):
    record, passage = item
    heading = record["heading"] or "(none)"
    codes = dict.fromkeys(re.findall(r"\bE\d{4}\b", passage))
    guard = f"Keep diagnostic code: {', '.join(codes)}\n" if codes else ""
    prompt = f"{PROMPT}\nHeading: {heading}\n{guard}Passage:\n{passage}\n\nLabel:"
    response = request("generate", {
        "model": MODEL, "prompt": prompt, "stream": False, "think": False,
        "options": OPTIONS,
    })
    raw = response["response"].strip()
    if raw.lower().startswith("label:"):
        raw = raw[6:].strip()
    label = " ".join(line.strip() for line in raw.splitlines() if line.strip())
    if len(label) >= 2 and label[0] == label[-1] and label[0] in "'\"":
        label = label[1:-1].strip()
    if not label:
        raise ValueError(f"empty label for {record['relative_path']} at {record['start_byte']}")
    return {**record, "label": label}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="Heading-only corpus.sqlite3")
    parser.add_argument("--out", type=Path, required=True, help="Resumable JSONL label cache")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()

    models = request("tags")["models"]
    model = next((model for model in models if model["name"] == MODEL), None)
    if model is None:
        parser.error(f"local Ollama model {MODEL} is missing")
    recipe = hashlib.sha256(json.dumps(
        [MODEL, model["digest"], PROMPT, OPTIONS, "context-labels-v1"],
        sort_keys=True,
    ).encode()).hexdigest()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a+", encoding="utf-8") as output:
        # Lock the output for the whole run so concurrent writers cannot mix caches.
        fcntl.flock(output, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output.seek(0)
        seen = set()
        for line in output:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("recipe") != recipe:
                parser.error("existing label cache uses a different recipe; choose a new output path")
            seen.add(tuple(row[field] for field in FIELDS))

        def pending():
            for source, path, start, end, digest, headings, prefix, passage in chunks(args.db):
                heading = " > ".join(json.loads(headings)) or prefix
                key = (source, path, start, end, digest.hex(), heading)
                if key not in seen:
                    seen.add(key)
                    yield dict(zip(FIELDS, key)), passage.decode()

        items = pending()
        count = 0
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            while batch := list(islice(items, args.workers)):
                for row in executor.map(generate, batch):
                    output.write(json.dumps({**row, "recipe": recipe}, ensure_ascii=False) + "\n")
                    output.flush()
                    count += 1
                    if count % 100 == 0:
                        print(f"Generated {count} labels", flush=True)
        print(f"Generated {count} labels")


if __name__ == "__main__":
    main()
