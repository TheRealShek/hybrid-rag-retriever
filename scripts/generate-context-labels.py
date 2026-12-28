#!/usr/bin/env python3
"""Generate search labels and questions from a heading-only hrr corpus."""

import argparse
from contextlib import closing
import fcntl
import hashlib
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import re
import sqlite3
import sys
import time


MODEL = "qwen3.5:4b"
OPTIONS = {"num_ctx": 2048, "num_predict": 256, "temperature": 0, "seed": 42}
PROMPT = """Generate a BM25 search label and three search questions for this Rust Book passage.
Use only the heading and passage as evidence. Copy technical names exactly.
Write a short search phrase (up to 15 words) naming the topic and task.
Describe fixes only if shown. Omit commentary.
Return three distinct questions, in this order:
1. Beginner: ask what a concept or example means.
2. Technical: ask how a mechanism, rule, or API behaves.
3. Practical: ask how to apply or troubleshoot what the passage shows.
Use 6–12 words per question. Make each standalone and answerable from the input.
Name the Rust topic, construct, or task in every question. Avoid references like
"this passage", "the code above", or "this example". For a sparse snippet, use
the heading and the visible code or output. For contents and link lists,
ask about what is listed or where to find it. Do not invent missing details.
Return only the JSON object with label and questions."""
FORMAT = {
    "type": "object",
    "properties": {
        "label": {"type": "string"},
        "questions": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3},
    },
    "required": ["label", "questions"],
    "additionalProperties": False,
}
ATTEMPTS = 8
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


def validate(result, passage):
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object")

    label = result.get("label")
    if (not isinstance(label, str) or len(label.splitlines()) != 1
            or not 1 <= len(label.split()) < 25 or label.rstrip().endswith("?")):
        raise ValueError("expected a single-line label of fewer than 25 words")
    codes = set(re.findall(r"\bE\d{4}\b", passage))
    if codes != set(re.findall(r"\bE\d{4}\b", label)):
        raise ValueError("label must use exactly the compiler error codes in the passage")

    questions = result.get("questions")
    if not isinstance(questions, list) or len(questions) != 3:
        raise ValueError("expected exactly three questions")

    normalized = set()
    for question in questions:
        if (not isinstance(question, str) or len(question.splitlines()) != 1
                or not 4 <= len(question.split()) <= 22 or not question.endswith("?")):
            raise ValueError("expected standalone questions of 4 to 22 words ending in '?'")
        if re.search(r"\b(?:this|the|above|following) (?:passage|snippet|example|code)\b",
                     question, re.IGNORECASE):
            raise ValueError("question refers back to the supplied material")
        if set(re.findall(r"\bE\d{4}\b", question)) - codes:
            raise ValueError("question introduced a compiler error code absent from the passage")
        normalized.add(tuple(re.findall(r"\w+", question.casefold())))
    if len(normalized) != 3:
        raise ValueError("questions must be distinct")

    return {"label": label.strip(), "questions": [question.strip() for question in questions]}


def generate(record, passage):
    heading = record["heading"] or "(none)"
    prompt = f"{PROMPT}\n\nHeading: {heading}\nPassage:\n{passage}"
    codes = sorted(set(re.findall(r"\bE\d{4}\b", passage)))
    if codes:
        prompt += f"\nInclude these compiler error codes in the label: {', '.join(codes)}."
    else:
        prompt += "\nNo compiler error codes occur in the passage. Do not add any."

    if len(passage.split()) < 35:
        prompt += (
            "\nFor this short fragment, use the specific heading and visible text. "
            "If it only introduces a section, ask about its purpose and where to find the topic."
        )

    lines = [line.strip() for line in passage.splitlines() if line.strip()]
    if sum(line.startswith(("- [", "* [")) for line in lines) > len(lines) / 2:
        prompt += (
            "\nThis is a list of links. Use only visible topic and chapter names. "
            "Ask which topics are listed, how they are grouped, and where to find one. "
            "Do not ask how Rust works when the list gives only chapter titles."
        )
    feedback = ""
    location = f"{record['relative_path']}:{record['start_byte']}"
    for attempt in range(ATTEMPTS):
        options = OPTIONS
        if attempt:
            options = {**OPTIONS, "temperature": min(0.2 + 0.1 * attempt, 0.7), "seed": OPTIONS["seed"] + attempt}

        try:
            response = request("generate", {
                "model": MODEL, "prompt": prompt + feedback, "stream": False, "think": False,
                "format": FORMAT, "options": options,
            })
            if response.get("done_reason") == "length":
                raise ValueError("response reached the token limit")
            generated = validate(json.loads(response["response"]), passage)
            return {**record, **generated}
        except (KeyError, ValueError) as error:
            feedback = f"\n\nCorrect the previous response: {error}."
            print(f"{location}: attempt {attempt + 1}: {error}", file=sys.stderr, flush=True)
        except (OSError, RuntimeError, HTTPException) as error:
            print(f"{location}: attempt {attempt + 1}: {error}", file=sys.stderr, flush=True)
            time.sleep(attempt + 1)

    raise RuntimeError(f"{location}: generation failed after {ATTEMPTS} attempts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="Heading-only corpus.sqlite3")
    parser.add_argument("--out", type=Path, required=True, help="Resumable JSONL label cache")
    args = parser.parse_args()

    models = request("tags")["models"]
    model = next((model for model in models if model["name"] == MODEL), None)
    if model is None:
        parser.error(f"local Ollama model {MODEL} is missing")
    recipe = hashlib.sha256(json.dumps(
        [MODEL, model["digest"], PROMPT, OPTIONS, FORMAT, "context-labels-and-questions-v3"],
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

        count = 0
        failures = 0
        for source, path, start, end, digest, headings, prefix, passage in chunks(args.db):
            heading = " > ".join(json.loads(headings)) or prefix
            key = (source, path, start, end, digest.hex(), heading)
            if key in seen:
                continue

            try:
                row = generate(dict(zip(FIELDS, key)), passage.decode())
            except RuntimeError as error:
                failures += 1
                print(error, file=sys.stderr, flush=True)
                continue
            output.write(json.dumps({**row, "recipe": recipe}, ensure_ascii=False) + "\n")
            output.flush()
            seen.add(key)
            count += 1
            if count == 1 or count % 25 == 0:
                print(f"Generated {count} labels and question sets", flush=True)
        print(f"Generated {count} labels and question sets", flush=True)
        if failures:
            raise SystemExit(f"{failures} records failed. Rerun to retry missing records.")


if __name__ == "__main__":
    main()
