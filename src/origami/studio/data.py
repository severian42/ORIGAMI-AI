"""One public request format, with label-free projections and split checks."""

import json
import hashlib
from pathlib import Path
from collections import defaultdict


def hash_json(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()
    ).hexdigest()


def string(x, key):
    if not isinstance(x, str) or not x.strip() or "<|" in x or "|>" in x:
        raise ValueError(f"Expected nonempty {key} without reserved chat delimiters")
    return x


def sequence(x, key):
    if not isinstance(x, (list, tuple)):
        raise ValueError(f"{key} must be a list")
    return [string(v, key) for v in x]


def request(prompt, choices=(), documents=(), skill="default"):
    opts = sequence(choices, "choices")
    if any(x.strip() != x for x in opts):
        raise ValueError("Remove surrounding whitespace from choices")
    if opts and (
        not 2 <= len(opts) <= 8
        or len({v.strip().casefold() for v in opts}) != len(opts)
    ):
        raise ValueError("Supply 2–8 distinct choices, or omit choices for generation")
    return dict(
        prompt=string(prompt, "prompt"),
        choices=opts,
        documents=sequence(documents, "documents"),
        skill=string(skill, "skill"),
    )


def normalize(text):
    return " ".join(text.casefold().split())


def identity(row):
    return hash_json(
        [normalize(row["prompt"]), sorted(map(normalize, row["documents"]))]
    )


def materialize(data):
    if isinstance(data, (str, Path)):
        text = Path(data).read_text(encoding="utf8")
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, (list, tuple)) or not data:
        raise ValueError("Supply labeled rows as JSON or JSONL")
    return data


def read(data):
    data = materialize(data)
    out = []
    seen = set()
    labels = {}
    skills = {}
    for i, r in enumerate(data):
        if not isinstance(r, dict):
            raise ValueError(f"Invalid row {i}")
        if "text" in r and "prompt" in r and r["text"] != r["prompt"]:
            raise ValueError("Conflicting prompt and text")
        if "docs" in r:
            raise ValueError(
                "Use documents for strings. Use ask_articles for titled documents."
            )
        x = request(
            r.get("prompt", r.get("text")),
            r.get("choices", []),
            r.get("documents", []),
            r.get("skill", "default"),
        )
        ident = r.get("id", str(i))
        if type(ident) not in (str, int):
            raise ValueError("Invalid id")
        x["id"] = string(str(ident), "id")
        if x["id"] in seen:
            raise ValueError(f"Duplicate id {ident}")
        seen.add(x["id"])
        if "group" in r:
            if type(r["group"]) not in (int, str):
                raise ValueError("Invalid group")
            group = "user/" + string(str(r["group"]), "group")
        else:
            group = "row/" + x["id"]
        if skills.setdefault(group, x["skill"]) != x["skill"]:
            raise ValueError("One skill per group required")
        x["group"] = group
        if "answer" in r and "completion" in r and r["answer"] != r["completion"]:
            raise ValueError("Conflicting answer and completion")
        a = r.get("answer", r.get("completion"))
        if x["choices"]:
            if isinstance(a, str) and a in x["choices"]:
                a = x["choices"].index(a)
            if type(a) != int or not 0 <= a < len(x["choices"]):
                raise ValueError(f"Invalid answer for {ident}")
            label = x["choices"][a]
        else:
            label = string(a, "answer")
        if labels.setdefault(identity(x), label) != label:
            raise ValueError("Conflicting answers for identical input")
        x["answer"] = a
        out.append(x)
    return out


def marks(rows):
    return set(
        [identity(x) for x in rows]
        + [hash_json(x["group"]) for x in rows if x["group"].startswith("user/")]
    )


def separate(rows, history):
    overlap = marks(rows).intersection(history)
    if overlap:
        raise ValueError("Overlapping example or explicit group across data splits")
    return sorted(marks(rows).union(history))


def groups(rows):
    values = defaultdict(list)
    for r in rows:
        values[r["group"]].append(r)
    return list(values.values())


def aligned(rows):
    for block in groups(rows):
        if any(r["choices"] != block[0]["choices"] for r in block):
            raise ValueError(
                "Keep choices and their order aligned within each training group"
            )
