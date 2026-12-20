"""Local prompt-completion data, explicit split boundaries."""

import hashlib, json, unicodedata
from pathlib import Path
from collections import Counter
import numpy as np


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def read(path):
    rows = []
    with Path(path).open(encoding="utf8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            if not isinstance(r, dict):
                raise ValueError(f"Expected a JSON object on line {i}")
            rows.append(r)
    if not rows:
        raise ValueError(f"Empty file {path}")
    return rows


def validate(parts):
    seen = {}
    groups = {}
    by = {}
    for name, rows in parts.items():
        field = "source" if name == "train" else "skill"
        c = Counter()
        for j, r in enumerate(rows, 1):
            for f in ("prompt", "completion", field):
                if not isinstance(r.get(f), str) or not norm(r[f]):
                    raise ValueError(f"Missing text field {f} in {name} row {j}")
            key = norm(r["prompt"])
            if key in seen:
                raise ValueError(
                    f"Repeated normalized prompt at {name} row {j} and {seen[key]}"
                )
            seen[key] = f"{name} row {j}"
            if "group" in r:
                if not isinstance(r["group"], str) or not norm(r["group"]):
                    raise ValueError("Invalid group")
                if groups.setdefault(norm(r["group"]), name) != name:
                    raise ValueError("Group crosses splits")
            c[r[field]] += 1
        by[name] = dict(sorted(c.items()))
    if not 2 <= len(by["train"]) <= 6:
        raise ValueError("Need 2–6 training sources")
    for key in by:
        if key not in ("train", "probe") and set(by[key]) != set(by["probe"]):
            raise ValueError(f"Skill set in {key} differs from probe")
    return by


def load(data, include_test=True, train_only=False):
    names = ["train", "probe", "gate"] + (["test"] if include_test else [])
    if train_only:
        names = ["train"]
    parts = {k: read(Path(data) / (k + ".jsonl")) for k in names}
    counts = validate(parts)
    hashes = {
        k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
        for k, v in parts.items()
    }
    return parts, dict(counts=counts, sha256=hashes)


def prepare(path, out, seed=42):
    """Split independent rows within each (source,skill) stratum."""
    strata = {}
    for r in read(path):
        if "group" in r:
            raise ValueError("Provide four group-disjoint files for grouped data")
        if not all(
            isinstance(r.get(k), str) and norm(r[k]) for k in ("source", "skill")
        ):
            raise ValueError("Every input row needs source and skill")
        strata.setdefault((r["source"], r["skill"]), []).append(r)
    rng = np.random.default_rng(seed)
    parts = dict(train=[], probe=[], gate=[], test=[])
    for k, rows in sorted(strata.items()):
        if len(rows) < 8:
            raise ValueError(
                f"Need >=8 rows per stratum or supply your own splits: {k}"
            )
        rng.shuffle(rows)
        m = max(1, len(rows) // 8)
        for name, block in zip(
            parts, (rows[3 * m :], rows[:m], rows[m : 2 * m], rows[2 * m : 3 * m])
        ):
            parts[name].extend(block)
    counts = validate(parts)
    d = Path(out)
    d.mkdir(exist_ok=True, parents=True)
    if any(d.iterdir()):
        raise ValueError("Use an empty output directory")
    for name, rows in parts.items():
        rng.shuffle(rows)
        (d / (name + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf8",
        )
    return counts
