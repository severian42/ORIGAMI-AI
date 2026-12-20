"""Common input contract for scoring, training and planning."""

from pathlib import Path
import json, hashlib
import numpy as np


def rows(data, *, labels=True):
    if isinstance(data, (str, Path)):
        with Path(data).open(encoding="utf8") as f:
            data = [json.loads(line) for line in f if line.strip()]
    if isinstance(data, dict):
        data = [data]
    out = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Expected an object at row {i}")
        r = dict(item)
        r.setdefault("skill", "default")
        r.setdefault("id", str(i))
        r["id"] = str(r["id"])
        r["group"] = str(r.get("group", r["id"]))
        for key in ("prompt", "skill", "group", "id"):
            if not isinstance(r.get(key), str) or not r[key].strip():
                raise ValueError(f"Invalid {key} at row {i}")
        for key in ("choices", "documents"):
            a = r.setdefault(key, [])
            if not isinstance(a, (tuple, list)) or not all(
                isinstance(x, str) and x.strip() for x in a
            ):
                raise ValueError(f"Invalid {key} at row {i}")
        c = r["choices"]
        if c and (not 2 <= len(c) <= 8 or len(set(c)) != len(c)):
            raise ValueError("Supply 2–8 different choices")
        if labels:
            y = r.get("answer", r.get("completion"))
            if c and isinstance(y, str) and y in c:
                y = c.index(y)
            if (c and (type(y) != int or not 0 <= y < len(c))) or (
                not c and (not isinstance(y, str) or not y.strip())
            ):
                raise ValueError(f"Invalid answer at row {i}")
            r["answer"] = y
        out.append(r)
    if not out or len({x["id"] for x in out}) != len(out):
        raise ValueError("Expected nonempty dataset and unique IDs")
    return out


def identity(r):
    key = [
        " ".join(r["prompt"].split()).casefold(),
        sorted(r["documents"]),
        sorted(r["choices"]),
    ]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def distinct(*parts):
    seen = set()
    for part in parts:
        keys = {identity(r) for r in part}
        if keys & seen:
            raise ValueError("The same example occurs in multiple splits")
        seen.update(keys)


def render(r, docs=(), shift=0):
    pre = "".join(f'[{j+1}] {x["text"]}\n' for j, x in enumerate(docs))
    c = r["choices"]
    if not c:
        return pre + r["prompt"]
    perm = np.roll(np.arange(len(c)), -shift)
    opts = "\n".join(f"{chr(65+i)}. {c[j]}" for i, j in enumerate(perm))
    return pre + r["prompt"].rstrip() + "\n" + opts + "\nAnswer:"


def softmax(a):
    a = np.asarray(a, float)
    m = np.exp(a - a.max(axis=-1, keepdims=True))
    return m / m.sum(axis=-1, keepdims=True)
