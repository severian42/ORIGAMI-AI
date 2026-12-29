"""Group application evidence without granting the model authority over truth."""

from __future__ import annotations
import hashlib, json, unicodedata
from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
import numpy as np

ROLES = ("teach", "practice", "dev", "check", "protect")


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            allow_nan=False,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def clean(x):
    if not isinstance(x, str) or not x.strip() or len(x) > 6000:
        raise ValueError("Expected bounded nonempty text")
    return x


def key(text):
    return digest(
        " ".join(unicodedata.normalize("NFKC", clean(text)).casefold().split())
    )


def binary(x):
    if type(x) is bool:
        return ("no", "yes")[x]
    if x not in ("yes", "no"):
        raise ValueError("Expected a yes/no verdict")
    return x


def bounded(rows, limit):
    rows = list(islice(iter(rows), limit + 1))
    if not 0 < len(rows) <= limit:
        raise ValueError(f"Supply 1 to {limit} records")
    return rows


def compile_experience(rows, *, adapt=None, seed=11):
    """Compile paired records or flat corrections from an iterable such as a Dataset.

    Supply a row adapter for domain-specific counterfactual construction. Missing
    roles are assigned by whole group within skill. Do not include the test set.
    """
    groups = {}
    for raw in bounded(rows, 4096):
        row = adapt(raw) if adapt else raw
        if not isinstance(row, dict):
            raise ValueError("Map each event to a record")
        skill, group = clean(row.get("skill")), clean(row.get("group"))
        role = row.get("role")
        if role is not None and role not in ROLES:
            raise ValueError("Never pass evaluation data to the compiler")
        g = groups.setdefault(
            group, dict(skill=skill, group=group, role=role, cases=[])
        )
        if (skill, role) != (g["skill"], g["role"]):
            raise ValueError("Group crosses a skill or split")
        for c in bounded(row.get("cases", [row]), 2):
            if "messages" in c:
                prompts = [m["content"] for m in c["messages"] if m["role"] == "user"]
                if len(prompts) != 1:
                    raise ValueError(
                        "Map multi-turn conversations to a self-contained prompt first"
                    )
                p = prompts[0]
            else:
                p = c.get("prompt", c.get("request"))
            if "document" in c:
                p = clean(c["document"]) + "\n" + clean(p)
            answer = binary(c.get("correction", c.get("outcome", c.get("answer"))))
            g["cases"].append(dict(prompt=clean(p), answer=answer))
    if len({key(g) for g in groups}) != len(groups):
        raise ValueError("Overlapping group names")
    seen = set()
    by_skill = defaultdict(list)
    for g in groups.values():
        if len(g["cases"]) != 2 or {c["answer"] for c in g["cases"]} != {"yes", "no"}:
            raise ValueError("Require a pair with opposite verified answers")
        for c in g["cases"]:
            k = key(c["prompt"])
            if k in seen:
                raise ValueError("Repeated prompt")
            seen.add(k)
        by_skill[g["skill"]].append(g)
    for pairs in by_skill.values():
        if any(g["role"] is None for g in pairs):
            if len(pairs) < 4 or any(g["role"] is not None for g in pairs):
                raise ValueError(
                    "Auto split needs four or more complete groups with no assigned roles"
                )
            for i, g in enumerate(
                sorted(pairs, key=lambda v: digest([seed, v["group"]]))
            ):
                g["role"] = ("teach", "practice", "dev", "check")[i % 4]
    return list(groups.values())


def feature(value):
    x, s, other = value
    x, s = np.array(x, dtype=float, copy=True), np.array(s, dtype=float, copy=True)
    if (
        x.ndim != 1
        or not 1 <= x.size <= 65536
        or s.shape != (2,)
        or not np.isfinite(s).all()
        or not np.isfinite(float(other))
    ):
        raise ValueError("Invalid features or scores")
    length = np.linalg.norm(x)
    if not 0 < length < np.inf:
        raise ValueError("Invalid feature norm")
    return x / length, s, float(other)


@dataclass(frozen=True)
class Pair:
    group: str
    skill: str
    role: str
    x: np.ndarray
    base: np.ndarray
    sign: np.ndarray


def authorize(rows, verify):
    """Check both directions, including rejection of the opposite answer."""
    for g in rows:
        for c in g["cases"]:
            p, a = c["prompt"], c["answer"]
            if (
                verify(p, a) is not True
                or verify(p, "no" if a == "yes" else "yes") is not False
            ):
                raise ValueError("Unverified or ambiguous evidence")


def prepare(rows, read, verify):
    authorize(rows, verify)
    pairs = []
    for g in rows:
        features = [feature(read(c["prompt"])) for c in g["cases"]]
        pairs.append(
            Pair(
                g["group"],
                g["skill"],
                g["role"],
                np.stack([f[0] for f in features]),
                np.array([s[1] - s[0] for _, s, _ in features]),
                np.array([1 if c["answer"] == "yes" else -1 for c in g["cases"]]),
            )
        )
    return pairs
