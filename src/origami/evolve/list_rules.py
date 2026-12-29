"""Small, closed grammar for two integer columns. Never evaluate source strings."""

from itertools import product
from types import MappingProxyType
from .investigator import _bounded

_ORDERS = (
    "primary",
    "dict.fromkeys(primary)",
    "reversed(primary)",
    "sorted(primary)",
    "sorted(set(primary))",
)
_COUNTS = (
    "1",
    "P",
    "Q",
    "max(1, Q)",
    "min(P, Q)",
    "max(P, Q)",
    "P * Q",
    "P + Q",
    "abs(P - Q)",
    "int(Q > 0)",
    "int(Q == 0)",
    "max(0, P - Q)",
    "max(0, Q - P)",
)


def _predict(rule, x):
    side, order, op = rule
    a, b = x[:: 1 if side == 0 else -1]
    stream = (a, dict.fromkeys(a), a[::-1], sorted(a), sorted(set(a)))[order]
    out = []
    for v in stream:
        p, q = a.count(v), b.count(v)
        n = (
            1,
            p,
            q,
            max(1, q),
            min(p, q),
            max(p, q),
            p * q,
            p + q,
            abs(p - q),
            int(q > 0),
            int(q == 0),
            max(0, p - q),
            max(0, q - p),
        )[op]
        if n + len(out) > 256:
            return None
        out.extend([v] * n)
    return out


def _emit(rule):
    side, order, op = rule
    a, b = ("a", "b") if side == 0 else ("b", "a")
    expr = _COUNTS[op].replace("P", a + ".count(key)").replace("Q", b + ".count(key)")
    stream = _ORDERS[order].replace("primary", a)
    return (
        f"def run(a, b):\n    rows = []\n    for key in {stream}:\n"
        f"        rows.extend([key] * ({expr}))\n    return rows\n"
    )


def build(observations, max_items):
    _bounded(max_items, 2, 5, "max_items")
    if type(observations) is not list or not 1 <= len(observations) <= 32:
        raise ValueError("Supply 1 to 32 known observations")
    for row in observations:
        if type(row) is not dict or set(row) != {"a", "b", "y"}:
            raise ValueError("Each row must contain a, b and y")
        for k, v in row.items():
            if (
                type(v) is not list
                or not (0 if k == "y" else 1) <= len(v) <= (256 if k == "y" else 16)
                or any(type(i) is not int or abs(i) > 1000000 for i in v)
            ):
                raise ValueError("Expected bounded lists of integer keys")
    probes = {}
    for size in range(2, max_items + 1):
        for cut in range(1, size):
            for row in product(range(3), repeat=size):
                probes[f"q{len(probes):04d}"] = (row[:cut], row[cut:])
    costs = {k: len(a) + len(b) for k, (a, b) in probes.items()}
    sources = {}
    profiles = {}
    for rule in product(range(2), range(len(_ORDERS)), range(len(_COUNTS))):
        if not all(_predict(rule, (r["a"], r["b"])) == r["y"] for r in observations):
            continue
        side, order, op = rule
        name = "/".join(
            ("ab"[side], ("input", "unique", "reverse", "sorted", "set")[order], _COUNTS[op])
        )
        sources[name] = _emit(rule)
        profiles[name] = {key: _predict(rule, x) for key, x in probes.items()}
    return profiles, costs, MappingProxyType(probes), MappingProxyType(sources)
