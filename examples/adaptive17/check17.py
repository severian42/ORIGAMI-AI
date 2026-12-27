"""Independent stdlib replay from measured logits, gaps and saved coefficients."""

from pathlib import Path
from math import tanh, fsum, exp, hypot
from statistics import mean
from collections import Counter, defaultdict
import sys, hashlib, json, re


def hashed(d):
    return hashlib.sha256(
        json.dumps(d, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def read(f):
    z = json.loads(f.read_bytes())
    if z.pop("checksum") != hashed(z):
        raise ValueError("Record changed")
    return z


def orientation(lines):
    a, b = [s[1:] for s in lines]
    assert a != b
    return 1 if a < b else -1


def channels(lines, bank):
    g = bank["gaps"]
    sign = orientation(lines)

    def v(s, t, r, l):
        i = s * 8 + t * 4 + r * 2
        return (g[i][l] - g[i + 1][l]) * sign / 2

    def d(s, r, l):
        return v(s, 0, r, l) - v(s, 1, r, l)

    def contrast(s, l):
        return (d(s, 0, l) + d(s, 1, l)) / 2

    last = [contrast(s, 3) for s in (0, 1)]
    active = [(v(s, 0, 0, 3) + v(s, 0, 1, 3)) / 2 for s in (0, 1)]
    middle = [(contrast(s, 1) + contrast(s, 2)) / 2 for s in (0, 1)]
    traj = [mean([contrast(s, l) for l in (1, 2, 3)]) for s in (0, 1)]
    shift = [(d(s, 0, 3) - d(s, 1, 3)) / 2 for s in (0, 1)]
    null = mean(abs(v(s, 1, r, 3)) for s in (0, 1) for r in (0, 1))
    bias = mean(abs(g[i][3] + g[i + 1][3]) / 2 for i in [0, 2, 8, 10])
    a, b, c, d1, e, f = map(sum, bank["likelihood"])
    u, w = sign * (a - b), sign * ((c - d1) - (e - f))
    readings = [*last, *traj, u, w]
    floor = (
        min(readings)
        if min(readings) > 0
        else max(readings) if max(readings) < 0 else 0.0
    )
    x = bank["features"]
    raw = [
        mean(active),
        mean(last),
        mean(traj),
        floor,
        u,
        w,
        (u + w) / 2,
        x[0],
        x[1],
        x[26] if len(x) > 26 else 0.0,
    ]
    vals = [
        tanh(s / k) for s, k in zip(raw, [1, 0.75, 0.5, 0.25, 4, 4, 4, 0.3, 0.4, 0.15])
    ]
    c = [
        abs(last[0] - last[1]),
        mean(map(abs, shift)),
        null,
        bias,
        mean(abs(last[i] - contrast(i, 1)) for i in [0, 1]),
        hypot(*last) / (0.25 + hypot(*shift)),
        abs(u - w) / 6,
    ]
    return vals, c, last + middle + active


def reconstruct(p, bank, cfg, row):
    lines = p.split("\n")[:2]
    original = bank["native"]["text"]
    assert original == row["native"] and row["pair"] == [s[0] for s in lines]
    if not row["readings"]:
        assert not row["valid"] or row["reason"] in {"position", "uncertain_clause"}
        assert row["output"]["adaptive"] == original
        return 0
    b = 1 if lines[0][0] == original else -1
    vals, c, d = channels(lines, bank)
    if bank["short"]:
        shorter = []
        for t in lines:
            a = re.split(
                r"\s+(?:while|although|whereas|because|when|even though|despite|but|unless|after|before)\s+",
                t,
                1,
                flags=re.I,
            )[0]
            shorter.append(t if t == a else a.rstrip(" ,:;") + ".")
        sub = channels(shorter, bank["short"])[0]
        vals = [min([a, v], key=abs) if a * v > 0 else 0.0 for a, v in zip(vals, sub)]
    f, g = bank["native"]["scores"]
    gap = (f - g) / 2
    c = list(map(tanh, [abs(gap)] + c))
    d = [tanh(gap), b] + list(map(tanh, d))
    trust = []
    for j, (value, name) in enumerate(zip(vals, cfg["channels"], strict=True)):
        actual = row["readings"][name]
        assert abs(actual["evidence"] - value) < 1e-8
        if value == 0:
            assert actual["trust"] is None
            trust.append(None)
            continue
        sign = 1 if value > 0 else -1
        x = (
            [1, abs(value)]
            + [sign * t for t in vals + d]
            + c
            + [abs(value) * t for t in c]
        )
        x.extend([sign * mean(vals), mean([float(sign * t > 0) for t in vals])])
        dot = fsum(a * y for a, y in zip(cfg["beta"][j], x, strict=True))
        trust.append(1 / (1 + exp(-min(32, max(-32, dot)))))
        assert abs(trust[-1] - actual["trust"]) < 1e-8
    back = max([0.65] + [trust[i] for i, v in enumerate(vals) if v * b > 0])
    pos = [i for i, v in enumerate(vals) if v * b < 0]
    eligible = len({int(i > 3) + int(i > 6) for i in pos}) >= 2
    score = max(trust[i] for i in pos) - back + 0.65 if eligible else 0.0
    assert abs(score - row["score"]) < 1e-8
    try_edit = score > cfg["threshold"]
    assert row["flags"]["adaptive"] == try_edit
    target = lines[int(b == 1)][0]
    assert bank["dose"] == -18 * b
    for method, branch in [
        ("adaptive", "edited"),
        ("rotation", "rotation"),
        ("direct", None),
    ]:
        changed = try_edit and (branch is None or bank[branch]["text"] == target)
        assert row["output"][method] == (target if changed else original)
    return 1


def run(root, key):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    test = read(root / "test.json")["rows"]
    bank = read(root / f"{key}-test-bank.json")
    assert bank["inputs"] == hashed([r["prompt"] for r in test])
    for prefix in (key, key + "-warm"):
        final = read(root / f"{prefix}-results.json")
        policy = read(root / f"{prefix}-adaptive.json")
        assert final["policy"] == hashed(policy) and final["inputs"] == hashed(test)
        assert policy["state"] == bank["state"] == final["state"]
        scores = Counter()
        count = 0
        for case, r, q in zip(test, bank["rows"], final["predictions"], strict=True):
            assert r["prompt"] == hashed(case["prompt"]) and case["answer"] == q["gold"]
            count += reconstruct(case["prompt"], r, policy, q)
            if case["task"] not in {"paws", "copa", "squad"}:
                continue
            old = r["native"]["text"]
            new = q["output"]["adaptive"]
            if old != new:
                assert old in "AB" and new in "AB"
                scores["fixes" if case["answer"] == new else "harm"] += 1
        for k in ("fixes", "harm"):
            assert scores[k] == final["summary"]["new"]["totals"]["adaptive"][k]
        print(
            prefix,
            len(test),
            "answers checked,",
            count,
            "readout tables reconstructed",
            dict(scores),
        )


if __name__ == "__main__":
    for k in ("qwen", "smol"):
        run(Path(sys.argv[1]), k)
