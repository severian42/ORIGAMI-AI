"""Private side of the challenge. Never imported by the identification engine."""

import json, hashlib, fnmatch, math, random
from pathlib import Path

SYMBOLS = ("u", "v", "w")


def save(f, v):
    with f.open("x") as p:
        json.dump(v, p, sort_keys=True, allow_nan=False)


def read(f):
    return json.loads(f.read_text())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def generate():
    rng = random.Random(4108391)
    specs = []
    for j in range(20):
        n = 3 + (j % 10)
        maps = [[(i + 1) % n for i in range(n)], [rng.randrange(n) for _ in range(n)]]
        maps.append(
            [rng.randrange(n)] * n
            if j % 2 == 0
            else [rng.randrange(n - 1) for _ in range(n)]
        )
        rng.shuffle(maps)
        labels = [i % 2 for i in range(n)]
        rng.shuffle(labels)
        specs.append(dict(kind="finite", n=n, maps=maps, labels=labels))
    for j in range(16):
        n = 1 + j % 4
        ops = []
        for i in range(3):
            matrix = []
            for q in range(n):
                v = [rng.uniform(-1, 1) for _ in range(n)]
                matrix.append([0.88 * t / sum(map(abs, v)) for t in v])
            if i == 1 and j % 3 == 0:
                matrix = [[0] * n for _ in range(n)]
            ops.append([matrix, [rng.uniform(-0.8, 0.8) for _ in range(n)]])
        specs.append(dict(kind="affine", n=n, ops=ops))
    for j in range(16):
        n = 1 + j % 2
        ops = []
        for i in range(3):
            coeff = []
            for q in range(n):
                linear = [rng.uniform(-0.35, 0.35) / n for _ in range(n)]
                curve = (
                    [
                        rng.choice([-1, 1]) * rng.uniform(0.25, 0.46) / n
                        for _ in range(n)
                    ]
                    if i != 0
                    else [0] * n
                )
                coeff.append([rng.uniform(-0.46, 0.46), linear, curve])
            if i == 2 and j % 4 < 2:
                coeff = [[rng.uniform(-0.65, 0.65), [0] * n, [0] * n] for _ in range(n)]
            ops.append(coeff)
        rng.shuffle(ops)
        specs.append(dict(kind="nonlinear", n=n, ops=ops))
    for j in range(12):
        ops = [
            [
                rng.randrange(2),
                rng.choice([-1, 1]),
                rng.choice([-1, 1]),
                rng.randrange(-1, 2),
                rng.randrange(-1, 2),
            ]
            for _ in range(3)
        ]
        specs.append(dict(kind="grid", n=2, ops=ops, reverse=bool(j % 2)))
    for pattern in ["*uv*", "*u?v", "*[uw]v?", "*vv*ww*", "*u[!w]?w", "*wuv*"]:
        specs.append(dict(kind="glob", pattern=pattern))
    for delayed in (False, True):
        specs.append(dict(kind="twin", delayed=delayed))
    rng.shuffle(specs)
    return specs


def target(s, w):
    k = s["kind"]
    if k == "finite":
        i = 0
        for a in w:
            i = s["maps"][a][i]
        return s["labels"][i]
    if k == "glob":
        return int(fnmatch.fnmatchcase("".join(SYMBOLS[i] for i in w), s["pattern"]))
    if k == "twin":
        return int(bool(w and w[-1] == 1)) ^ int(s["delayed"] and len(w) > 32)
    if k == "grid":
        x = y = 0
        for a in w[::-1] if s["reverse"] else w:
            swap, u, v, i, j = s["ops"][a]
            if swap:
                x, y = y, x
            x, y = u * x + i, v * y + j
        return int(x > 0)
    v = [0.0] * s["n"]
    for a in w:
        if k == "affine":
            mat, bias = s["ops"][a]
            v = [b + sum(x * t for x, t in zip(row, v)) for b, row in zip(bias, mat)]
        elif k == "nonlinear":
            v = [
                b + sum(x * t + y * t * t for x, y, t in zip(l, c, v))
                for b, l, c in s["ops"][a]
            ]
        else:
            raise ValueError("Unknown fixture")
    return v[0]


def response(s, word, noise, serial, repetition):
    y = target(s, word)
    if not noise:
        return y
    key = repr((serial, tuple(word), repetition)).encode()
    rng = random.Random(hashlib.sha256(key).digest())
    if s["kind"] in ("finite", "grid", "glob", "twin"):
        return int(y) ^ int(rng.random() < 0.1)
    return y + rng.gauss(0, 0.01)
