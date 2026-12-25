"""Evaluator side. Never imported by the discovery worker."""

import json, random, hashlib
from itertools import combinations

KINDS = ("single", "pair", "triple", "boolean", "dual", "redundant")
CHANNELS = list("abcdefgh")
ABC = "uvw"


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, separators=(",", ":"), sort_keys=True, allow_nan=False)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def generate(seed, count=12):
    rng = random.Random(seed)
    rows = []
    # Balanced three-input truth tables, every argument necessary. Exclude parity.
    masks = []
    for indices in combinations(range(1, 8), 4):
        t = [int(i in indices) for i in range(8)]
        if t == [0, 1, 1, 0, 1, 0, 0, 1]:
            continue
        if all(any(t[i] != t[i ^ (1 << j)] for i in range(8)) for j in range(3)):
            masks.append(t)
    for kind in (*KINDS, "null", "delayed"):
        for j in range(count if kind in KINDS else 4):
            n = 4 + j % 7
            # A cyclic move reaches every hidden state. Two arbitrary maps
            # introduce order effects, including non-injective transitions.
            maps = [
                [(x + 1) % n for x in range(n)],
                [rng.randrange(n) for _ in range(n)],
                (
                    [rng.randrange(n)] * n
                    if j % 3 == 0
                    else [rng.randrange(n) for _ in range(n)]
                ),
            ]
            outputs = [i % 2 for i in range(n)]
            rng.shuffle(outputs)
            if kind == "dual":
                m = 2 + j % 4
                n = 2 * m
                maps = [
                    [x ^ 1 for x in range(n)],
                    [(x + 2) % n for x in range(n)],
                    [(x % 2) + 2 * ((m - 1 - x // 2) % m) for x in range(n)],
                ]
                outputs = [x % 2 for x in range(n)]
            task = [i % 2 for i in range(n)]
            rng.shuffle(task)
            rng.shuffle(maps)
            ports = rng.sample(CHANNELS, len(CHANNELS))
            fees = [1] * 6 + [2] * 2
            rng.shuffle(fees)
            if kind == "redundant":
                fees = [2 if i in ports[:2] else 1 for i in CHANNELS]
            rows.append(
                dict(
                    kind=kind,
                    n=n,
                    ports=ports,
                    fees=fees,
                    signals=outputs,
                    maps=maps,
                    task=task,
                    table=rng.choice(masks),
                    seed=rng.getrandbits(64),
                )
            )
    rng.shuffle(rows)
    return rows


def state(s, w, z=0):
    for j in w:
        z = s["maps"][j][z]
    return z


def label(s, w):
    return s["task"][state(s, w)] ^ int(s["kind"] == "delayed" and len(w) > 28)


def scan(s, z, noise, rng):
    a, b, c, d, *rest = [rng.randrange(2) for _ in range(8)]
    x = s["signals"][z] ^ int(rng.random() < noise)
    y = int(z // 2 == 0) ^ int(rng.random() < noise)
    kind = s["kind"]
    if kind == "single":
        a = x
    elif kind in ("pair", "dual", "redundant", "delayed"):
        b = x ^ a
        if kind == "dual":
            d = c ^ y
        if kind == "redundant":
            d = c ^ x
    elif kind == "triple":
        c = x ^ a ^ b
    elif kind == "boolean":
        val = rng.choice([i for i, bit in enumerate(s["table"]) if bit == x])
        a, b, c = [(val >> j) & 1 for j in range(3)]
    return dict(zip(s["ports"], [a, b, c, d, *rest]))


def observe(s, w, n, noise, *, origin=0, offset=False):
    # The same word, start and repeat get the same draw across policies.
    z = state(s, w, origin)
    rng = random.Random(repr((s["seed"], tuple(w), n, origin)))
    if offset:
        # Independent simultaneous samples per port preserve the marginal laws.
        return {key: scan(s, z, noise, rng)[key] for key in CHANNELS}
    return scan(s, z, noise, rng)
