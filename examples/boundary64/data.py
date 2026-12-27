"""Factorial transfer test. The learner receives only rendered texts and requested reviews."""

import itertools, json, random, hashlib, argparse, unicodedata, re
from pathlib import Path

BANK = [(25, 46), (33, 64), (11, 58), (37, 42), (6, 61), (54, 19)]
CLINC = [(23, 59), (46, 90), (50, 82), (31, 68), (43, 77), (37, 70)]
TYPES = ("wording", "rule", "exception")
NAMES = [
    "copper",
    "ivory",
    "cedar",
    "silver",
    "maple",
    "indigo",
    "pearl",
    "coral",
    "amber",
    "olive",
    "rose",
    "slate",
]
CUES = [
    ("regular", "urgent"),
    ("paper", "digital"),
    ("monthly", "weekly"),
    ("indoor", "outdoor"),
    ("private", "public"),
    ("summer", "winter"),
]
ALIAS = [
    ("ordinary", "pressing"),
    ("printed", "electronic"),
    ("every month", "every week"),
    ("inside", "outside"),
    ("confidential", "open"),
    ("warm season", "cold season"),
]


def key(s):
    return re.sub("[^a-z0-9]+", "", unicodedata.normalize("NFKC", s).lower())


def generate(bank, clinc, out, *, directional=False):
    import pyarrow.parquet as pq

    out.mkdir(parents=True, mode=0o700)
    used = set()
    data = []
    scores = []
    sources = {}
    for tag, root, field, ids in [
        ("bank", bank, "label", [(0, 39), (3, 45), (16, 51)] if directional else BANK),
        (
            "clinc",
            clinc,
            "intent",
            [(2, 41), (6, 34), (17, 49)] if directional else CLINC,
        ),
    ]:
        pools = []
        for part in ["train", "test"]:
            (f,) = root.glob(part + "*.parquet")
            sources[tag + part] = hashlib.sha256(f.read_bytes()).hexdigest()
            buf = {}
            for x in pq.read_table(f).to_pylist():
                text = " ".join(x["text"].split())
                if (
                    x[field] in sum(ids, ())
                    and 4 <= len(key(text))
                    and len(text) <= 206
                    and key(text) not in used
                ):
                    buf.setdefault(x[field], []).append(text)
                    used.add(key(text))
            for k, v in buf.items():
                random.Random(6400 + k).shuffle(v)
            pools.append(buf)
        for pair in ids:
            i = len(data)
            rng = random.Random((65481 if directional else 64027) + i)
            order = list(itertools.permutations(TYPES))[i % 6]
            x = list(range(6))
            rng.shuffle(x)
            # First four factors belong to the request. Last two vary between its contexts.
            signs = [rng.randrange(2) for _ in x]
            a, b = rng.sample(NAMES, 2)
            direction = directional or i % 3 == 1

            def effect(kind, bits):
                if kind == "rule":
                    return bits[0] == signs[0] and bits[1] == signs[1]
                if kind == "exception":
                    return bits[2] == signs[2] and bits[4] == signs[4]
                return False

            def render(text, bits, style, variant="standard"):
                words = ALIAS if variant == "synonyms" else CUES
                fields = [words[x[j]][v] for j, v in enumerate(bits)]
                if direction:
                    for idx in (0, 2):
                        z, w = (a, b) if idx == 0 else ("east", "west")
                        if bits[idx]:
                            z, w = w, z
                        if variant == "synonyms":
                            fields[idx] = f"{w} after {z}"
                        else:
                            fields[idx] = f"{z} before {w}"
                indices = list(range(6))
                random.Random(713 + i + 97 * style).shuffle(indices)
                if variant == "reordered":
                    indices = indices[::-1]
                suff = ", ".join(fields[k] for k in indices)
                if variant == "reordered":
                    return f"Details ({suff}). Message follows. {text}"
                return (
                    f"{text} Details are {suff}.",
                    f"Please handle this. {text} Conditions include {suff}.",
                    f"Customer message: {text} Current details: {suff}.",
                    f"Request received: {text} Apply these conditions: {suff}.",
                )[style]

            train, test = (list(zip(*[v[h] for h in pair])) for v in pools)
            if len(train) < 68 or len(test) < 8:
                raise ValueError((pair, len(train), len(test)))
            original = [
                [render(p, [rng.randrange(2) for _ in x], 0) for p in row]
                for row in train[:20]
            ]
            grid = list(itertools.product(range(2), repeat=4))

            def group(payload):
                tr = list(payload)
                rng.shuffle(tr)
                return [
                    (tr[k], u + v, k)
                    for k, u in enumerate(grid)
                    for v in itertools.product(range(2), repeat=2)
                ]

            def units(pairs):
                return [(p, y) for row in pairs for y, p in enumerate(row)]

            steps = []
            for t, kind in enumerate(order):

                def row(source, bits, g):
                    text, y = source
                    was = y ^ sum(effect(k, bits) for k in order[:t]) % 2
                    now = was ^ effect(kind, bits)
                    return [
                        render(text, bits, t),
                        render(text, bits, t + 1),
                        was,
                        now,
                        g,
                    ]

                candidates = [
                    row(*p) for p in group(units(train[20 + 16 * t : 28 + 16 * t]))
                ]
                # A disjoint 16-case qualification sample with all four causal factor combinations.
                check = []
                vals = units(train[28 + 16 * t : 36 + 16 * t])
                rng.shuffle(vals)
                for g, (u, v, w, z) in enumerate(grid):
                    check.append(
                        row(
                            vals[g], (u, v, w, rng.randrange(2), z, rng.randrange(2)), g
                        )
                    )
                rng.shuffle(candidates)
                rng.shuffle(check)
                steps.append(
                    dict(
                        pool=[r[:4] for r in candidates], checks=[r[:4] for r in check]
                    )
                )
                # Keep structure and change type out of the adaptation file.
                if t == 0:
                    truth = []
                truth.append(dict(kind=kind, groups=[r[4] for r in candidates]))
            held = group(units(test[:8]))
            rng.shuffle(held)

            def audit(variant):
                return [
                    dict(
                        text=[render(s, bits, t, variant) for t in range(4)],
                        base=y,
                        flips=[int(effect(k, bits)) for k in order],
                    )
                    for (s, y), bits, g in held
                ]

            data.append(dict(source=original, steps=steps))
            scores.append(
                dict(
                    events=truth,
                    family=tag,
                    directional=direction,
                    tests={v: audit(v) for v in ["standard", "reordered", "synonyms"]},
                )
            )
    for f, d in [("learn", data), ("external", scores), ("sources", sources)]:
        (out / (f + ".json")).write_text(json.dumps(d, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ["bank", "clinc", "out"]:
        p.add_argument(n, type=Path)
    p.add_argument("--directional", action="store_true")
    generate(**vars(p.parse_args()))
