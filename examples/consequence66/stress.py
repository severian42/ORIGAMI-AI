"""Four questions belong to the same bank. Rotate the decisive event across all slots."""

import random, sys, runpy, json, time, re
from pathlib import Path
from origami import ConsequenceVerifier, Consequence
from origami.evolve.consequence import _search, _POLICIES, _digest
from data import FIELDS, copa
from study import save


def banks():
    old = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "semantics65" / "data.py")
    )
    ids = [i for i in range(36) if not 16 <= i < 22]
    for bank in range(30):
        rng = random.Random(66350 + bank)
        perm = rng.sample(range(4), 4)
        cases = []
        q = []
        for j, k in enumerate((0, 7, 14, 21)):
            idx = ids[(bank + k) % 30]
            names = old["NAMES"][j]
            ref, _, _, _, inverse, other = old["TABLE"][idx]
            a, b = FIELDS[idx].split("|")[0].split("/")
            sign = bool(rng.randrange(2))
            key = str(perm[j])
            q.append(
                Consequence(
                    key,
                    *([a + ".", b + "."] if sign else [b + ".", a + "."]),
                    context="Consider only " + " and ".join(names) + ".",
                )
            )
            cases.append(
                dict(
                    key=key,
                    sign=sign,
                    family=idx,
                    text=[old["render"](s, names) for s in (ref, inverse, other)],
                )
            )
        rng.shuffle(q)
        for j in range(4):
            left = " ".join(c["text"][0] for c in cases)
            right = " ".join(c["text"][1 + int(k == j)] for k, c in enumerate(cases))
            labels = {
                c["key"]: [c["sign"], c["sign"] ^ (k == j)] for k, c in enumerate(cases)
            }
            yield (left, right, q), dict(bank=bank, slot=j, cases=cases, labels=labels)


def score(reader, args, data):
    panel = reader.measure(*args)

    def check(l, r, q):
        return data["labels"][q.key]

    policies = {k: _search(panel, check, 2, k) for k in _POLICIES}

    def words(s):
        return set(re.findall(r"\w+", s.lower()))

    def gap(a, b):
        return 1 - len(words(a) & words(b)) / len(words(a) | words(b))

    # Knows the four clause boundaries, compares same slots in each text.
    clauses = [s.split(". ") for s in args[:2]]
    gaps = sorted((-gap(a, b), c["key"]) for a, b, c in zip(*clauses, data["cases"]))
    return dict(**data, panel=panel, policies=policies, clause=[key for _, key in gaps])


def run(source, dest, qwen, smol):
    root = Path(dest)
    for name, model in (("qwen", qwen), ("smol", smol)):
        with ConsequenceVerifier(model, backend="mlx") as reader:
            fitted = reader.calibrate(copa(source, "train"))
            if _digest(fitted) != _digest(
                json.loads((root / (name + "-fit.json")).read_text())["calibration"]
            ):
                raise ValueError("Changed fit")
            t = time.perf_counter()
            rows = [score(reader, x, y) for x, y in banks()]
            save(
                root / (name + "-stress.json"),
                dict(rows=rows, seconds=time.perf_counter() - t),
            )
            print(name, len(rows), time.perf_counter() - t, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
