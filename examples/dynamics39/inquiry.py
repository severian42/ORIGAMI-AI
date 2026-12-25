"""Measure the benefit of choosing diagnostic sequences under an endpoint budget."""

import argparse, random, time
from pathlib import Path
from worlds import truth, other, read, sha, write
from origami.evolve.dynamics import _learn, _words, _program, _run


def generate(rng):
    return dict(
        reverse=bool(rng.randrange(2)),
        commands=[
            [
                rng.randrange(2),
                rng.choice([-1, 1]),
                rng.choice([-1, 1]),
                rng.randrange(-1, 2),
                rng.randrange(-1, 2),
            ]
            for _ in range(3)
        ],
    )


def coordinate(spec, w):
    state = (0, 0)
    for c in reversed(w) if spec["reverse"] else w:
        i, a, b, x, y = spec["commands"][c]
        state = (state[i] * a + x, state[1 - i] * b + y)
    return state[0]


def test(out):
    start = time.perf_counter()
    out.mkdir(exist_ok=False)
    rng = random.Random(39780)
    for n, task in enumerate(["route"] * 32 + ["balance"] * 32 + ["other"] * 64):
        spec = generate(rng) if task == "other" else None
        seed = 39100 + n

        def answer(s):
            return int(coordinate(spec, s) > 0) if spec else truth(task, s)

        probes = _words(3, 5)
        extra = [rng.choices(range(3), k=rng.randint(18, 64)) for _ in range(100)]
        trial = dict(task=task, seed=seed, generator=spec)
        if spec:
            # A fresh scalar program in the allowed class need not be identifiable by signs.
            _, r = _learn(3, {s: answer(s) for s in probes})
            trial.update(possible=r["identified"], survivors=r["survivors"])
        else:
            trial["possible"] = True
        for active in (n % 2 == 0, n % 2 != 0):
            code, record = _learn(
                3, {}, ask=answer, budget=20, seed=seed, active=active
            )
            if code is not None:
                if not trial["possible"]:
                    raise ArithmeticError("Impossible certificate")
                prg = _program((0, 1, 2), code)
                for w in probes + extra:
                    result = _run(prg, w)
                    if spec:
                        assert result["coordinate"] == coordinate(spec, w)
                    else:
                        assert result["answer"] == other(task, w)
                record["code"] = code.tolist()
            trial["active" if active else "random"] = record
        write(out / (str(n) + ".json"), trial)
        if n % 16 == 15:
            print(n + 1, round(time.perf_counter() - start, 2), flush=True)
    write(out / "seal.json", {p.name: sha(p) for p in out.glob("*.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    test(p.parse_args().folder)
