"""Second study only. Seal all methods before opening assignment truth."""

from pathlib import Path
from time import perf_counter
import argparse, numpy as np
from data38 import TASKS, sha, read, write
from lock38 import panel, MODELS, check, strings, text_features, nuisance
from origami.evolve.crossed import (
    fit_grid,
    compile_grid,
    _target,
    interaction,
    _direct,
    _grid,
    _recipes,
    _rank,
    check_grid,
    _odd,
    BASE,
    EXTRA,
    CONTEXT,
)
from origami.evolve.contextual import _classify, STATIC


def lexical(tr, dr, t, d):
    stop = nuisance(tr)
    tic = perf_counter()
    options = []
    store = {}
    for m in (
        "ngrams",
        "position",
        "relative",
        "matched",
        "overlap",
        "local",
        "bridge",
    ):
        x, index = text_features(strings(tr), stop, m)
        v, _ = text_features(strings(dr), stop, m, index)
        pool = _recipes(
            x, v, t.truth, _target(t), _target(d), m, "interaction", BASE + EXTRA
        )
        options.extend(pool)
        store[m] = (index, x)
    best = max(options, key=_rank)
    m, _, kind, lam = best["recipe"]
    idx, x = store[m]
    x = _direct(x, 2)
    w = np.linalg.solve(
        _odd(x @ x.T, kind) + lam * np.eye(len(x)), 2.0 * _target(t) - 1
    )

    def predict(rows):
        u = _direct(text_features(strings(rows), stop, m, idx)[0], 1)
        return _classify(_odd(u @ x.T, kind) @ w)

    return predict, dict(best=best, seconds=perf_counter() - tic, trials=options)


def run(root, out):
    out.mkdir(exist_ok=False)
    inputs = {"cases/manifest.json": sha(root / "cases/manifest.json")}
    for a in MODELS:
        inputs[a + "/capture.json"] = sha(root / a / "capture.json")
        for task in TASKS:
            clock = perf_counter()
            k = a + "-" + task
            folder = out / k
            folder.mkdir()
            tr, t = panel(root, a, task, "teach")
            dr, d = panel(root, a, task, "dev")
            for data, rows in ((t, tr), (d, dr)):
                check_grid(
                    [dict(r, y=int(y)) for r, y in zip(rows, data.y)],
                    ("x", "alt"),
                    labeled=True,
                )
            base, new, r = fit_grid(t, d)
            ex = _grid(t, d, CONTEXT, "ordinary", EXTRA)
            static = _grid(
                t,
                d,
                STATIC,
                "interaction",
                (
                    0.001,
                    0.003,
                    0.01,
                    0.03,
                    0.06,
                    0.1,
                    0.2,
                    0.3,
                    0.5,
                    1.0,
                    2.0,
                    3.0,
                    5.0,
                    10.0,
                ),
            )
            best = max(ex["best"], r["search"]["ordinary"]["best"], key=_rank)
            ms = dict(
                raw=base,
                proposal=new,
                ordinary=compile_grid(t, best["recipe"]),
                shared=compile_grid(t, r["search"]["ordinary"]["best"]["recipe"]),
                contrast=compile_grid(t, r["search"]["interaction"]["best"]["recipe"]),
                static=compile_grid(t, static["best"]["recipe"]),
            )
            txt, text_info = lexical(tr, dr, t, d)
            r.update(
                extra=ex,
                ordinary=best,
                static=static,
                text=text_info,
                elapsed=perf_counter() - clock,
            )
            seen = set(t.groups + d.groups)
            for s in ("verify", "protect", "test"):
                rows, z, h = panel(root, a, task, s)
                check_grid(rows, ("x",), labeled=False)
                if seen.intersection(row["group"] for row in rows):
                    raise ValueError("Non-independent splits")
                seen.update(row["group"] for row in rows)
                p = {m: v.predict(z, h) for m, v in ms.items()}
                p["text"] = txt(rows)
                # One question with two orders. Does the second question matter?
                scores = z[:, 1].astype(float) - z[:, 0]
                p["two"] = _classify(scores[::4] - scores[1::4])
                # Remove the interaction by averaging across orders. Restore order and verify sign.
                ix = np.arange(len(z)) ^ 1
                p["collapsed"] = new.predict((z + z[ix]) / 2, (h + h[ix]) / 2)
                if (p["collapsed"] != -1).any():
                    raise ArithmeticError("False interaction")
                flipped = new.predict(z[ix], h[ix])
                if not np.array_equal(
                    flipped, np.where(p["proposal"] < 0, -1, 1 - p["proposal"])
                ):
                    raise ArithmeticError("Order change did not reverse the assignment")
                np.savez(
                    folder / (s + ".npz"), groups=[r["group"] for r in rows[::2]], **p
                )
            write(folder / "choice.json", r)
            print(k, round(perf_counter() - clock, 2), flush=True)
    write(
        out / "seal.json",
        dict(
            inputs=inputs,
            files={str(f.relative_to(out)): sha(f) for f in out.glob("*/*")},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.root, args.out)
    print(check(args.root, args.out))
