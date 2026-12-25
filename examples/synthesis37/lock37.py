"""Fit and freeze test predictions without loading verification or challenge targets."""

from pathlib import Path
from dataclasses import replace
import json, time, argparse
import numpy as np
from data37 import TASKS, SPLITS, read, write, sha
from origami.evolve.synthesis import (
    _Panel,
    _compile,
    _select,
    _search,
    _rank,
    _check,
    _metric,
    _legacy,
)
from origami.evolve.receiver import _fit, _apply, _pred

ARCH = ("q3", "s3")
NAMES = (
    "existing",
    "probe",
    "ordinary96",
    "aligned",
    "embedding",
    "proposal",
    "no_projection",
    "wrong_reverse",
    "permuted",
    "no_drift_pair",
)


def panel(root, a, t, s, targets=True):
    folder = root / a
    case = root / "cases" / t
    info = read(folder / "capture.json")
    data = root / "cases/data.json"
    if info["panels"] != sha(data):
        raise ValueError("Panel identity")
    f = folder / f"{t}-{s}.npz"
    if info["files"][f.name]["digest"] != sha(f):
        raise ValueError("Features changed")
    with np.load(f, allow_pickle=False) as values:
        keys = tuple(values["keys"].tolist())
        z, h = values["z"], values["h"]
    if not targets:
        return keys, z[:, 0], h[:, 0]
    if s not in ("teach", "dev"):
        raise ValueError("No audit labels allowed")
    label = case / (s + ".truth")
    if sha(label) != read(data)[t + "/" + label.name]:
        raise ValueError("Data changed")
    y = read(label)
    if [r[0] for r in y] != list(keys):
        raise ValueError("Labels not aligned")
    return _Panel(keys, np.array([r[1] for r in y]), z, h)


def compile_menu(t, d):
    k = t.z.shape[-1]
    base, new, report = _select(t, d, list(range(k - 1, -1, -1)), controls=True)
    searches = report["searches"]
    probe = searches["probe"]["best"]
    extra = _search(
        t, d, base, False, ("first", "last", "mean", "joint"), (0.003, 0.1, 1.0)
    )
    searches["extra"] = extra
    source, remove, kind, penalty, correction = report["recipe"]

    def fit(spec):
        return _compile(t, base, spec["recipe"])

    def shifted(reverse):
        h = t.h.copy()
        if reverse:
            h[:, :, 1] = np.roll(h[:, :, 1], 1, axis=0)
            return _compile(replace(t, h=h), base, report["recipe"])
        # Fit the nuisance basis on the wrong pairs, keeping the class fit intact.
        from origami.evolve.synthesis import _design, _target, _kernel, _solve

        h[:, 1] = np.roll(h[:, 1], 1, axis=0)
        _, prep = _design(h.reshape(-1, *h.shape[2:]), source, remove)
        x, _ = _design(t.arrays()[1], source, remove, prep)
        y, b = _target(t, base)
        pick = slice(k, None) if correction else slice(0, k)
        w = _solve(_kernel(x @ x.T, kind), y, penalty)[:, pick]
        if kind == "linear":
            w, x = x.T @ w, np.empty((0, 0))
        return replace(base, transform=(source, kind, prep, x, w, b[pick], correction))

    perm = replace(t, y=np.random.default_rng(3701).permutation(t.y))
    readers = dict(
        existing=base,
        probe=fit(probe),
        ordinary96=fit(max(probe, extra["best"], key=_rank)),
        aligned=fit(searches["aligned"]["best"]),
        embedding=fit(searches["embedding"]["best"]),
        proposal=new,
        no_projection=_compile(t, base, (source, False, kind, penalty, correction)),
        wrong_reverse=shifted(True),
        permuted=_compile(perm, base, report["recipe"]),
        no_drift_pair=shifted(False),
    )
    if tuple(readers) != NAMES:
        raise ValueError("Incomplete comparison")
    report["fingerprints"] = {name: r.fingerprint() for name, r in readers.items()}
    return readers, report


def run(root, out, build=compile_menu):
    out.mkdir(exist_ok=False)
    inputs = {"cases/data.json": sha(root / "cases/data.json")}
    for a in ARCH:
        inputs[a + "/capture.json"] = sha(root / a / "capture.json")
        for task in TASKS:
            start = time.perf_counter()
            t, d = [panel(root, a, task, s) for s in SPLITS[:2]]
            readers, report = build(t, d)
            report["seconds"] = time.perf_counter() - start
            base = readers["existing"]
            methods = list(report["existing"])
            report["legacy_order"] = methods
            outdir = out / (a + "-" + task)
            outdir.mkdir()
            timing = {}
            zt = t.arrays()[0].astype(float)
            ww = {m: _fit(m, zt, np.repeat(t.y, 2), base.inv) for m in methods}
            seen = set(t.keys) | set(d.keys)
            for split in SPLITS[2:]:
                ids, z, h = panel(root, a, task, split, False)
                if seen.intersection(ids) or len(set(ids)) != len(ids):
                    raise ValueError("Overlapping panels")
                seen.update(ids)
                times = timing[split] = {}
                predictions = {}
                for name, model in readers.items():
                    clock = time.perf_counter()
                    predictions[name] = model.predict(z, h)
                    times[name] = time.perf_counter() - clock
                legacy = np.stack(
                    [
                        _pred(_apply(m, z.astype(float), base.inv, ww[m]))
                        for m in methods
                    ]
                )
                if not np.array_equal(
                    legacy[methods.index(base.name)], predictions["existing"]
                ):
                    raise ValueError("Different legacy predictions")
                np.savez(
                    outdir / (split + ".npz"), keys=ids, legacy=legacy, **predictions
                )
            report["inference"] = timing
            write(outdir / "selection.json", report)
            print(a, task, round(time.perf_counter() - start, 2), flush=True)
    write(
        out / "seal.json",
        dict(
            inputs=inputs,
            outputs={str(p.relative_to(out)): sha(p) for p in out.glob("*/*")},
        ),
    )


def check(root, out):
    seal = read(out / "seal.json")
    for base, group in ((root, "inputs"), (out, "outputs")):
        for name, digest in seal[group].items():
            if sha(base / name) != digest:
                raise ValueError("Changed sealed data")
    return sha(out / "seal.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if not a.verify:
        run(a.root, a.out)
    print(check(a.root, a.out))
