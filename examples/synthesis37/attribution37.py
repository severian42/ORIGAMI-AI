"""Post-hoc route controls. No task-specific dictionary or direction solver in either fit."""

from pathlib import Path
import argparse, re, numpy as np
from dataclasses import replace
from lock37 import read, check, ARCH, panel, write
from origami.evolve.synthesis import _legacy, _rank, _paired, _pred
from origami.evolve.selective_receiver import _features, _fit_one, _choices


def words(rows, forms, columns=None):
    lists = [
        re.findall(r"\w+", s.casefold())
        for r in rows
        for form in forms
        for s in r[form]
    ]
    if columns is None:
        columns = {k: i for i, k in enumerate(sorted({w for ws in lists for w in ws}))}
    h = np.zeros((len(lists), 3, len(columns)))
    for i, ws in enumerate(lists):
        for s in ws:
            if s in columns:
                h[i, 2, columns[s]] += 1
        h[i, 2] /= len(ws)
    return h.reshape(len(rows), len(forms), 2, 3, -1), columns


def direct_augmented(t, h, reader):
    # Ordinary polynomial kernel ridge on x and -x. The doubled penalty compensates
    # for doubling the sample count. All operations are distinct from the parity solve.
    source, odd, kind, lam = reader.recipe
    if not odd or kind != "quadratic":
        raise ValueError("Expected the selected odd quadratic")
    x, _ = _features(t.arrays()[1], source, True)
    u, _ = _features(h, source, True)
    X = np.vstack((x, -x))
    y = np.repeat(t.y, 2)
    Y = np.eye(len(reader.base.inv))[np.r_[y, reader.base.inv[y]]]
    b = Y.mean(0)
    kernel = lambda k: k + k**2
    alpha = np.linalg.solve(kernel(X @ X.T) + 2 * lam * np.eye(len(X)), Y - b)
    return b + kernel(u @ X.T) @ alpha


def controls(root, out, a):
    path = root / "cases/paths"
    t, d = [panel(root, a, "paths", s) for s in ("teach", "dev")]
    base, _ = _legacy(t, d, np.arange(8, -1, -1))
    select = read(out / (a + "-paths") / "selection.json")
    rec = _fit_one(t, base, tuple(select["recipe"]), select["threshold"])
    h, cols = words(read(path / "teach.json"), ("x", "alt"))
    ct = replace(t, h=h)
    cd = replace(d, h=words(read(path / "dev.json"), ("x", "alt"), cols)[0])
    candidates = []
    for odd in (False, True):
        candidates.extend(
            v
            for v in _choices(ct, cd, base, odd)["trials"]
            if v["recipe"][0] == "embedding"
        )
    winner = max(candidates, key=_rank)
    count = _fit_one(ct, base, winner["recipe"], winner["threshold"])
    report = dict(
        vocabulary=len(cols), count_recipe=winner["recipe"], count_bytes=count.size
    )
    for split in ("verify", "protect", "test"):
        keys, z, h = panel(root, a, "paths", split, False)
        hc = words(read(path / (split + ".json")), ("x",), cols)[0][:, 0]
        augmented = direct_augmented(t, h, rec)
        err = float(np.max(np.abs(rec.scores(h) - augmented)))
        if err > 1e-7:
            raise ArithmeticError("Augmented fit mismatch")
        b = base.predict(z, None)
        y = np.array([v[1] for v in read(path / (split + ".truth"))])
        target = np.stack([y, 8 - y], 1)
        pred = rec.predict(z, h)
        votes = count.predict(z, hc)
        with np.load(
            out / (a + "-paths") / (split + ".npz"), allow_pickle=False
        ) as saved:
            if not np.array_equal(saved["proposal"], pred):
                raise ValueError("Selection replay mismatch")
        report[split] = dict(
            augmented_error=err,
            count=_paired(b, votes, target),
            standalone_count=_paired(
                b,
                _pred(np.stack([count.scores(hc), count.scores(hc)[:, ::-1]], axis=1)),
                target,
            ),
            match=int((pred == votes).sum()),
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out", "file"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    check(args.root, args.out)
    write(args.file, {a: controls(args.root, args.out, a) for a in ARCH})
