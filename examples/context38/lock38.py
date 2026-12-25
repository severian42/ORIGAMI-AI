"""Fit and seal all predictions without reading audit labels."""

from pathlib import Path
from collections import Counter
from dataclasses import replace
from time import perf_counter
import argparse, re, numpy as np
from data38 import read, write, sha, TASKS, SPLITS
from origami.evolve.contextual import (
    _fit,
    _search,
    _Data,
    _Score,
    _key,
    _grid,
    _compile,
    _normalize,
    _kernel,
    _classify,
    _solve,
    CONTEXT,
    STATIC,
    BASE,
    EXTRA,
)
from origami.evolve.context_capture import nuisance, _words

MODELS = ("q3", "s3")


def panel(root, arch, task, s):
    folder = root / arch
    info = read(folder / "capture.json")
    if info["inputs"] != sha(root / "cases/manifest.json"):
        raise ValueError("Changed inputs")
    f = folder / (task + "-" + s + ".npz")
    if info["files"][f.name]["sha"] != sha(f):
        raise ValueError("Changed capture")
    with np.load(f, allow_pickle=False) as data:
        z, h = data["z"], data["h"]
        ids = tuple(data["ids"].tolist())
        groups = tuple(data["groups"].tolist())
    rows = read(root / "cases" / task / (s + ".json"))
    if [(r["id"], r["group"]) for r in rows] != list(zip(ids, groups)):
        raise ValueError("Order changed")
    if s not in ("teach", "dev"):
        return rows, z, h
    label = root / "cases" / task / (s + ".truth")
    if sha(label) != read(root / "cases/manifest.json")[task + "/" + label.name]:
        raise ValueError("Changed training labels")
    truth = read(label)
    if tuple(r[0] for r in truth) != ids:
        raise ValueError("Label order changed")
    return rows, _Data(ids, groups, np.array([r[1] for r in truth]), z, h)


def strings(rows):
    return [p for r in rows for k in ("x", "alt") for p in r.get(k, ())]


def lexical(text, stop, mode):
    context, question = text.casefold().rsplit("\n", 1)
    q = _words(question)
    sentences = [s for s in re.split(r"[.!?\n]", context) if s.strip()]

    def terms(s):
        return _words(s) - stop

    hits = [i for i, s in enumerate(sentences) if terms(s) & q]
    if mode in ("local", "bridge") and hits:
        i = hits[-1]
        links = [
            j
            for j, s in enumerate(sentences)
            if i != j and (terms(sentences[i]) - q) & terms(s)
        ]
        context = sentences[links[-1] if mode == "bridge" and links else i]
    w = re.findall(r"\w+", context)
    if mode == "bag":
        return Counter(w + re.findall(r"\w+", question))
    if mode == "matched":
        w = [
            "@ref" if a in q and a not in stop else "@other" if a not in stop else a
            for a in w
        ]
    if mode == "position":
        return Counter((i, a) for i, a in enumerate(w))
    if mode == "relative":
        return Counter((i, a in q) for i, a in enumerate(w) if a not in stop)
    if mode == "overlap":
        w = [a if a not in q or a in stop else "@ref" for a in w]
    return Counter(
        tuple(w[i : i + n]) for n in range(1, 4) for i in range(len(w) - n + 1)
    )


def text_features(queries, stop, mode, index=None):
    counts = [lexical(q, stop, mode) for q in queries]
    if index is None:
        index = {k: j for j, k in enumerate(sorted({k for d in counts for k in d}))}
    x = np.zeros((len(queries), len(index)))
    for i, d in enumerate(counts):
        for k, c in d.items():
            if k in index:
                x[i, index[k]] = c
    return x, index


def text_fit(trows, drows, t, d):
    start = perf_counter()
    stop = nuisance(trows)
    candidates = []
    save = {}
    for mode in (
        "bag",
        "ngrams",
        "position",
        "relative",
        "matched",
        "overlap",
        "local",
        "bridge",
    ):
        raw, index = text_features(strings(trows), stop, mode)
        mu = raw.mean(0)
        x = _normalize(raw, mu)
        v = _normalize(text_features(strings(drows), stop, mode, index)[0], mu)
        regs = BASE + EXTRA if mode != "bag" else BASE
        pool = _grid(x, v, 2.0 * t.truth - 1, d.truth, mode, "ridge", regs)
        save[mode] = (mu, x, index)
        if mode != "bag":
            candidates += pool
    best = max(candidates, key=_key)

    def fit(recipe):
        name, kind, _, lam = recipe
        mu, x, index = save[name]
        weights = _solve(_kernel(x @ x.T, kind), 2.0 * t.truth - 1, lam, "ridge")

        def predict(rows):
            r = text_features(strings(rows), stop, name, index)[0]
            score = _kernel(_normalize(r, mu) @ x.T, kind) @ weights
            # Deterministic tie break for the exact count-only negative control.
            return (score > 0).astype(int) if name == "bag" else _classify(score)

        return predict

    return (
        fit(best["recipe"]),
        fit(("bag", "linear", "ridge", 0.3)),
        dict(best=best, trials=candidates, seconds=perf_counter() - start),
    )


def fit(t, d):
    base, new, report = _fit(t, d)
    more = _search(t, d, CONTEXT, "ridge", EXTRA)
    static = _search(
        t,
        d,
        STATIC,
        "ridge",
        (0.001, 0.003, 0.01, 0.03, 0.06, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0),
    )
    plain = report["search"]["ordinary"]
    paired = report["search"]["paired"]

    def choose(rec):
        return _compile(t, rec["recipe"])

    both = [*plain["trials"], *paired["trials"]]
    simple = max(
        [r for r in both if r["recipe"][0] in ("last", "mean", "question")], key=_key
    )
    recipe = paired["best"]["recipe"]
    ids = np.unique(t.groups)
    sign = np.random.default_rng(3801).integers(2, size=len(ids))
    flip = dict(zip(ids, sign))
    scrambled = replace(t, y=t.y ^ np.array([flip[a] for a in t.groups]))
    readers = dict(
        raw=_Score(0, 1),
        incumbent=base,
        context=new,
        ordinary=choose(max(plain["best"], more["best"], key=_key)),
        static=choose(static["best"]),
        simple=choose(simple),
        paired=choose(paired["best"]),
        ridge=choose(plain["best"]),
        wrong_pairs=_compile(t, recipe, wrong_pairs=True),
        same_ridge=_compile(t, (recipe[0], recipe[1], "ridge", recipe[3])),
        shuffled=_compile(scrambled, new.recipe),
    )
    report["controls"] = dict(extra=more, static=static)
    report["recipes"] = {
        m: r.recipe for m, r in readers.items() if hasattr(r, "recipe")
    }
    return readers, report


def run(root, out):
    out.mkdir(exist_ok=False)
    inputs = {"cases/manifest.json": sha(root / "cases/manifest.json")}
    for a in MODELS:
        inputs[a + "/capture.json"] = sha(root / a / "capture.json")
        for t in TASKS:
            k = a + "-" + t
            clock = perf_counter()
            tr, train = panel(root, a, t, "teach")
            dr, dev = panel(root, a, t, "dev")
            readers, report = fit(train, dev)
            text, bag, report["text"] = text_fit(tr, dr, train, dev)
            report["elapsed"] = perf_counter() - clock
            report["apply"] = {}
            dest = out / k
            dest.mkdir()
            for s in ("verify", "protect", "test"):
                rows, z, h = panel(root, a, t, s)
                pred = {}
                times = report["apply"][s] = {}
                for m, r in readers.items():
                    tic = perf_counter()
                    pred[m] = r.predict(z, h)
                    times[m] = perf_counter() - tic
                for m, reader in [("text", text), ("bag", bag)]:
                    tic = perf_counter()
                    pred[m] = reader(rows)
                    times[m] = perf_counter() - tic
                if not np.array_equal(pred["bag"][::2], pred["bag"][1::2]):
                    raise ArithmeticError("Bag leakage")
                swap = np.arange(len(z)) ^ 1
                other_query = np.arange(len(z)) ^ 2
                pred["swap_context"] = readers["context"].predict(z, h[swap])
                changed = h.copy()
                changed[:, 3:5] = h[other_query, 3:5]
                pred["wrong_address"] = readers["context"].predict(z, changed)
                changed[:, 3:5] = h[:, 3:5]
                restored = readers["context"].predict(z, changed)
                if not np.array_equal(pred["context"], restored):
                    raise ValueError("Failed restoration")
                if not np.array_equal(pred["swap_context"], pred["context"][swap]):
                    raise ValueError("Cross-batch dependence")
                np.savez(dest / (s + ".npz"), ids=[r["id"] for r in rows], **pred)
            write(dest / "choice.json", report)
            print(k, round(perf_counter() - clock, 2), flush=True)
    write(
        out / "seal.json",
        dict(
            inputs=inputs,
            files={str(f.relative_to(out)): sha(f) for f in out.glob("*/*")},
        ),
    )


def check(root, out):
    seal = read(out / "seal.json")
    for folder, k in ((root, "inputs"), (out, "files")):
        for name, digest in seal[k].items():
            if sha(folder / name) != digest:
                raise ValueError("Sealed file changed")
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
