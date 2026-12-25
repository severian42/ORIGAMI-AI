"""Capture each distinct step once. Freeze predictions before scoring."""

import argparse, time
from pathlib import Path
import numpy as np
from worlds import read, write, sha, SYMBOLS, truth, records
from origami.evolve import Evolve, EvolveConfig, discover_dynamics
from origami.evolve.dynamics_language import _capture, _targets, _pick, _gate

SPLITS = ("train", "dev", "verify", "protect", "test")
MODELS = ("q3", "s3")


def receiver(root):
    path = root / "cases/route"

    def rows(s):
        return records(read(path / (s + ".json")), read(path / (s + ".truth")))

    return discover_dynamics(
        SYMBOLS,
        observations=rows("train"),
        verification=rows("verify"),
        protected=rows("protect"),
    )


def source(root, s):
    return read(root / "phrases" / (s + ".json"))


def checker(root, s):
    if s == "test":
        raise ValueError("Never query a test phrase")
    labels = {
        p: l
        for p, (_, l) in zip(
            source(root, s), read(root / "phrases" / (s + ".truth")), strict=True
        )
    }

    def probe(before, p, after):
        return truth(
            "route",
            [SYMBOLS.index(a) for a in before]
            + [labels[p]]
            + [SYMBOLS.index(a) for a in after],
        )

    return probe


def engine(model, backend):
    if backend == "mlx":
        import mlx.core as mx

        mx.set_cache_limit(1024**3)
    return Evolve(
        model,
        backend=backend,
        device="cpu" if backend == "hf" else "auto",
        max_weight_gb=8,
        config=EvolveConfig(tokens=6, depth=2, batch=16, candidates=0),
    )


def capture(root, model, out):
    start = time.perf_counter()
    import mlx.core as mx

    out.mkdir(exist_ok=False)
    r = receiver(root)
    seen = set()
    work = {}
    with engine(model, "mlx") as e:
        fold = e.fold.identifier()
        profile = e.profile
        for s in SPLITS:
            p = source(root, s)
            h, w = _capture(e, p, seen)
            path = out / (s + ".npy")
            np.save(path, h, allow_pickle=False)
            w["sha"] = sha(path)
            work[s] = w
        if e.fold.identifier() != fold:
            raise ValueError("Model changed")
    write(
        out / "manifest.json",
        dict(
            profile=profile,
            work=work,
            peak=mx.get_peak_memory(),
            seconds=time.perf_counter() - start,
            tests=r.distinctions(),
        ),
    )
    print(out, round(time.perf_counter() - start, 2), flush=True)


def lock(root):
    out = root / "locked"
    out.mkdir(exist_ok=False)
    r = receiver(root)
    for model in MODELS:
        start = time.perf_counter()
        data = root / model
        work = read(data / "manifest.json")["work"]

        def batch(s):
            p = source(root, s)
            f = data / (s + ".npy")
            if sha(f) != work[s]["sha"]:
                raise ValueError("Altered measurement")
            h = np.load(f, allow_pickle=False)
            if s not in ("train", "dev"):
                return p, h
            return p, h, _targets(r, p, checker(root, s))[0]

        train, dev = batch("train"), batch("dev")
        models, info = _pick(r, train, dev, True)
        info["fit_seconds"] = time.perf_counter() - start
        for s in ("verify", "protect", "test"):
            p, h = batch(s)
            pred = {name: model_fn(p, h) for name, model_fn in models.items()}
            pred["chosen"] = pred[info["chosen"]]
            pred["wrong"] = np.where(pred["chosen"] < 0, -1, (pred["chosen"] + 1) % 3)
            np.savez(out / (model + "-" + s + ".npz"), **pred)
        write(out / (model + ".json"), info)
    write(out / "seal.json", {p.name: sha(p) for p in out.glob("*")})


def verify(root):
    r = receiver(root)
    out = root / "locked"
    for f, h in read(out / "seal.json").items():
        if sha(out / f) != h:
            raise ValueError("Invalid prediction seal")
    result = {}
    for model in MODELS:

        def panel(s):
            y, count = _targets(r, source(root, s), checker(root, s))
            with np.load(out / (model + "-" + s + ".npz"), allow_pickle=False) as pred:
                return pred["chosen"], y

        result[model] = _gate(panel("verify"), panel("protect"))
    return result


def replay(root, model, backend, name):
    r = receiver(root)
    panels = {s: source(root, s) for s in SPLITS[:-1]}
    assignment = {p: s for s, rows in panels.items() for p in rows}
    checks = {s: checker(root, s) for s in panels}

    def probe(a, p, b):
        return checks[assignment[p]](a, p, b)

    with engine(model, backend) as e:
        orig = e.fold.identifier()
        m = e.bind_dynamics(
            r,
            probe=probe,
            train=panels["train"],
            development=panels["dev"],
            verification=panels["verify"],
            protected=panels["protect"],
        )
        if not m.verify() or m.report["decision"] != verify(root)[name]:
            raise ValueError("Different decision")
        p = source(root, "test")
        got = m.translate(p)
        with np.load(
            root / "locked" / (name + "-test.npz"), allow_pickle=False
        ) as pred:
            want = [
                SYMBOLS[i] if i >= 0 and m.accepted else None for i in pred["chosen"]
            ]
        if got["commands"] != want or e.fold.identifier() != orig:
            raise ValueError("Public API mismatch")
        sample = m.predict([p[0], p[1], p[0]], trace=True)
        if sample["commands"] != [want[0], want[1], want[0]]:
            raise ValueError("Command replay mismatch")
        print(name, m.report["decision"], got["work"], sample, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("capture", "lock", "verify", "replay"))
    p.add_argument("root", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--name", choices=MODELS)
    a = p.parse_args()
    if a.action == "capture":
        capture(a.root, a.model, a.root / a.name)
    if a.action == "lock":
        lock(a.root)
    if a.action == "verify":
        write(a.root / "gates.json", verify(a.root))
    if a.action == "replay":
        replay(a.root, a.model, "mlx", a.name)
