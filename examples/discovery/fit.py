"""Produce matched MLX training streams without reading final evaluation inputs or labels."""

from catalog import SEEDS, MODES, read, write, digest, panel
from extract import config, Evolve, mx, advance
from origami.evolve import MasterySchedule, reciprocal_loss
from origami.evolve.apple import _adam, _pads
import numpy as np
import mlx.nn as nn
import argparse, time, random, math
from pathlib import Path


def encode(e, prompts):
    seq = [e.tok.encode(t) for t in prompts]
    if len(set(map(tuple, seq))) != len(seq):
        raise ValueError("Nonunique prompts")
    x, lengths = _pads(seq)
    if x.shape[1] < 17:
        x = mx.pad(x, [(0, 0), (0, 17 - x.shape[1])])
    if x.shape[1] > 256:
        raise ValueError("Check prompt lengths")
    return x, lengths - 1


def prefix(net, x, cut):
    h = mx.concatenate(
        [
            advance(net, net.embed_tokens(x[j : j + 32]), 0, cut)
            for j in range(0, len(x), 32)
        ]
    )
    mx.eval(h)
    return h


def features(e, data):
    t = time.perf_counter()
    vocab = [e.tok.encode(v) for v in data["vocab"]]
    if any(len(x) != 1 for x in vocab) or len(set(x[0] for x in vocab)) != len(vocab):
        raise ValueError("Need distinct, single token answers")
    ids = mx.array([x[0] for x in vocab])
    rows = data["train"] + data["dev"]
    prompts = [p for row in rows for p in row["x"]]
    x, pos = encode(e, prompts)
    net = e.net.model
    cut = len(net.layers) - 4
    h = prefix(net, x, cut)
    w = (e.net.lm_head if hasattr(e.net, "lm_head") else net.embed_tokens).weight[ids]
    mx.eval(w, pos)

    def logits(ix):
        z = advance(net, h[ix], cut, len(net.layers))
        return (net.norm(z[mx.arange(len(ix)), pos[ix]]) @ w.T).astype(mx.float32)

    ref = e._project(net(x[:32])[mx.arange(32), pos[:32]])[:, ids]
    test = logits(mx.arange(32))
    error = mx.abs(ref - test).max().item()
    if error > 0.26 or (ref.argmax(1) != test.argmax(1)).any().item():
        raise ValueError(("Prefix mismatch", error))
    y = np.array([r["y"] for r in rows], dtype=np.int32)
    y = np.stack([y, len(vocab) - 1 - y], 1)
    n = len(data["train"])
    stages = [r["stage"] for r in rows[:n]]

    def evaluate(start, end):
        score = np.vstack(
            [
                np.asarray(logits(mx.arange(j, min(j + 32, end * 2))))
                for j in range(start * 2, end * 2, 32)
            ]
        )
        if not np.isfinite(score).all():
            raise ValueError("Invalid readout")
        return score.reshape(-1, 2, len(vocab))

    base = evaluate(n, len(y))
    return (
        logits,
        evaluate,
        y,
        stages,
        base,
        dict(
            seconds=time.perf_counter() - t,
            positions=int(x.size),
            width=int(x.shape[1]),
            error=error,
            ids=ids.tolist(),
            profile=e.profile,
            parameters=e.fold.count,
        ),
    )


def stream(e, inputs, task, seed, mode, path):
    logits, evaluate, y, stages, base, meta = inputs
    n = len(stages)
    if n != 64 or mode not in MODES or task not in ("paths", "reviews"):
        raise ValueError("Unknown design")
    rate, epochs = (0.00065, 4) if task == "paths" else (0.00025, 1)
    inverse = list(reversed(range(base.shape[-1])))
    rng = random.Random(seed)
    sampler = MasterySchedule(stages, seed=seed) if mode == "active" else None
    opt = e._optimizer()

    def objective(params, ix, labels):
        e.fold.assign(params)
        z = logits(ix)
        if mode == "active":
            return reciprocal_loss(
                z.reshape(-1, 2, len(inverse)), labels[::2], inverse, backend="mlx"
            )
        ce = nn.losses.cross_entropy(z, labels, reduction="none").reshape(-1, 2)
        return ce.mean() if mode == "plain" else 0.5 * (ce.mean() + ce.max(1).mean())

    fn = mx.value_and_grad(objective)
    margins = None
    path.mkdir(exist_ok=False)
    start_id = e.fold.identifier()
    for block in range(1, 13):
        start = time.perf_counter()
        visits = []
        for _ in range(epochs):
            order = sampler.sweep(margins) if sampler else rng.sample(range(n), n)
            loss_log = []
            for i in range(0, n, 8):
                idx = order[i : i + 8]
                ix = mx.array([2 * k + j for k in idx for j in range(2)])
                labels = mx.array(y[idx].flatten())
                params = e.fold.params
                try:
                    loss, grad = fn(params, ix, labels)
                    mx.eval(loss, grad)
                finally:
                    e.fold.assign(params)
                v = loss.item()
                if not math.isfinite(v):
                    raise ArithmeticError("Invalid loss")
                loss_log.append(v)
                frac = opt["step"] / (12 * epochs * 8)
                lr = rate * (0.05 + 0.475 * (1 + math.cos(math.pi * frac)))
                e.fold.assign(_adam(params, grad, opt, lr))
            rel = e.fold.relative()
            if rel > 0.04:
                e.fold.contract(0.039 / rel)
            scores = evaluate(0, n)
            gold = np.take_along_axis(scores, y[:n, :, None], axis=2)[:, :, 0]
            rival = np.where(
                np.eye(len(inverse), dtype=bool)[y[:n]], -np.inf, scores
            ).max(2)
            margins = gold - rival
            visits.append(
                dict(
                    order=order,
                    objective=loss_log,
                    norm=rel,
                    train_margins=margins.tolist(),
                    review=sampler.receipt if sampler else None,
                )
            )
        z = evaluate(n, len(y))
        if opt["step"] != block * 8 * epochs or e.fold.relative() > 0.04001:
            raise ValueError("Invalid optimizer or projection")
        f = path / f"{block}.npz"
        with f.open("xb") as file:
            np.savez(file, **e.fold.snapshot())
        record = dict(
            block=block,
            seed=seed,
            mode=mode,
            task=task,
            initial=start_id,
            profile=e.profile,
            rate=rate,
            identifier=e.fold.identifier(),
            sha256=digest(f),
            updates=8 * epochs,
            visits=visits,
            positions=meta["width"] * (epochs * 256 + 2 * len(z)),
            seconds=time.perf_counter() - start,
            z=z.tolist(),
        )
        write(path / f"{block}.json", record)
        yield record


def run(model, data, out, smoke=False):
    out.mkdir(exist_ok=True)
    for seed in SEEDS[:1] if smoke else SEEDS:
        t = time.perf_counter()
        with Evolve(model, backend="mlx", config=config(seed), max_weight_gb=8) as e:
            setup = time.perf_counter() - t
            initial = e.fold.params
            for task in ("paths", "reviews"):
                dest = out / task / str(seed)
                dest.mkdir(exist_ok=True, parents=True)
                e.fold.assign(initial)
                spec = panel(data / task, "run")
                inputs = features(e, spec)
                meta = dict(
                    **inputs[-1],
                    setup=setup,
                    initial=e.fold.identifier(),
                    run=digest(data / task / "run.json"),
                    seed=seed,
                    base=inputs[-2].tolist(),
                )
                if not (dest / "setup.json").exists():
                    write(dest / "setup.json", meta)
                else:
                    old = read(dest / "setup.json")
                    if any(
                        meta[k] != old[k] for k in meta if k not in ("seconds", "setup")
                    ):
                        raise ValueError("Changed setup")
                order = random.Random(seed).sample(MODES, len(MODES))
                for mode in order:
                    e.fold.assign(initial)
                    if e.fold.identifier() != meta["initial"]:
                        raise ValueError("Failed reset")
                    if (dest / mode / "12.json").exists() and not smoke:
                        continue
                    t = time.perf_counter()
                    for row in stream(e, inputs, task, seed, mode, dest / mode):
                        if row["identifier"] == row["initial"]:
                            raise ValueError("No learning")
                        if row["block"] in (1, 2, 6, 12):
                            print(
                                task,
                                seed,
                                mode,
                                row["block"],
                                round(time.perf_counter() - t, 2),
                                row["updates"],
                                flush=True,
                            )
                        if smoke:
                            break
                del inputs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("panels", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.model, a.panels, a.out, a.smoke)
