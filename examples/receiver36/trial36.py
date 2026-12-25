"""MLX full comparison. Never reads validation or path-test records."""

from panel36 import TASKS, SEEDS, read, write, digest, panel
from fit import Evolve, config, encode, advance, prefix, mx, nn, _adam
from extract import Bank
from origami.evolve import starter
from pathlib import Path
import time, argparse, random, math
import numpy as np


def features(e, spec):
    rows = spec["train"] + spec["dev"]
    if len(rows) != 128 or len(spec["train"]) != 64:
        raise ValueError("Need 64 teaching and 64 disjoint dev pairs")
    vocab = [e.tok.encode(v) for v in spec["vocab"]]
    if any(len(t) != 1 for t in vocab) or len(set(t[0] for t in vocab)) != len(vocab):
        raise ValueError("Bad tokenizer")
    ids = mx.array([t[0] for t in vocab])
    x, pos = encode(e, [p for r in rows for p in r["x"] + r["alt"]])
    net = e.net.model
    cut = len(net.layers) - 4
    h = prefix(net, x, cut)
    w = (e.net.lm_head if hasattr(e.net, "lm_head") else net.embed_tokens).weight[ids]
    mx.eval(w, pos)

    def logits(ix):
        z = advance(net, h[ix], cut, len(net.layers))
        return (net.norm(z[mx.arange(len(ix)), pos[ix]]) @ w.T).astype(mx.float32)

    def check():
        a = e._project(net(x[:32])[mx.arange(32), pos[:32]])[:, ids]
        b = logits(mx.arange(32))
        err = mx.abs(a - b).max().item()
        if err > 0.26 or (a.argmax(1) != b.argmax(1)).any().item():
            raise ValueError(("Wrong projection", err))
        return err

    def observe():
        z = np.concatenate(
            [np.asarray(logits(mx.arange(i, i + 32))) for i in range(0, len(x), 32)]
        )
        if not np.isfinite(z).all():
            raise ArithmeticError("Invalid probe")
        return z.reshape(len(rows), 2, 2, len(ids))

    return (
        logits,
        observe,
        check,
        dict(ids=ids.tolist(), positions=int(x.size), width=int(x.shape[1])),
    )


def memory(e, rows):
    bank = Bank(e)
    groups = []
    for i in range(0, len(rows), 8):
        items = [
            (e.tok.encode(r["prompt"]), e.tok.encode(r["answer"]))
            for r in rows[i : i + 8]
        ]
        groups.append((items, bank.prefix(e, items)))

    def assess(check=False):
        pred = []
        for j, (items, h) in enumerate(groups):
            z, _ = bank.suffix(e, items, h)
            if not mx.isfinite(z).all().item():
                raise ArithmeticError("Invalid guards")
            if check and not j:
                bank.verify(e, items, z)
            pred.extend([v[: len(r[1])] for r, v in zip(items, z.argmax(2).tolist())])
        return pred

    return assess, [tok for group, _ in groups for _, tok in group], bank.positions


def trial(e, spec, d, seed, setup, smoke):
    d.mkdir(parents=True, exist_ok=False)
    t = time.perf_counter()
    logits, observe, check, meta = features(e, spec)
    anchors, gold, gpos = memory(e, starter()["anchors"])
    err = check()
    label = np.array([r["y"] for r in spec["train"]], np.int32)
    y = np.stack([label, len(meta["ids"]) - 1 - label], 1)
    rate, epochs = (
        (0.00065, [4, 16, 32]) if spec["task"] == "paths" else (0.00025, [1, 4, 8])
    )
    rng = random.Random(seed)
    opt = e._optimizer()

    def loss_fn(params, ix, ys):
        e.fold.assign(params)
        return nn.losses.cross_entropy(logits(ix), ys, reduction="mean")

    fn = mx.value_and_grad(loss_fn)
    initial = e.fold.identifier()
    write(
        d / "setup.json",
        dict(
            seed=seed,
            task=spec["task"],
            initial=initial,
            profile=e.profile,
            setup=setup,
            anchors=gold,
            guard_positions=gpos,
            parameters=e.fold.count,
            rate=rate,
            epochs=epochs,
            error=err,
            prefill=time.perf_counter() - t,
            **meta,
        ),
    )
    t = time.perf_counter()
    trace = []
    for epoch in range(epochs[-1] + 1):
        if epoch:
            order = rng.sample(range(64), 64)
            losses = []
            for j in range(0, 64, 8):
                group = order[j : j + 8]
                ix = mx.array(
                    [4 * i + 2 * ((i + epoch) % 2) + k for i in group for k in (0, 1)]
                )
                ys = mx.array(y[group].flatten())
                params = e.fold.params
                try:
                    loss, grad = fn(params, ix, ys)
                    mx.eval(loss, grad)
                finally:
                    e.fold.assign(params)
                if not math.isfinite(loss.item()):
                    raise ArithmeticError("Nonfinite loss")
                losses.append(loss.item())
                lr = rate * (
                    0.05
                    + 0.475 * (1 + math.cos(math.pi * opt["step"] / (8 * epochs[-1])))
                )
                e.fold.assign(_adam(params, grad, opt, lr))
            rel = e.fold.relative()
            if rel > 0.04:
                e.fold.contract(0.039 / rel)
            trace.append(dict(order=order, loss=losses, relative=rel))
        if epoch not in [0, *epochs] and not (smoke and epoch == 1):
            continue
        if opt["step"] != 8 * epoch or e.fold.relative() > 0.04001:
            raise ValueError("Invalid checkpoint")
        z = observe()
        old = anchors(not epoch)
        key = e.fold.identifier()
        if epoch and key == initial:
            raise ValueError("No update")
        sha = None
        if epoch:
            f = d / f"{epoch}.npz"
            with f.open("xb") as out:
                np.savez(out, **e.fold.snapshot())
            sha = digest(f)
        elapsed = time.perf_counter() - t
        write(
            d / f"{epoch}.json",
            dict(
                checkpoint=key,
                epoch=epoch,
                sha=sha,
                z=z.tolist(),
                anchors=old,
                trace=trace,
                updates=opt["step"],
                positions=meta["width"] * (128 * len(trace) + 512) + gpos,
                seconds=elapsed,
            ),
        )
        print(
            spec["task"], seed, epoch, round(elapsed, 2), meta["width"], err, flush=True
        )
        if smoke and epoch:
            break
        t = time.perf_counter()
        trace = []


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("cases", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    for seed in SEEDS[:1] if a.smoke else SEEDS:
        t = time.perf_counter()
        with Evolve(a.model, backend="mlx", config=config(seed), max_weight_gb=8) as e:
            setup = time.perf_counter() - t
            initial = e.fold.params
            for task in TASKS:
                d = a.root / task / str(seed)
                spec = panel(a.cases / task, "run")
                if (d / "done.json").exists():
                    if read(d / "done.json") != [
                        e.profile,
                        seed,
                        digest(a.cases / task / "run.json"),
                        a.smoke,
                    ]:
                        raise ValueError("Stale run")
                    continue
                e.fold.assign(initial)
                trial(e, spec, d, seed, setup, a.smoke)
                write(
                    d / "done.json",
                    [e.profile, seed, digest(a.cases / task / "run.json"), a.smoke],
                )
