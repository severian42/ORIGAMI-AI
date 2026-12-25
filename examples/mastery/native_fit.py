"""Train the original decoder's LoRA projections with a nine-token output interface."""

import time, random, sys, math
from origami.evolve.mastery import MasteryGate, reciprocal_loss
from pathlib import Path
import numpy as np
from corpus import fetch, read, write, digest
from extract import Evolve, config, advance, args, mx
from origami.evolve.apple import _adam
import mlx.nn as nn


def indexes(panel):
    ids, labels = np.asarray(panel).T
    return np.stack((2 * ids, 2 * ids + 1), 1), np.stack((labels, 8 - labels), 1)


def metrics(z, y):
    h = z.argmax(2) == y
    logp = z - np.logaddexp.reduce(z, axis=-1, keepdims=True)
    loss = -np.take_along_axis(logp, y[:, :, None], axis=2)[:, :, 0]
    return dict(
        pairs=int(h.all(1).sum()),
        correct=int(h.sum()),
        n=len(y),
        ce=float(loss.mean()),
        weak=float(loss.max(1).mean()),
        reverses=int((z[:, 0].argmax(1) + z[:, 1].argmax(1) == 8).sum()),
    )


def learn(a, seed, rate, depth, mode, epochs, folder, *, record=None, replay=None):
    t = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=False)
    meta = read(a.out / "cache.json")
    train, dev = [indexes(fetch(a.data, s)) for s in ("train", "dev")]
    if meta["inputs"] != digest(a.data / "manifest.json"):
        raise ValueError("Changed data")
    name = f"prefix-{depth}.npy"
    for f in (name, "states.npz"):
        if digest(a.out / f) != meta["files"][f]:
            raise ValueError("Changed cache")
    x = mx.load(str(a.out / name))
    with np.load(a.out / "states.npz", allow_pickle=False) as states:
        pos = mx.array(states["pos"])
        reference = states["logits"]
    with Evolve(
        a.model, backend="mlx", config=config(seed, depth), max_weight_gb=8
    ) as e:
        if e.profile != meta["profile"]:
            raise ValueError("Wrong model")
        net = e.net.model
        cut = len(net.layers) - depth
        mat = (e.net.lm_head if hasattr(e.net, "lm_head") else net.embed_tokens).weight
        w = mat[mx.array(meta["ids"])]
        mx.eval(w, x, pos)

        def logits(index):
            h = advance(net, x[index], cut, len(net.layers))
            h = net.norm(h[mx.arange(len(index)), pos[index]])
            return (h @ w.T).astype(mx.float32)

        def scores(panel):
            idx, y = panel
            chunks = [
                np.asarray(logits(mx.array(index.flatten())))
                for index in np.array_split(idx, (len(idx) + 15) // 16)
            ]
            z = np.vstack(chunks).reshape(-1, 2, 9)
            if not np.isfinite(z).all():
                raise FloatingPointError("Nonfinite readout")
            return metrics(z, y), z

        def objective(weights, index, labels):
            e.fold.assign(weights)
            z = logits(index)
            losses = nn.losses.cross_entropy(z, labels, reduction="none").reshape(-1, 2)
            if mode in ("plain", "active_ce"):
                return losses.mean()
            if mode == "hard":
                return losses.max(axis=1).mean() * 0.5 + losses.mean() * 0.5
            if mode not in ("guided", "adaptive", "shuffled"):
                raise ValueError("Unknown objective")
            return reciprocal_loss(
                z.reshape(-1, 2, 9), labels[::2], list(range(8, -1, -1)), backend="mlx"
            )

        fn = mx.value_and_grad(objective)
        state = e._optimizer()
        rng = random.Random(seed)
        initial = e.fold.params
        base, dev_z = scores(dev)
        check = float(np.max(np.abs(dev_z - reference[dev[0]])))
        if check > 0.26:
            raise ValueError(("Projection mismatch", check))
        t0 = time.perf_counter()
        updates = 0
        trace = []
        samples = 0
        best = None
        best_rank = None
        best_i = 0
        schedule = None
        margins = None
        if mode in ("adaptive", "active_ce"):
            from origami.evolve import MasterySchedule

            text = fetch(a.data, "text")
            stages = [len(text[i]) for i, _ in fetch(a.data, "train")]
            schedule = MasterySchedule(stages, seed=seed)
        for epoch in range(1, epochs + 1):
            order = (
                schedule.sweep(margins)
                if schedule
                else rng.sample(range(len(train[0])), len(train[0]))
            )
            if replay is not None:
                order = replay[epoch - 1]
            if record is not None:
                record.append(order.copy())
            for ix in range(0, len(order), 8):
                block = order[ix : ix + 8]
                index, y = [mx.array(part[block].flatten()) for part in train]
                params = e.fold.params
                try:
                    loss, grad = fn(params, index, y)
                    mx.eval(loss, grad)
                finally:
                    e.fold.assign(params)
                if not np.isfinite(loss.item()):
                    raise FloatingPointError("Training failed")
                fraction = updates / (epochs * ((len(order) + 7) // 8))
                lr = (
                    rate
                    if a.pilot
                    else rate * (0.05 + 0.95 * (1 + math.cos(math.pi * fraction)) / 2)
                )
                e.fold.assign(_adam(params, grad, state, lr))
                updates += 1
                samples += len(index)
            norm = e.fold.relative()
            if norm > 0.04:
                e.fold.contract(0.039 / norm)
            train_stats, train_z = scores(train)
            val_stats, _ = scores(dev)
            rec = dict(epoch=epoch, train=train_stats, dev=val_stats, relative=norm)
            if schedule:
                right = np.take_along_axis(train_z, train[1][:, :, None], axis=2)[
                    :, :, 0
                ]
                rival = np.where(np.eye(9, dtype=bool)[train[1]], -np.inf, train_z).max(
                    2
                )
                margins = right - rival
                rec["review"] = schedule.receipt
            trace.append(rec)
            rank = (val_stats["pairs"], val_stats["correct"], -val_stats["weak"])
            if not a.pilot:
                decision = MasteryGate().observe(trace)
                rec["action"] = decision["action"]
                rank = decision["rank"]
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best = e.fold.params
                best_i = epoch
            if epoch in (1, 4) or epoch % 8 == 0:
                print(
                    folder.name,
                    epoch,
                    train_stats["pairs"],
                    val_stats["pairs"],
                    round(train_stats["ce"], 4),
                    round(val_stats["ce"], 4),
                    round(norm, 4),
                    round(time.perf_counter() - t0, 1),
                    flush=True,
                )
        e.fold.assign(best)
        lo = {}
        dev_scores = {}
        for key in ("full", "upstream", "last"):
            selected = {
                k: (
                    v
                    if (
                        key == "full"
                        or (int(k.split(".")[0]) < cut + depth // 2)
                        == (key == "upstream")
                    )
                    else initial[k]
                )
                for k, v in best.items()
            }
            e.fold.assign(selected)
            lo[key], dev_scores[key] = scores(dev)
        e.fold.assign(best)
        np.savez(folder / "weights.npz", **e.fold.snapshot())
        np.savez(folder / "development.npz", **dev_scores)
        write(
            folder / "trial.json",
            dict(
                seed=seed,
                profile=e.profile,
                rate=rate,
                mode=mode,
                depth=depth,
                epochs=epochs,
                train_rows=samples,
                updates=updates,
                positions=(
                    samples
                    + (len(train[0]) + len(dev[0])) * 2 * epochs
                    + len(dev[0]) * 8
                )
                * int(x.shape[1]),
                setup=t0 - t,
                seconds=time.perf_counter() - t,
                base=base,
                score_check=check,
                trace=trace,
                schedule="fixed" if a.pilot else "cosine",
                best=best_i,
                ablation=lo,
                identifier=e.fold.identifier(),
                parameters=e.fold.count,
                weights=digest(folder / "weights.npz"),
                development=digest(folder / "development.npz"),
                inputs=meta["inputs"],
            ),
        )


if __name__ == "__main__":
    p = args()
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if a.pilot:
        for i, (depth, rate) in enumerate([(2, 0.001), (4, 0.001), (4, 0.0004)]):
            learn(a, 43, rate, depth, "plain", 24, a.out / f"pilot{i}")
    else:
        for seed in (3407, 3413):
            modes = ["plain", "hard", "guided"]
            if "reserved" in read(a.data / "manifest.json")["files"]:
                modes.append("adaptive")
            random.Random(seed).shuffle(modes)
            for mode in modes:
                folder = a.out / f"{mode}-{seed}"
                if (folder / "trial.json").exists():
                    continue
                learn(a, seed, 0.00065, 4, mode, 64, folder)
