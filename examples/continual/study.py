"""Run from a directory containing records/ created by capture.py."""

import numpy as np, json, torch, argparse
from time import perf_counter
from pathlib import Path
from dataclasses import asdict
from origami.learning.core import Frame, Controller, Settings, metrics, MODES
from origami.benchmark.panel import prepare_panel, rows, digest

tasks = ("sst2", "mrpc", "rte", "copa")
orders = [seq[i:] + seq[:i] for seq in (tasks, tasks[::-1]) for i in range(4)]
seeds = (42, 73, 117)
modes = (*(m for m in MODES if m != "uniform_bias"), "unguarded", "lora", "lora_replay")
standard = ("sequential", "replay", "distill", "no_geometry")
root = Path("records")


def read(file):
    with np.load(root / (file + ".npz"), allow_pickle=False) as z:
        return dict(z)


model = read("model")
params = {k: model[k] for k in ("scale", "head", "eps")}
params["profile"] = str(model["profile"])


def data(part):
    return {t: read(t + "-" + part) for t in tasks}


def frames(part):
    return {
        t: Frame.from_hidden(d["x"], d["h"], d["y"], **params) for t, d in part.items()
    }


def tensors(inputs, section):
    def convert(d):
        x, h, y = [torch.from_numpy(d[k][section]) for k in ("x", "h", "y")]
        return x, h, (1.0 - 2 * y[:, None]) * torch.tensor([1.0, -1.0])

    return {t: convert(d) for t, d in inputs.items()}


raw = data("fit")
dev = data("dev")
train = frames(raw)
monitor = {t: f.take(slice(32)) for t, f in frames(dev).items()}
tune = {t: f.take(slice(32, None)) for t, f in frames(dev).items()}
xt = tensors(raw, slice(None))
xg = tensors(dev, slice(32))
xu = tensors(dev, slice(32, None))
w = torch.tensor((model["head"][0] - model["head"][1]) * model["scale"])


def scores(batch, a, b):
    x, h, _ = batch
    z = h + x @ a @ b
    return (z @ w) / torch.sqrt(z.square().mean(-1) + float(model["eps"]))


def lora(order, rate, seed, replay):
    """Rank 8, effective scale 1. Six checkpoints. Restore both factors at each boundary."""
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    p = xt[tasks[0]][0].shape[-1]
    a = torch.nn.Parameter(
        torch.randn((p, 8), generator=gen) / np.sqrt(float(p)).item()
    )
    b = torch.nn.Parameter(torch.zeros(8, len(w)))
    state = [(a.detach().clone(), b.detach().clone())]
    history = []
    best = {}
    bank = {}
    for name in order:
        opt = torch.optim.AdamW([a, b], lr=rate, weight_decay=0.01)
        pool = [xt[name]] + (
            [tuple(x[idx] for x in xt[t]) for t, idx in bank.items()] if replay else []
        )
        batch = tuple(torch.cat(c) for c in zip(*pool))
        target = xg[name][2]

        def quality(s):
            y = s * target
            return float((y > 0).float().mean()), -float(
                torch.nn.functional.softplus(-y).mean()
            )

        chosen = quality(scores(xg[name], *state[-1]))
        trial = 0
        keep = state[-1]
        record = []
        for step in range(24):
            if step % 8 == 0:
                # Exactly 384 draws per epoch with the same compute for every stage.
                index = torch.cat(
                    [torch.randperm(len(batch[0]), generator=gen) for _ in range(2)]
                )[:384]
            ix = index[(step % 8) * 48 : (step % 8 + 1) * 48]
            mini = tuple(x[ix] for x in batch)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.softplus(-scores(mini, a, b) * mini[2]).mean()
            if not torch.isfinite(loss):
                raise ValueError("Invalid loss")
            loss.backward()
            if step == 0 and not b.grad.norm() > 0:
                raise ValueError("Disconnected factors")
            opt.step()
            if (step + 1) % 4 == 0:
                with torch.no_grad():
                    q = quality(scores(xg[name], a, b))
                    values = {
                        t: float(((scores(xg[t], a, b) * xg[t][2]) > 0).float().mean())
                        for t in best
                    }
                    ok = all(values[t] >= best[t] - 0.03 for t in best)
                    record.append(dict(guard=values, quality=q, feasible=ok))
                    if ok and q > chosen:
                        keep = (a.detach().clone(), b.detach().clone())
                        chosen = q
                        trial = len(record)
        with torch.no_grad():
            a.copy_(keep[0])
            b.copy_(keep[1])
            for t in [*best, name]:
                v = float(((scores(xg[t], a, b) * xg[t][2]) > 0).float().mean())
                best[t] = max(v, best.get(t, 0.0))
        state.append(keep)
        history.append(dict(selected=trial, trials=record))
        quota = 128 // (len(bank) + 1)
        bank = {t: idx[:quota] for t, idx in bank.items()}
        bank[name] = rng.permutation(256)[:quota]
    return history, state


def fit(mode, param, order, seed, evals, xe):
    start = perf_counter()
    external = mode.startswith("lora")
    if external:
        history, state = lora(order, param, seed, mode == "lora_replay")
    else:
        settings = Settings(
            strategy=mode if mode != "unguarded" else "sequential",
            ridge=param,
            seed=seed,
            max_drop=1.0 if mode == "unguarded" else 0.03,
        )
        c = Controller(settings)
        state = [np.zeros(train[order[0]].width)]
        for t in order:
            c.advance(t, train[t], monitor[t])
            state.append(c.a.copy())
        history = c.history
    seconds = perf_counter() - start
    start = perf_counter()
    pred = {
        t: np.stack(
            [scores(xe[t], *s).numpy() if external else f.score(s) for s in state]
        )
        for t, f in evals.items()
    }
    if not all(np.isfinite(z).all() for z in pred.values()):
        raise FloatingPointError
    rec = dict(
        order=order,
        seed=seed,
        mode=mode,
        param=param,
        seconds=seconds,
        scoring=perf_counter() - start,
        history=history,
    )
    if not external:
        rec["settings"] = asdict(settings)
    return rec, pred, state


def write(path, obj):
    with Path(path).open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=1)


def tune_models():
    details = {}
    chosen = {}
    out = Path("tuning")
    out.mkdir()
    for mode in modes:
        details[mode] = []
        for v in (
            (0.0001, 0.0003, 0.001, 0.003)
            if mode.startswith("lora")
            else (0.0001, 0.001, 0.01, 0.1)
        ):
            vals = []
            for j in (0, 4):
                rec, pred, _ = fit(mode, v, orders[j], 42, tune, xu)
                base = out / f"{mode}-{v}-{j}"
                write(str(base) + ".json", rec)
                np.savez(str(base) + ".npz", **pred)
                vals.append(
                    float(
                        np.mean(
                            [
                                metrics(pred[t][-1], f.y)["accuracy"]
                                for t, f in tune.items()
                            ]
                        )
                    )
                )
            details[mode].append(dict(param=v, score=float(np.mean(vals))))
        chosen[mode] = max(details[mode], key=lambda v: v["score"])
        print(mode, details[mode], flush=True)
    rival = max(standard, key=lambda k: chosen[k]["score"])
    write(
        "lock.json",
        dict(
            rival=rival,
            chosen=chosen,
            details=details,
            hashes={f.name: digest(f) for f in sorted(root.glob("*.npz"))},
            orders=orders,
            seeds=seeds,
        ),
    )


def evaluate(panel):
    lock = json.loads(Path("lock.json").read_text())
    assert lock["hashes"] == {f.name: digest(f) for f in sorted(root.glob("*.npz"))}
    val = data("validation")
    for t, d in val.items():
        r = rows(panel, t, True)
        assert np.array_equal(d["ids"], [x["idx"] for x in r])
        d["y"] = np.array([x["label"] for x in r])
    ev = frames(val)
    xe = tensors(val, slice(None))
    out = Path("runs")
    out.mkdir()
    for i, order in enumerate(orders):
        for seed in seeds:
            for arm in (
                np.random.default_rng(seed + i)
                .permutation([*modes, "uniform_bias", "matched"])
                .tolist()
            ):
                mode = "no_geometry" if arm == "matched" else arm
                preset = "adaptive" if arm in ("matched", "uniform_bias") else arm
                rec, pred, state = fit(
                    mode, lock["chosen"][preset]["param"], order, seed, ev, xe
                )
                base = out / f"{arm}-{i}-{seed}"
                write(str(base) + ".json", rec)
                np.savez(
                    str(base) + ".npz",
                    **pred,
                    **(
                        {"a": np.stack(state)}
                        if "lora" not in mode
                        else {
                            "a": np.stack([a.numpy() for a, b in state]),
                            "b": np.stack([b.numpy() for a, b in state]),
                        }
                    ),
                )
            print(i, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["tune", "score"])
    parser.add_argument("panel", type=Path)
    parser.add_argument(
        "--transfer", type=Path, help="Use the 360M lock with the small checkpoint"
    )
    args = parser.parse_args()
    panel = prepare_panel(args.panel, backbone="small" if args.transfer else "model")
    if args.transfer:
        if args.phase != "score":
            raise ValueError("No tuning on transfer")
        config = json.loads(args.transfer.read_text())
        assert config["orders"] == [list(o) for o in orders] and config[
            "seeds"
        ] == list(seeds)
        config.update(
            source=digest(args.transfer),
            hashes={f.name: digest(f) for f in sorted(root.glob("*.npz"))},
        )
        write("lock.json", config)
    if args.phase == "tune":
        tune_models()
    else:
        evaluate(panel)
