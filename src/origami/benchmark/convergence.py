"""All-parameter multi-task runs with held-out stopping and checkpoint verification."""

from pathlib import Path
import gc, json, platform, shutil
from time import perf_counter
from importlib.metadata import version
import numpy as np
from .panel import PINS, TASKS, ARMS, prepare_panel, partition, dataset, batches, digest
from .train import write, targets, work, charge, objective
from .engines import Apple, Torch, limited_mlx


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def stop(history, patience=2, delta=0.005):
    """Compare against the last substantial improvement. Keep the absolute minimum separately."""
    anchor = float("inf")
    last = 0
    for i, v in enumerate(history, 1):
        if not np.isfinite(v):
            raise ArithmeticError("Nonfinite development loss")
        if anchor - v >= delta:
            anchor, last = v, i
    return len(history) >= 4 and len(history) - last >= patience


def set_head(net, ids):
    if isinstance(net, Apple):
        net.ids = net.e.mx.array(ids)
    else:
        net.ids = net.t.as_tensor(ids, dtype=net.t.long, device=net.device)


def network(folder, kind, conf, ids):
    net = (Apple if conf["backend"] == "mlx" else Torch)(
        folder, ids, conf["lr"], conf["device"]
    )
    if net.count != (134515008 if kind == "small" else 361821120):
        raise ValueError("Wrong model parameter count")
    return net


def capture(net, panels, count, budget):
    # Length packing across tasks retains the original per-item and per-view order.
    items = [i for t in TASKS for i in panels[t][0]]
    found = [None] * len(items)
    for group, x, at in batches(items, budget):
        h = net.read(x, at).reshape(len(group), -1, net.weights().shape[-1])
        if not np.isfinite(h).all():
            raise ArithmeticError("Nonfinite state")
        for j, state in zip(group, h, strict=True):
            found[j] = state
        charge(count, x, at)
    out = {}
    start = 0
    for t, (xs, ids, _) in ((t, panels[t]) for t in TASKS):
        set_head(net, ids)
        out[t] = (np.stack(found[start : start + len(xs)]), net.weights())
        start += len(xs)
    return out


def dev_loss(net, dev, count, budget):
    states = capture(net, dev, count, budget)
    parts = {t: objective(*states[t], dev[t][2]) for t in TASKS}
    score = float(np.mean(list(parts.values())))
    if not np.isfinite(score):
        raise ArithmeticError("Nonfinite development loss")
    return score, parts


def _arm(root, out, arm, conf, fit, dev, steps):
    t0 = perf_counter()
    path = out / arm
    path.mkdir()
    for f in (root / "model").glob("*.json"):
        shutil.copyfile(f, path / f.name)
    ids = fit["cb"][1]
    model = network(root / "model", arm, conf, ids)
    budget = conf["budget"]
    log = dict(
        device=model.device,
        parameters=model.count,
        setup=perf_counter() - t0,
        updates=work(),
        selection=work(),
        reload=work(),
        history=[],
    )
    print(arm, model.count, model.device, "updates per epoch", len(steps), flush=True)
    best = float("inf")
    series = []
    selected = 0
    for epoch in range(1, conf["epochs"] + 1):
        start = perf_counter()
        norms = []
        losses = []
        for i in np.random.default_rng(conf["seed"] + epoch).permutation(len(steps)):
            x, at, y, k = steps[i]
            set_head(model, ids[:k])
            val, norm = model.update(x, at, y, arm)
            if not np.isfinite(val + norm) or norm <= 0:
                raise ArithmeticError("Invalid update")
            charge(log["updates"], x, at)
            norms.append(norm)
            losses.append(val)
            if conf["backend"] == "mlx" and len(norms) % 25 == 0:
                mx = model.e.mx
                print(
                    arm,
                    epoch,
                    len(norms),
                    "peak MiB",
                    mx.get_peak_memory() // (1 << 20),
                    "s",
                    round(perf_counter() - start, 2),
                    flush=True,
                )
        score, parts = dev_loss(model, dev, log["selection"], budget)
        series.append(score)
        if score < best:
            selected = epoch
            best = score
            model.save(path / "next.safetensors")
            (path / "next.safetensors").replace(path / "model.safetensors")
        event = dict(
            epoch=epoch,
            train_step_mean=float(np.mean(losses)),
            dev=score,
            task_dev=parts,
            mean_grad_norm=float(np.mean(norms)),
            seconds=perf_counter() - start,
        )
        write(path / f"epoch-{epoch}.json", event)
        log["history"].append(event)
        print(
            "epoch",
            arm,
            epoch,
            round(score, 5),
            "best",
            selected,
            "seconds",
            round(event["seconds"], 1),
            flush=True,
        )
        if stop(series):
            break
    log.update(selected_epoch=selected, converged=stop(series), dev=best)
    if conf["backend"] == "mlx":
        log["peak_bytes"] = model.e.mx.get_peak_memory()
    del model
    gc.collect()
    check = network(path, arm, conf, ids)
    value, _ = dev_loss(check, dev, log["reload"], budget)
    if not np.isclose(value, best, rtol=5e-5, atol=5e-5):
        raise ArithmeticError("Reload mismatch")
    log.update(
        reloaded=value,
        weights=digest(path / "model.safetensors"),
        seconds=perf_counter() - t0,
    )
    write(path / "work.json", log)
    print(
        "completed",
        arm,
        "converged",
        log["converged"],
        "seconds",
        round(log["seconds"], 2),
        flush=True,
    )
    return log


def train_panel(
    inputs,
    output,
    *,
    backend,
    device="auto",
    seed=40,
    epochs=16,
    budget=2048,
    smoke=False,
):
    """Train three fresh copies. Smoke uses training rows only for labels and one epoch."""
    if (
        backend not in ("mlx", "torch")
        or type(smoke) is not bool
        or type(seed) is not int
        or not 0 <= seed <= 2**31 - 1
        or type(epochs) is not int
        or not 4 <= epochs <= 100
        or type(budget) is not int
        or not 1024 <= budget <= 8192
    ):
        raise ValueError("Check seed, backend, epochs and padded token budget")
    return _train(
        inputs,
        output,
        backend=backend,
        device=device,
        seed=seed,
        epochs=epochs,
        budget=budget,
        smoke=smoke,
    )


@limited_mlx
def _train(inputs, output, *, backend, device, seed, epochs, budget, smoke):
    root = prepare_panel(inputs)
    out = Path(output)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    begin = perf_counter()
    split = partition(root, seed, smoke)
    fit = dataset(root, split, "fit")
    dev = dataset(root, split, "dev")
    items = [item for xs, _, _ in fit.values() for item in xs]
    labels = np.concatenate([y for _, _, y in fit.values()])
    if not all(
        np.array_equal(ids, fit["cb"][1][: len(ids)]) for _, ids, _ in fit.values()
    ):
        raise ValueError("Choice token IDs disagree")
    steps = []
    for group, x, at in batches(items, budget):
        k = len(items[group[0]])
        steps.append((x, at, targets(labels, group, k), k))
    from origami import __version__
    import pyarrow

    pkgs = ["tokenizers", "numpy"] + (
        ["mlx", "mlx-lm"] if backend == "mlx" else ["torch", "transformers"]
    )
    config = dict(
        backend=backend,
        device=device,
        seed=seed,
        epochs=1 if smoke else epochs,
        lr=1e-5,
        smoke=smoke,
        budget=budget,
        partition=split,
        inputs=PINS,
        origami=__version__,
        python=platform.python_version(),
        pyarrow=pyarrow.__version__,
        versions={pkg: version(pkg) for pkg in pkgs},
    )
    write(out / "panel.json", config)
    logs = {}
    for arm in ARMS:
        logs[arm] = _arm(root, out, arm, config, fit, dev, steps)
        gc.collect()
        if backend == "mlx":
            import mlx.core as mx

            mx.clear_cache()
    write(
        out / "trained.json",
        dict(
            seconds=perf_counter() - begin,
            config=digest(out / "panel.json"),
            logs={arm: digest(out / arm / "work.json") for arm in ARMS},
            converged=all(x["converged"] for x in logs.values()),
        ),
    )
    return out
