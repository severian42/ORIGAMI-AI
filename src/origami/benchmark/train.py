"""Train on local, pinned data. Public validation is unavailable to this stage."""

from pathlib import Path
from time import perf_counter
import gc, sys, json, shutil, platform
from importlib.metadata import version
import numpy as np
from .data import batches, encode, load, prepare, FILES, digest, MODEL_REV, DATA_REV
from .engines import Torch, Apple, limited_mlx

ARMS = ("frozen", "ce", "consistency", "origami")


def write(path, body):
    """Publish complete JSON atomically. Never replace another run's work."""
    import os, tempfile

    raw = json.dumps(body, indent=2, allow_nan=False) + "\n"
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw.encode("utf8"))
            f.flush()
            os.fsync(f.fileno())
        os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def publish_or_compare(path, body):
    """Only reuse an interrupted stage if recomputation agrees exactly."""
    if path.exists():
        if json.dumps(
            json.loads(path.read_text(encoding="utf8")), sort_keys=True
        ) != json.dumps(body, sort_keys=True):
            raise ValueError(
                f"Conflicting {path.name}. Preserve this run and inspect its inputs."
            )
    else:
        write(path, body)


def work():
    return dict(views=0, tokens=0, padded=0, batches=0)


def charge(count, x, at):
    count["views"] += len(x)
    count["tokens"] += int(sum(at + 1))
    count["padded"] += int(x.size)
    count["batches"] += 1


def read(model, items, batch, count):
    h = np.empty((len(items), len(items[0]), model.weights().shape[-1]), np.float32)
    for g, x, at in batches(items, batch):
        h[g] = model.read(x, at).reshape(len(g), len(items[0]), -1)
        charge(count, x, at)
    if not np.isfinite(h).all():
        raise ArithmeticError("Nonfinite state")
    return h


def targets(labels, group, k):
    return np.asarray([(labels[i] - r) % k for i in group for r in range(k)], np.int32)


def aligned(logits):
    return np.stack(
        [np.roll(v, r, axis=-1) for r, v in enumerate(logits.transpose(1, 0, 2))],
        axis=1,
    )


def loss(z, y):
    return float((np.logaddexp.reduce(z, axis=-1) - z[np.arange(len(y)), y]).mean())


def objective(h, w, y):
    z = aligned(h.astype(float) @ w.T)
    return (loss(z[:, 0], y) + loss(z.mean(1), y)) * 0.5


@limited_mlx
def train(
    inputs,
    output,
    *,
    task,
    backend,
    seed=39,
    epochs=5,
    batch=8,
    lr=1e-5,
    patience=2,
    device="auto",
    smoke=False,
):
    """Create a new directory and save all arms. No evaluation labels used."""
    started = perf_counter()
    if (
        type(smoke) is not bool
        or any(type(v) is not int or v < 1 for v in (batch, epochs, patience))
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("Invalid execution settings")
    if backend not in ("torch", "mlx") or task not in ("cb", "copa"):
        raise ValueError("Bad task/backend")
    if not (
        1 <= batch <= 32
        and 1 <= epochs <= 100
        and 1 <= patience <= epochs
        and 0 < lr <= 0.001
    ):
        raise ValueError("Check batch, epochs, patience and learning rate")

    from tokenizers import Tokenizer

    root = prepare(inputs)
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    tok = Tokenizer.from_file(str(root / "model/tokenizer.json"))
    rows = load(root, task)
    perm = np.random.default_rng(seed).permutation(len(rows))
    if smoke:
        perm = perm[:30]
    n = len(perm) // 5
    fit = [rows[i] for i in perm[n:]]
    dev = [rows[i] for i in perm[:n]]
    x, ids = encode(tok, task, fit)
    v, _ = encode(tok, task, dev)
    y = np.array([r["label"] for r in fit])
    vy = np.array([r["label"] for r in dev])
    engine = Apple if backend == "mlx" else Torch
    packages = ["numpy", "pyarrow", "tokenizers"] + (
        ["mlx", "mlx-lm"] if backend == "mlx" else ["torch", "transformers"]
    )
    from origami import __version__

    versions = {"origami": __version__}
    for pkg in packages:
        try:
            versions[pkg] = version(pkg)
        except ModuleNotFoundError:
            # Also support a system PyArrow installation without distribution metadata.
            from importlib import import_module

            versions[pkg] = getattr(
                import_module(pkg.replace("-", "_")), "__version__", "unknown"
            )
    conf = dict(
        backend=backend,
        device=device,
        seed=seed,
        epochs=epochs,
        batch=batch,
        lr=lr,
        patience=patience,
        task=task,
        smoke=smoke,
        model=MODEL_REV,
        dataset=DATA_REV,
        inputs=FILES,
        versions=versions,
        python=sys.version.split()[0],
        machine=platform.machine(),
        fit_indices=perm[n:].tolist(),
        dev_indices=perm[:n].tolist(),
        label_ids=ids.tolist(),
    )
    write(output / "config.json", conf)
    for arm in ARMS:
        path = output / arm
        path.mkdir()
        t0 = perf_counter()
        net = engine(root / "model", ids, lr, device)
        if net.count != 134515008:
            raise ValueError("Unexpected model parameter count")
        print(task, arm, net.device, net.count, flush=True)
        ledger = dict(
            parameters=net.count,
            device=net.device,
            setup=perf_counter() - t0,
            updates=work(),
            selection=work(),
            compilation=work(),
            history=[],
        )
        selected = 0
        best = float("inf")
        if arm != "frozen":
            for f in (root / "model").glob("*.json"):
                shutil.copyfile(f, path / f.name)
            for epoch in range(epochs):
                start = perf_counter()
                total = 0.0
                norms = []
                for group, tokens, at in batches(x, batch, seed + epoch):
                    val, norm = net.update(tokens, at, targets(y, group, len(ids)), arm)
                    if not np.isfinite(val + norm) or norm <= 0:
                        raise ArithmeticError("Invalid gradient or loss")
                    if backend == "mlx" and not (len(norms) + 1) % 8:
                        mx = net.e.mx
                        print(
                            "step",
                            len(norms) + 1,
                            "active/cache/peak MiB",
                            *[
                                f() // (1 << 20)
                                for f in (
                                    mx.get_active_memory,
                                    mx.get_cache_memory,
                                    mx.get_peak_memory,
                                )
                            ],
                            flush=True,
                        )
                    norms.append(norm)
                    total += val * len(group)
                    charge(ledger["updates"], tokens, at)
                value = objective(
                    read(net, v, batch, ledger["selection"]), net.weights(), vy
                )
                if not np.isfinite(value):
                    raise ArithmeticError("Nonfinite selection loss")
                if value < best:
                    best = value
                    selected = epoch + 1
                    net.save(path / "next.safetensors")
                    (path / "next.safetensors").replace(path / "model.safetensors")
                event = dict(
                    epoch=epoch + 1,
                    train_loss=total / len(x),
                    dev_loss=value,
                    mean_grad_norm=float(np.mean(norms)),
                    seconds=perf_counter() - start,
                )
                ledger["history"].append(event)
                print(
                    arm,
                    epoch + 1,
                    round(value, 5),
                    round(event["seconds"], 1),
                    flush=True,
                )
                if epoch + 1 >= 2 and epoch + 1 - selected >= patience:
                    break
            del net
            gc.collect()
            net = engine(path, ids, lr, device)
        ledger["selected_epoch"] = selected
        ledger["weights_sha256"] = digest(
            (root / "model" if arm == "frozen" else path) / "model.safetensors"
        )
        w = net.weights()
        a = read(net, v, batch, ledger["compilation"])
        if arm != "frozen" and not np.isclose(
            objective(a, w, vy), best, atol=0.00005, rtol=0.00005
        ):
            raise ValueError("Checkpoint reload did not reproduce the validation loss")
        h = read(net, x, batch, ledger["compilation"])
        np.savez(path / "states.npz", fit=h, dev=a, head=w)
        ledger["states_sha256"] = digest(path / "states.npz")
        if backend == "mlx":
            ledger["process_peak_bytes"] = net.e.mx.get_peak_memory()
        elif net.device == "cuda":
            ledger["process_peak_bytes"] = net.t.cuda.max_memory_allocated()
        ledger["seconds"] = perf_counter() - t0
        write(path / "work.json", ledger)
        del net
        gc.collect()
        if backend == "torch":
            import torch

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
    write(output / "trained.json", dict(seconds=perf_counter() - started))
    return output
