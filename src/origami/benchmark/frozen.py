"""Build the frozen comparison directly. No teacher or transformer weight updates."""

import gc
from pathlib import Path
from time import perf_counter

from .convergence import limited_mlx, capture, network, work, write, digest
from .deploy import _pack
from .panel import PINS, TASKS, dataset, partition, prepare_panel
from .readouts import fit_receiver


def compile_frozen(
    inputs,
    output,
    *,
    backend,
    size="360M",
    download=False,
    device="auto",
    seed=40,
    budget=2048,
):
    """Fit five task-specific receivers on a frozen 135M or 360M checkpoint."""
    if size not in ("135M", "360M") or backend not in ("mlx", "torch"):
        raise ValueError("Choose 135M or 360M and mlx or torch")
    if (
        type(seed) is not int
        or not 0 <= seed < 2**31
        or type(budget) is not int
        or not 1024 <= budget <= 8192
    ):
        raise ValueError("Invalid seed or token budget")
    out = Path(output)
    if out.exists():
        raise FileExistsError("Choose a fresh output path")
    kind, arm = ("small", "small") if size == "135M" else ("model", "frozen")
    root = prepare_panel(inputs, download=download, backbone=kind)
    return _compile_only(
        root, out, kind, arm, backend=backend, device=device, seed=seed, budget=budget
    )


@limited_mlx
def _compile_only(root, out, kind, arm, *, backend, device, seed, budget):
    start = perf_counter()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    conf = dict(backend=backend, device=device, lr=1.0e-5)
    split = partition(root, seed)
    panels = {key: dataset(root, split, key) for key in ("fit", "dev")}
    net = network(root / kind, arm, conf, panels["fit"]["cb"][1])
    ledger = work()
    fit, dev = (capture(net, panels[k], ledger, budget) for k in ("fit", "dev"))
    del net
    gc.collect()
    scores = {}
    files = {}
    for task in TASKS:
        x, head = fit[task]
        rx, scores[task] = fit_receiver(
            x, panels["fit"][task][2], dev[task][0], panels["dev"][task][2], head, seed
        )
        path = _pack(
            out / (task + ".npz"),
            vars(rx),
            task,
            arm,
            False,
            PINS[kind + "/model.safetensors"],
            kind,
        )
        files[path.name] = digest(path)
    report = dict(
        backend=backend,
        model=kind,
        seed=seed,
        budget=budget,
        scores=scores,
        work=ledger,
        files=files,
        seconds=perf_counter() - start,
    )
    write(out / "compiled.json", report)
    return report
