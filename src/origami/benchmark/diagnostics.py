"""Read-only, label-free diagnostics. Nothing here trains or selects a receiver."""

import numpy as np

from .train import aligned
from .panel import MODELS, TASKS
from .trial import locked, checked_cost
from .convergence import read_json


def observable_motion(states, rows):
    """Fraction of within-item movement visible in native answer-score differences."""
    h, w = np.asarray(states, float), np.asarray(rows, float)
    if (
        h.ndim != 3
        or h.shape[1:] != w.shape
        or min(h.shape) < 1
        or h.shape[1] < 2
        or not np.isfinite(h).all()
        or not np.isfinite(w).all()
    ):
        raise ValueError("Expected complete cyclic views and their answer rows")
    centered = w - w.mean(axis=0)
    _, s, v = np.linalg.svd(centered, full_matrices=False)
    rank = int(np.sum(s > s[0] * max(w.shape) * np.finfo(float).eps))
    movement = h - h.mean(axis=1, keepdims=True)
    total = np.sum(movement**2, axis=(1, 2))
    seen = np.sum((movement @ v[:rank].T) ** 2, axis=(1, 2))
    fraction = np.divide(seen, total, where=total > 0, out=np.zeros_like(total))
    if fraction.max() > 1 + 1.0e-10:
        raise ArithmeticError("Projection increased norm")
    logits = h @ w.T
    winners = (logits.argmax(2) + np.arange(len(w))) % len(w)
    agreement = (winners == winners[:, :1]).all(axis=1)
    response = aligned(logits)
    response -= response.mean(axis=2, keepdims=True)
    spread = response - response.mean(axis=1, keepdims=True)
    return dict(
        items=len(h),
        rank=rank,
        dimensions=h.shape[-1],
        stable=int(agreement.sum()),
        zero_motion=int((total == 0).sum()),
        visible_fraction=float(fraction.mean()),
        rms_order_error=float(np.sqrt(np.mean(spread**2))),
    )


def motion_report(out):
    """Reuse the locked captures. No text, answer keys or additional model calls."""
    locked(out)
    rows = {}
    for arm in MODELS:
        checked_cost(out, arm)
        rows[arm] = {}
        with np.load(out / "observations" / (arm + ".npz"), allow_pickle=False) as z:
            for t in TASKS:
                with np.load(
                    out / "readouts" / arm / (t + ".npz"), allow_pickle=False
                ) as r:
                    rows[arm][t] = observable_motion(z[t], r["head"])
    live = {}
    for t, traces in read_json(out / "steering-trace.json")["traces"].items():
        per_layer = {}
        for r in traces:
            base = np.array(r["base"])
            pred = r["predictions"]
            if (
                base.argmax() != pred["first_read"]
                or (base + r["effect"]).argmax() != pred["native"]
            ):
                raise ValueError("Steering trace disagrees with recorded answer")
            per_layer.setdefault(str(r["layer"]), []).append(r)

        def summarize(group):
            return dict(
                items=len(group),
                flips=sum(
                    r["predictions"]["first_read"] != r["predictions"]["native"]
                    for r in group
                ),
                mean_strength=float(np.mean([r["strength"] for r in group])),
                final_distance=float(np.mean([r["drift"][-1] for r in group])),
                mean_spread={
                    k: float(np.mean([np.ptp(r[k]) for r in group]))
                    for k in ("effect", "shuffled", "unfiltered")
                },
            )

        live[t] = dict(
            overall=summarize(traces),
            layers={l: summarize(group) for l, group in per_layer.items()},
        )
    return dict(readout=rows, live=live)
