"""Prospective old-answer checks for tentative LoRA optimizer segments."""

from __future__ import annotations
import numpy as np
from .delta import anchor, midpoint, replace_block


def margins(net, rows):
    """Worst correct-token logit gap to any other token under the gold prefix."""
    if net.backend == "mlx":
        import mlx.core as mx

        z, y = net._forward(rows)
        good = mx.maximum(y, 0)
        value = mx.take_along_axis(z, good[..., None], axis=-1)[..., 0]
        other = mx.max(
            mx.where(mx.arange(z.shape[-1]) == good[..., None], -mx.inf, z), axis=-1
        )
        m = mx.min(mx.where(y != -100, value - other, mx.inf), axis=1)
        a = np.array(m.astype(mx.float32), copy=True)
    else:
        import torch

        with torch.no_grad():
            z, y = net._forward(rows)
            ids = y.clamp_min(0).unsqueeze(-1)
            v = z.gather(-1, ids).squeeze(-1)
            other = z.scatter(-1, ids, float("-inf")).amax(-1)
            a = (
                (v - other)
                .masked_fill(y == -100, float("inf"))
                .amin(1)
                .float()
                .cpu()
                .numpy()
            )
    if not np.isfinite(a).all():
        raise ArithmeticError("Nonfinite receiver margins")
    return a.astype(float)


def probe(net, bank, check):
    result = {}
    for k, rows in sorted(bank.items()):
        vals = []
        for i in range(0, len(rows), 8):
            check()
            vals.extend(margins(net, rows[i : i + 8]).tolist())
        result[k] = vals
    return result


def extrapolate(start, half):
    return {
        k: [2 * b - a for a, b in zip(x, half[k], strict=True)]
        for k, x in start.items()
    }


def risk(reference, values, old, reserve):
    """Count old sign crossings, eroded safety margins and new successes."""
    losses = 0
    erosion = 0.0
    hits = 0
    utility = 0.0
    for k in sorted(reference):
        for base, now in zip(reference[k], values[k], strict=True):
            if k in old and base > 0:
                losses += int(now <= 0)
                erosion += max(0.0, min(base * reserve, 1.0) - now)
            if k not in old or base <= 0:
                hits += int(now > 0)
                utility += float(np.tanh(now / 2))
    return losses, round(erosion, 6), -hits, round(-utility, 6)


def forecast_counts(reference, predicted, actual, old):
    counts = dict(tp=0, fp=0, tn=0, fn=0)
    for k in sorted(old):
        for r, p, a in zip(reference[k], predicted[k], actual[k], strict=True):
            if r > 0:
                key = ("t" if (p <= 0) == (a <= 0) else "f") + ("p" if p <= 0 else "n")
                counts[key] += 1
    return counts


def select(reference, old, reserve, options, *, recovery=False):
    def order(k):
        # Deterministic even after sorted-key JSON serialization.
        priority = 2 if k == "revert" else 1 if k.startswith("restore.") else 0
        order = risk(reference, options[k], old, reserve)
        if recovery:
            # Keep old sign crossings first. Permit a smaller safety cushion
            # for a newly correct answer inside an isolated training branch.
            losses, erosion, gain, utility = order
            order = losses, gain, erosion, utility
        return order, priority, k

    return min(options, key=order)


def intervene(
    net, start, root, before, reference, old, witnesses, cfg, check, *, boundary=None
):
    """Preview a provisional segment, repair its blocks, then choose one state.

    The isolated optimizer's current tensors have not been promoted. Every
    alternative is measured on the same development rows. No audit is read.
    """
    raw = net.fold.snapshot()
    record = {"raw_id": net.fold.identifier()}
    candidate = raw
    predicted = None

    def look(s):
        net.fold.restore(s)
        return probe(net, witnesses, check)

    if cfg.predictive:
        record["half"] = look(midpoint(start, raw))
        predicted = extrapolate(before, record["half"])
        record["prediction"] = predicted
        observed = look(raw)
        record["unrepaired"] = observed
        record["confusion"] = forecast_counts(reference, predicted, observed, old)
    if cfg.anchored:
        rate = cfg.rate
        if predicted is not None and risk(reference, predicted, old, cfg.reserve)[
            :2
        ] != (0, 0):
            rate = min(1.0, rate * 2)
        candidate, details = anchor(raw, root, rate)
        record.update(rate=rate, blocks=details)
    choice = "anchored" if cfg.anchored else "raw"
    if cfg.predictive:
        actual = look(candidate) if cfg.anchored else observed
        options = {choice: actual}
        alarm = any(
            risk(reference, z, old, cfg.reserve)[:2] != (0, 0)
            for z in (predicted, actual)
        )
        recovery = cfg.mode == "recovery"
        if alarm:
            if not recovery:
                options["revert"] = before
            elif boundary is not None:
                options["revert"] = boundary[1]
            if cfg.repair:
                layers = sorted(
                    {k.partition(".")[0] for k in raw}, key=int, reverse=True
                )
                for layer in layers[: cfg.max_blocks]:
                    options["restore." + layer] = look(
                        replace_block(candidate, start, layer)
                    )
            choice = select(reference, old, cfg.reserve, options, recovery=recovery)
            if choice == "revert":
                candidate = boundary[0] if recovery else start
            elif choice.startswith("restore."):
                candidate = replace_block(candidate, start, choice.partition(".")[2])
        record.update(options=options, alarm=alarm)
        before = options[choice]
    net.fold.restore(candidate)
    record.update(choice=choice, final_id=net.fold.identifier())
    return before, record
