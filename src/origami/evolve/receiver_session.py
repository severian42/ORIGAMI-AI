"""Reversible model-facing wrapper around the paired receiver policy."""

from __future__ import annotations
from time import perf_counter
from contextlib import contextmanager
from copy import deepcopy
import math, random
import numpy as np
from .discovery import _name
from .mastery import _inverse
from .receiver import ReceiverFrame, ReceiverPolicy


@contextmanager
def _temporary(e):
    e._require("ready")
    work = e.work
    base = e.fold.snapshot()
    key = e.fold.identifier()
    e.work = work.copy()
    try:
        yield
    finally:
        e.work = work
        try:
            e.fold.restore(base)
            if e.fold.identifier() != key:
                raise RuntimeError("Failed to restore original fold")
        except BaseException:
            e.close()
            raise


def _encode(e, rows, keys, seen, forms, *, labeled=True, classes=0):
    if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= 512:
        raise ValueError("Use 1 to 512 paired sources in each split")
    flat = []
    for r in rows:
        if not isinstance(r, dict) or not _name(r.get("id")) or r["id"] in keys:
            raise ValueError("Require distinct source IDs across splits")
        keys.add(r["id"])
        if labeled and (type(r.get("y")) != int or not 0 <= r["y"] < classes):
            raise ValueError("Expected a forward answer index")
        for f in forms:
            if not isinstance(r.get(f), (list, tuple)) or len(r[f]) != 2:
                raise ValueError("Need a pair of prompts for every requested form")
            flat.extend((x, [0], None, None) for x, *_ in e._prompts(r[f], seen))
    return flat


def _logits(e, rows, ids):
    z = e._forward(rows)[0][:, 0, :]
    if e.backend == "mlx":
        import mlx.core as mx

        return z[:, mx.array(ids)].astype(mx.float32)
    return z[:, ids].float()


def _measure(e, rows, ids):
    parts = []
    for j in range(0, len(rows), e.config.batch):
        b = rows[j : j + e.config.batch]
        if e.backend == "mlx":
            v = np.asarray(_logits(e, b, ids))
        else:
            import torch

            with torch.no_grad():
                v = _logits(e, b, ids).cpu().numpy()
        if not np.isfinite(v).all():
            raise ArithmeticError("Nonfinite logits")
        parts.append(v)
    return np.concatenate(parts)


def _update(e, rows, y, ids, opt, lr):
    if e.backend == "mlx":
        import mlx.core as mx
        import mlx.nn as nn
        from .apple import _adam

        def obj(params):
            e.fold.assign(params)
            return nn.losses.cross_entropy(
                _logits(e, rows, ids), mx.array(y), reduction="mean"
            )

        params = e.fold.params
        try:
            loss, g = mx.value_and_grad(obj)(params)
            mx.eval(loss, g)
        finally:
            e.fold.assign(params)
        if not math.isfinite(loss.item()):
            raise ArithmeticError("Nonfinite loss")
        e.fold.assign(_adam(params, g, opt, lr))
    else:
        import torch

        opt.zero_grad(set_to_none=True)
        z = _logits(e, rows, ids)
        loss = torch.nn.functional.cross_entropy(
            z, torch.tensor(y, dtype=torch.long, device=e.device)
        )
        if not math.isfinite(loss.item()):
            raise ArithmeticError("Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            e.fold.params.values(), 1.0, error_if_nonfinite=True
        )
        opt.param_groups[0]["lr"] = lr
        opt.step()
    e.work["updates"] += 1
    return loss.item()


class ReceiverTrial:
    """An in-memory, session-bound decision. No export, serving or automatic promotion."""

    def __init__(
        self, e, report, frames, weights, forms, ids, labels, keys, seen, stats
    ):
        self._engine = e
        self._report = report
        self._frames = tuple(frames)
        self._weights = weights
        self._form = forms[report["choice"]["form"]]
        self._ids = tuple(ids)
        self._labels = tuple(labels)
        self._keys = frozenset(keys)
        self._seen = frozenset(seen)
        self._stats = stats

    @property
    def report(self):
        return deepcopy(self._report)

    @property
    def form(self):
        return self._form

    @property
    def work(self):
        return deepcopy(self._stats)

    def explain(self):
        """Short development-only rationale, including paid and blocked trials."""
        r = self._report
        c = r["choice"]
        total = r["development"] * 2
        original = r["baseline"]["items"]
        take = c["items"]
        failed = len({v["checkpoint"] for v in r["results"] if v["lost"]})
        method = {
            "raw": "the original scores",
            "forward": "the forward question",
            "backward": "the reverse question",
            "pool": "the average of aligned scores",
            "center": "centered scores",
            "ridge": "a linear readout",
            "residual": "a correction based on disagreement",
            "product": "a readout using products of response probabilities",
        }[c["method"]]
        prompt = "original" if self.form == "x" else "alternative"
        notes = [
            f'{c["action"].capitalize()} using {method} and the {prompt} wording.',
            f"The original answered {original}/{total} development questions correctly. The selected option answered {take}/{total}.",
        ]
        if r["diagnostics"][0]["constant"]:
            notes.append("The initial receiver always chose one label.")
        if r["updates_spent"]:
            notes.append(
                f'{r["updates_spent"]} updates spent. The selected checkpoint uses {c["updates"]}.'
            )
            if failed:
                unit = "checkpoint" if failed == 1 else "checkpoints"
                notes.append(f"The protection check excluded {failed} {unit}.")
        elif (
            r["sufficient"]
            and r["policy"]["max_updates"]
            and r["policy"]["rule"] not in ("preserve", "pool", "frozen")
        ):
            notes.append("The frozen choice reached the early stopping threshold.")
        else:
            notes.append("No training candidate was evaluated.")
        if not r["protected_successes"]:
            notes.append("No previous successes were checked.")
        return " ".join(notes)

    def verify(self):
        """Recompute the selected action from the captured observations."""
        return ReceiverPolicy(**self._report["policy"]).verify(
            self._report, self._frames[0], trials=self._frames[1:]
        )

    def predict(self, rows):
        """Score fresh paired questions in this open session, always restoring its starting fold."""
        e = self._engine
        e._require("ready")
        t = perf_counter()
        if e.fold.identifier() != self._frames[0].checkpoint:
            raise RuntimeError("Model state changed")
        flat = _encode(
            e, rows, set(self._keys), set(self._seen), (self.form,), labeled=False
        )
        c = self._report["choice"]
        start = e.work.copy()
        with _temporary(e):
            if self._weights is not None:
                e.fold.restore(self._weights)
            if e.fold.identifier() != c["checkpoint"]:
                raise RuntimeError("Candidate mismatch")
            z = _measure(e, flat, list(self._ids)).reshape(len(rows), 2, len(self._ids))
            pred = ReceiverPolicy.predict(
                self._report, z, checkpoint=c["checkpoint"], form=c["form"]
            )
            work = {k: e.work[k] - v for k, v in start.items()}
        results = [
            dict(
                id=r["id"],
                indices=y.tolist(),
                answers=[None if j < 0 else self._labels[j] for j in y],
            )
            for r, y in zip(rows, pred)
        ]
        return dict(rows=results, work=work, seconds=perf_counter() - t)


def engineer(
    e,
    *,
    train,
    development,
    labels,
    inverse,
    protected=(),
    epochs=(1, 4, 8),
    policy=None,
):
    t = perf_counter()
    e._require("ready")
    cfg = e.config
    if (
        e._seen
        or cfg.selective
        or cfg.scoped
        or cfg.receiver_weight
        or cfg.curriculum != "off"
        or cfg.format_objective != "off"
        or cfg.step_projection
        or cfg.project
        or cfg.interference
        or cfg.batch % 2
    ):
        raise ValueError(
            "Use a fresh paired session with even batches and no auxiliary objectives"
        )
    p = ReceiverPolicy() if policy is None else policy
    if not isinstance(p, ReceiverPolicy):
        raise TypeError("Provide a ReceiverPolicy")
    if (
        not isinstance(labels, (list, tuple))
        or not 2 <= len(labels) <= 64
        or not all(isinstance(v, str) and v.strip() for v in labels)
    ):
        raise ValueError("Use 2–64 single-token labels")
    tokens = [e.tok.encode(v, add_special_tokens=False) for v in labels]
    if any(len(a) != 1 for a in tokens) or len({a[0] for a in tokens}) != len(labels):
        raise ValueError("Each candidate must map to a different single token")
    ids = [a[0] for a in tokens]
    inv = _inverse(inverse, len(labels))
    if (
        not isinstance(epochs, (tuple, list))
        or not 1 <= len(epochs) <= 4
        or any(type(i) != int or not 1 <= i <= 128 for i in epochs)
        or sorted(set(epochs)) != list(epochs)
    ):
        raise ValueError("Provide 1–4 increasing positive epochs up to 128")
    if (
        not all(isinstance(s, (list, tuple)) for s in (train, development, protected))
        or min(len(train), len(development)) < 2
    ):
        raise ValueError("Supply at least two paired training and development sources")
    all_rows = [*train, *development]
    if any(not isinstance(r, dict) for r in all_rows):
        raise ValueError("Use paired records")
    forms = ("x", "alt") if any("alt" in r for r in all_rows) else ("x",)
    keys, seen = set(), set()
    rows = _encode(e, train, keys, seen, forms, classes=len(ids))
    rows += _encode(e, development, keys, seen, forms, classes=len(ids))
    guards = (
        _encode(e, protected, keys, seen, ("x",), classes=len(ids)) if protected else []
    )
    stride = cfg.batch // 2
    n = len(train)
    budget = epochs[-1] * (n // stride)
    can_train = p.max_updates > 0 and p.rule not in ("pool", "frozen", "preserve")
    if can_train and (n % stride or budget > p.max_updates):
        raise ValueError("Use complete batches and fit the declared update budget")
    if can_train and e.fold.count * 4 * len(epochs) > 512 * 1024**2:
        raise ValueError(
            "Reduce rank, depth or checkpoint count to stay within the snapshot limit"
        )
    names = [r["id"] for r in all_rows]
    target = np.array([r["y"] for r in all_rows], dtype=np.int32)
    y = np.stack([target, inv[target]], axis=1)
    trace = []
    frames = []
    snapshots = {}
    start = e.work.copy()

    def observe(step=0):
        checks = {}
        if protected:
            z = _measure(e, guards, ids).reshape(-1, 2, len(ids))
            for r, response in zip(protected, z):
                gold = [r["y"], inv[r["y"]]]
                checks[r["id"]] = bool(
                    all(
                        (a > a[j]).sum() == 0 and (a == a[j]).sum() == 1
                        for a, j in zip(response, gold)
                    )
                )
        score = _measure(e, rows, ids).reshape(len(names), len(forms), 2, len(ids))
        frame = ReceiverFrame(
            e.fold.identifier(),
            names,
            target,
            score,
            checks,
            step,
            frames[-1].checkpoint if frames else None,
        )
        frames.append(frame)
        return frame

    def trial():
        rng = random.Random(cfg.seed)
        opt = e._optimizer()
        step = 0
        for epoch in range(1, epochs[-1] + 1):
            order = rng.sample(range(n), n)
            losses = []
            for offset in range(0, n, stride):
                group = order[offset : offset + stride]
                batch = [
                    rows[2 * (i * len(forms) + (i + epoch) % len(forms)) + j]
                    for i in group
                    for j in (0, 1)
                ]
                lr = cfg.lr * (0.05 + 0.475 * (1 + math.cos(math.pi * step / budget)))
                losses.append(_update(e, batch, y[group].flatten(), ids, opt, lr))
                step += 1
            norm = e.fold.relative()
            if norm > cfg.max_relative:
                e.fold.contract(0.975 * cfg.max_relative / norm)
            if not math.isfinite(norm) or e.fold.relative() > cfg.max_relative + 1e-6:
                raise ArithmeticError("Exceeded update cap")
            trace.append(
                dict(
                    epoch=epoch, loss=float(np.mean(losses)), relative_before_limit=norm
                )
            )
            if epoch in epochs:
                f = observe(step)
                snapshots[f.checkpoint] = e.fold.snapshot()
                yield f

    with _temporary(e):
        initial = observe()
        report = p.run(initial, calibration_size=n, inverse=inverse, trials=trial())
        counters = {k: e.work[k] - v for k, v in start.items()}
        if counters["updates"] != report["updates_spent"]:
            raise RuntimeError("Work mismatch")
        chosen = report["choice"]
        state = snapshots[chosen["checkpoint"]] if chosen["updates"] else None
    info = dict(
        counters=counters,
        trace=trace,
        seconds=perf_counter() - t,
        backend=e.backend,
        setup_seconds=e._report["setup_seconds"],
        profile=e.profile,
        restored=True,
    )
    return ReceiverTrial(e, report, frames, state, forms, ids, labels, keys, seen, info)
