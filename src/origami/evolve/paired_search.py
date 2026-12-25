"""Local, reversible paired classification trials for Evolve."""

import math
import random
from time import perf_counter
import numpy as np
from .discovery import DiscoveryFrame, StrategyDiscovery, _name, _seal
from .mastery import MasterySchedule, _inverse, reciprocal_loss


def _readout(frame, inverse):
    """Flag answer collapse even when individual accuracy looks respectable."""
    from .mastery import reciprocal_readout

    z = frame.scores
    predicted = z.argmax(2)
    unique = (z == z.max(2, keepdims=True)).sum(2) == 1
    counts = np.bincount(predicted[unique], minlength=z.shape[2])
    winners = reciprocal_readout(z, inverse)["classes"]
    both = int(((frame.values()[0] > 0).all(1)).sum())
    return dict(
        choices=counts.tolist(),
        ties=int((~unique).sum()),
        constant=bool(unique.all() and np.count_nonzero(counts) == 1),
        pairs=len(z),
        complete=both,
        pooled=int((winners == frame.targets).all(1).sum()),
    )


def discover(
    e,
    *,
    train,
    development,
    labels,
    inverse,
    protected=(),
    holdout=(),
    plan=None,
    sweeps=1,
    keep_evidence=False,
    strategies=("plain", "hard", "active"),
):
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
    ):
        raise ValueError("Use a fresh session without auxiliary objectives or routing")
    if plan is None:
        plan = StrategyDiscovery()
    if (
        not isinstance(plan, StrategyDiscovery)
        or type(sweeps) != int
        or not 1 <= sweeps <= 16
        or cfg.batch % 2
        or not isinstance(strategies, (tuple, list))
        or not 1 <= len(strategies) <= 3
        or not all(k in ("plain", "hard", "active") for k in strategies)
        or len(set(strategies)) != len(strategies)
        or len(strategies) * plan.pilot > plan.blocks
    ):
        raise ValueError(
            "Check the discovery plan, strategies, sweeps and even batch size"
        )
    if (
        not isinstance(labels, (list, tuple))
        or not 2 <= len(labels) <= 128
        or not all(isinstance(v, str) and v.strip() for v in labels)
    ):
        raise ValueError("Supply distinct output tokens")
    inv = _inverse(inverse, len(labels))
    ids = [e.tok.encode(v, add_special_tokens=False) for v in labels]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != len(ids):
        raise ValueError("Need distinct single-token labels")
    ids = [x[0] for x in ids]
    seen = set()
    keys = set()

    def encode(data, minimum):
        if not isinstance(data, (list, tuple)) or not minimum <= len(data) <= 512:
            raise ValueError("Check pair count (at most 512 per split)")
        rows = []
        target = []
        for r in data:
            if (
                not isinstance(r, dict)
                or not _name(r.get("id"))
                or r["id"] in keys
                or type(r.get("y")) != int
                or not 0 <= r["y"] < len(labels)
                or type(r.get("stage", 1)) != int
                or not 0 <= r.get("stage", 1) <= 99
                or not isinstance(r.get("x"), (list, tuple))
                or len(r["x"]) != 2
            ):
                raise ValueError(
                    "Expected unique IDs, two prompts, valid y and optional stage"
                )
            keys.add(r["id"])
            row = e._prompts(r["x"], seen)
            rows.extend((x, [0], None, None) for x, *_ in row)
            target.append([r["y"], int(inv[r["y"]])])
        return rows, np.asarray(target, dtype=np.int32)

    if not isinstance(holdout, (list, tuple)):
        raise ValueError("Provide holdout pairs as a list or tuple")
    t0 = perf_counter()
    train_rows, y = encode(train, 2)
    dev, targets = encode(development, 2)
    guards, gold = encode(protected, 0)
    n = len(y)
    size = cfg.batch // 2
    if n % size or plan.blocks * sweeps * (n // size) > 65536:
        raise ValueError("Use complete batches and at most 65536 total updates")
    mlx = e.backend == "mlx"
    if mlx:
        import mlx.core as mx
        import mlx.nn as nn
        from .apple import _adam

        columns = mx.array(ids)
    else:
        import torch
        import torch.nn.functional as F

        columns = torch.tensor(ids, device=e.device)

    def forward(rows):
        return e._forward(rows)[0][:, 0, :][:, columns]

    def measure(rows):
        scores = []
        for start in range(0, len(rows), cfg.batch):
            part = rows[start : start + cfg.batch]
            if mlx:
                z = np.asarray(forward(part).astype(mx.float32))
            else:
                with torch.no_grad():
                    z = forward(part).float().cpu().numpy()
            if not np.isfinite(z).all():
                raise ArithmeticError("Invalid development or practice scores")
            scores.append(z)
        return np.concatenate(scores).reshape(-1, 2, len(ids))

    def margins(rows, g):
        z = measure(rows)
        return np.take_along_axis(z, g[:, :, None], 2)[:, :, 0] - np.where(
            np.arange(len(ids)) == g[:, :, None], -np.inf, z
        ).max(2)

    def observe(parent=None, block=0):
        prior = {}
        if guards:
            ok = (margins(guards, gold) > 0).all(1)
            prior = {r["id"]: bool(v) for r, v in zip(protected, ok)}
        return DiscoveryFrame(
            e.fold.identifier(),
            [r["id"] for r in development],
            targets,
            measure(dev),
            prior,
            parent,
            block,
            sweeps * (n // size) if block else 0,
        )

    start = dict(e.work)
    if type(keep_evidence) != bool or (
        keep_evidence and len(dev) * len(ids) * (plan.blocks + 1) > 2000000
    ):
        raise ValueError(
            "Use a Boolean evidence flag and at most two million saved scores"
        )
    evidence = (
        dict(branches={name: [] for name in strategies}) if keep_evidence else None
    )
    init = e.fold.snapshot()
    trace = {k: [] for k in strategies}
    best = {}

    def stream(mode):
        prev = init
        parent = base.checkpoint
        rng = random.Random(cfg.seed)
        schedule = (
            MasterySchedule([r.get("stage", 1) for r in train], seed=cfg.seed)
            if mode == "active"
            else None
        )
        last = None
        opt = e._optimizer()
        step = 0

        def objective(batch, target):
            z = forward(batch)
            if schedule:
                return reciprocal_loss(
                    z.reshape(-1, 2, len(ids)), target[::2], inv, backend=e.backend
                )
            ce = (
                nn.losses.cross_entropy(z, target, reduction="none")
                if mlx
                else F.cross_entropy(z, target, reduction="none")
            ).reshape(-1, 2)
            if mode == "plain":
                return ce.mean()
            worst = ce.max(1) if mlx else ce.amax(1)
            return 0.5 * (ce.mean() + worst.mean())

        if mlx:

            def compute(params, batch, target):
                e.fold.assign(params)
                return objective(batch, target)

            fn = mx.value_and_grad(compute)
        for i in range(1, plan.blocks + 1):
            e.fold.restore(prev)
            if e.fold.identifier() != parent:
                raise RuntimeError("Branch restoration failed")
            losses = []
            orders = []
            for _ in range(sweeps):
                order = schedule.sweep(last) if schedule else rng.sample(range(n), n)
                orders.append(order)
                for j in range(0, n, size):
                    group = order[j : j + size]
                    batch = [train_rows[k * 2 + a] for k in group for a in (0, 1)]
                    target = y[group].ravel()
                    lr = cfg.lr * (
                        0.05
                        + 0.475
                        * (
                            1
                            + math.cos(
                                math.pi * step / (plan.blocks * sweeps * (n // size))
                            )
                        )
                    )
                    if mlx:
                        params = e.fold.params
                        try:
                            loss, grad = fn(params, batch, mx.array(target))
                            mx.eval(loss, grad)
                        finally:
                            e.fold.assign(params)
                    else:
                        opt.zero_grad(set_to_none=True)
                        loss = objective(
                            batch,
                            torch.tensor(target, dtype=torch.long, device=e.device),
                        )
                    v = loss.item()
                    if not math.isfinite(v):
                        raise ArithmeticError("Nonfinite discovery loss")
                    if mlx:
                        e.fold.assign(_adam(params, grad, opt, lr))
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            e.fold.params.values(), 1.0, error_if_nonfinite=True
                        )
                        opt.param_groups[0]["lr"] = lr
                        opt.step()
                    losses.append(v)
                    step += 1
                    e.work["updates"] += 1
                rel = e.fold.relative()
                if rel > cfg.max_relative:
                    e.fold.contract(0.975 * cfg.max_relative / rel)
                last = margins(train_rows, y)
            if e.fold.relative() > cfg.max_relative + 1e-6:
                raise ArithmeticError("Exceeded relative update budget")
            f = observe(parent, i)
            prev = e.fold.snapshot()
            parent = f.checkpoint
            trace[mode].append(
                dict(
                    mean_loss=float(np.mean(losses)),
                    order_digest=_seal(orders),
                    step=step,
                    development=_readout(f, inv),
                )
            )
            if holdout and all(
                not v or f.protected[k] for k, v in base.protected.items()
            ):
                m, ce = f.values()
                key = (
                    int((m > 0).all(1).sum()),
                    int((m > 0).sum()),
                    -float(ce.max(1).mean()),
                )
                if mode not in best or key > best[mode][0]:
                    best[mode] = (key, prev)
            if keep_evidence:
                evidence["branches"][mode].append(f.record())
            yield f

    # Keep work from earlier calls separate from ordinary Evolve.fit reports.
    original = e.work
    e.work = start.copy()
    try:
        base = observe()
        if keep_evidence:
            evidence["reference"] = base.record()
        receipt = plan.run(base, {k: stream(k) for k in strategies})
        audit = None
        if holdout:
            held, g = encode(holdout, 1)
            e.fold.restore(init)
            before = margins(held, g)
            if receipt["action"] == "audit":
                e.fold.restore(best[receipt["winner"]][1])
            if e.fold.identifier() != receipt["checkpoint"]:
                raise RuntimeError("Unbound audit")
            after = margins(held, g)
            a = (before > 0).all(1)
            b = (after > 0).all(1)
            audit = dict(
                pairs=len(held) // 2,
                baseline=int(a.sum()),
                selected=int(b.sum()),
                gained=int((b & ~a).sum()),
                lost=int((a & ~b).sum()),
                before=before.tolist(),
                after=after.tolist(),
                keys=[r["id"] for r in holdout],
            )
        counters = {k: e.work[k] - v for k, v in start.items()}
        if counters["updates"] != receipt["charged"]:
            raise RuntimeError("Unexpected work")
    finally:
        e.work = original
        e.fold.restore(init)
    if e.fold.identifier() != base.checkpoint:
        raise RuntimeError("The starting fold was not restored")
    return dict(
        holdout=audit,
        receipt=receipt,
        trace=trace,
        baseline_readout=_readout(base, inv),
        evidence=evidence,
        work=counters,
        backend=e.backend,
        profile=e.profile,
        seconds=perf_counter() - t0,
        setup_seconds=e._report["setup_seconds"],
        restored=True,
    )
