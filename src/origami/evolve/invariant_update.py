"""Pair selection and updates for a single shared Evolve adapter."""

from __future__ import annotations
import random
import numpy as np
from .consolidation_backend import Batch
from .engram_memory import unit, targets
from .engram import _finite


def take(batch, ix):
    prefix = None
    if batch.prefix is not None:
        import mlx.core as mx

        prefix = batch.prefix[mx.array(ix)]
        mx.eval(prefix)
    return Batch(batch.view.take(ix), prefix)


def choose(view, edges, mode, slots, seed):
    """Choose verified opposites. Prefer nearby cross-class pairs and cover both classes."""
    n = len(view) // 2
    if mode == "full":
        return [(2 * i, 2 * i + 1) for i in range(n)]
    rng = random.Random(seed)
    if mode in ("uniform", "distill", "sequential", "random_pair"):
        return [(2 * i, 2 * i + 1) for i in rng.sample(range(n), slots)]
    x = np.hstack(
        [unit(view.pooled.astype(float)), unit(view.last.astype(float))]
    ) / np.sqrt(2.0)
    a, b = x[::2], x[1::2]
    chosen = []

    def add(i, j):
        chosen.append((2 * i, 2 * j + 1))

    if mode != "central":
        if edges:
            for i in rng.sample(list(edges), min(len(edges), slots // 2)):
                add(i, i)
        else:
            # These are local opposing examples. No claim of monotonicity here.
            for _, i, j in sorted(
                (-float(s), i, j) for (i, j), s in np.ndenumerate(a @ b.T)
            ):
                if all(2 * i != u and 2 * j + 1 != v for u, v in chosen):
                    add(i, j)
                if len(chosen) == slots // 2:
                    break

    def representative(k, rows):
        used = [pair[k] // 2 for pair in chosen]
        residual = (len(used) + 1) * rows.mean(axis=0) - rows[used].sum(axis=0)
        return min(
            (np.linalg.norm(r - residual), i)
            for i, r in enumerate(rows)
            if i not in used
        )[1]

    while len(chosen) < slots:
        add(representative(0, a), representative(1, b))
    return chosen


def schedule(n, sizes, steps, seed, mode):
    """Each update processes eight opposing pairs. Old tasks receive rotating quotas."""
    new = random.Random(seed)
    old = random.Random(seed + 991)
    for j in range(steps):
        m = 4 if sizes and mode != "sequential" else 8
        ix = new.sample(range(n), 8)[:m]
        if m < 8:
            groups = [(4 * j + k) % len(sizes) for k in range(4)]
            for g in sorted(set(groups)):
                offset = n + sum(sizes[:g])
                ix.extend(
                    offset + i for i in old.sample(range(sizes[g]), groups.count(g))
                )
        yield [v for i in ix for v in (2 * i, 2 * i + 1)]


def objective(z, teacher, mode, strength, backend):
    """Cross entropy plus an optional old-answer or joint bottleneck penalty."""
    if backend == "mlx":
        import mlx.core as lib
        from mlx.nn import softplus

        avg = lib.mean
        relu = lambda a: lib.maximum(a, 0.0)
        ref = lib.array(teacher)
    else:
        import torch as lib
        from torch.nn.functional import softplus, relu

        avg = lib.mean
        ref = lib.as_tensor(teacher, dtype=z.dtype, device=z.device)
    loss = (avg(softplus(-z[::2])) + avg(softplus(z[1::2]))) * 0.5
    if not len(teacher):
        return loss
    a = z[-len(teacher) :]
    if mode == "distill":
        return loss + strength * avg((a - ref) ** 2)
    if mode in ("invariant", "boundary_distill", "shuffle", "random_pair"):
        loss = loss + 0.1 * avg((a - ref) ** 2)
    if mode not in ("invariant", "shuffle", "random_pair", "relational"):
        return loss

    def floor(v):
        right = -v[1::2]
        if mode == "shuffle":
            right = lib.concatenate((right[1:], right[:1]))
        return lib.minimum(v[::2], right)

    target = lib.clip(floor(ref), 0.5, 2.0)
    return loss + strength * avg(relu(target - floor(a)))


def fit(reader, batch, n, sizes, targets_old, initial, steps, lr, seed, mode, strength):
    fold = reader.n.fold
    if reader.mlx:
        import mlx.core as mx
        from .apple import _adam

        state = dict(step=0, moments={})
    else:
        import torch

        opt = torch.optim.AdamW(list(fold.params.values()), lr=lr, weight_decay=0.01)
    with reader.mounted(initial):
        for t, ix in enumerate(schedule(n, sizes, steps, seed, mode), 1):
            teach = targets_old[[i - 2 * n for i in ix if i >= 2 * n]]
            if reader.mlx:

                def loss(params):
                    fold.assign(params)
                    return objective(
                        reader._forward(batch, ix), teach, mode, strength, "mlx"
                    )

                params = fold.params
                val, grad = mx.value_and_grad(loss)(params)
                fold.assign(_adam(params, grad, state, lr))
            else:
                opt.zero_grad(set_to_none=True)
                val = objective(
                    reader._forward(batch, ix), teach, mode, strength, "torch"
                )
                val.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(fold.params.values()), 1.0, error_if_nonfinite=True
                )
                opt.step()
            reader.n.work["updates"] += 1
            if t in {1, 2, max(1, steps // 6), steps // 3, 2 * steps // 3, steps}:
                _finite(val.item())
                weights = reader.state()
                length = float(fold.relative())
                if not 0 < length < 1e6:
                    raise ValueError("Invalid adapter update")
                yield weights, dict(step=t, loss=val.item(), norm=length)


def quality(z):
    v = z * targets(len(z))
    return [
        int((v > 0).sum()),
        int((v.reshape(-1, 2) > 0).all(axis=1).sum()),
        float(np.clip(v, -2, 2).mean()),
    ]


def decide(before, after, old, gate):
    losses = int(
        ((before[:old] * targets(old) > 0) & (after[:old] * targets(old) <= 0)).sum()
    )
    new = quality(after[old:])
    eligible = not gate or (losses == 0 and new[0] > quality(before[old:])[0])
    return dict(eligible=eligible, lost=losses, new=new, overall=quality(after))
