"""Native MLX compiler optimization. Inference profiles remain plain JSON."""

import mlx.core as mx
import numpy as np

from .graph import DIM, pack


def batch(graphs):
    n, t, features, offsets, locations, end, target = pack(graphs)
    counts = np.diff(np.append(offsets, len(features)))
    bags = np.repeat(np.arange(len(offsets)), counts)
    return (
        n,
        t,
        *(
            mx.array(a.astype(np.int32))
            for a in (features, bags, locations, end, target)
        ),
    )


def forward(w, b):
    n, t, features, bags, where, end, target = b
    count = end.size
    flat = mx.zeros((count, t, n, n))
    if where.shape[0]:
        v = mx.zeros((where.shape[0],)).at[bags].add(w[features])
        flat = flat.at[tuple(where.T)].add(mx.exp(mx.clip(v, -30, 30)))
    mat = flat + mx.eye(n)
    mat = mat / mat.sum(-1, keepdims=True)
    p = mx.eye(n)[end][:, None, :]
    for i in range(t):
        p = p @ mat[:, i]
    return mx.take_along_axis(mx.pad(p[:, 0], [(0, 0), (0, 1)]), target, axis=1)


def optimize(data, initial, rng, epochs, lr, decay, contrast):
    w = mx.array(np.asarray(initial, np.float32))
    m = v = 0.0
    step = 0
    history = []
    for _ in range(epochs):
        losses = []
        for k in rng.permutation(len(data)):
            inputs, y, pairs = data[k]

            def objective(weights):
                p = forward(weights, inputs)
                ce = -mx.log(mx.maximum(p[mx.arange(y.size), y], 1e-15)).mean()
                if pairs.shape[0]:
                    a, c = pairs.T
                    e = p - mx.eye(p.shape[1])[y]
                    ce = ce + contrast * mx.sum(mx.square(e[a] - e[c]), axis=1).mean()
                # Preserve a zero derivative even for a batch without links.
                return ce + 0 * weights.sum()

            loss, g = mx.value_and_grad(objective)(w)
            norm = mx.linalg.norm(g)
            g = g * mx.minimum(1.0, 5.0 / (norm + 1e-6))
            step += 1
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            w = (1 - lr * decay) * w - lr * (m / (1 - 0.9**step)) / (
                mx.sqrt(v / (1 - 0.999**step)) + 1e-8
            )
            mx.eval(loss, norm, w, m, v)
            if not np.isfinite([norm.item(), loss.item()]).all():
                raise FloatingPointError("Invalid compiler training")
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    return np.asarray(w).astype(float), history


def train(graphs, labels, groups, *, epochs, seed, strength, lr, size, shuffled):
    rng = np.random.default_rng(seed)
    initial = rng.normal(0, 0.01, DIM)
    buckets = {}
    for i, key in enumerate(groups):
        buckets.setdefault(key, []).append(i)
    blocks = []
    ids = []
    values = list(buckets.values())
    for k in rng.permutation(len(values)):
        ids.extend(values[k])
        if len(ids) >= size:
            blocks.append(ids)
            ids = []
    if ids:
        blocks.append(ids)
    data = []
    for ids in blocks:
        idx = {}
        pairs = []
        for j, i in enumerate(ids):
            base = idx.setdefault(groups[i], j)
            if base != j:
                pairs.append([base, j])
        pair = np.asarray(pairs, np.int32).reshape(-1, 2)
        if shuffled and len(pair):
            pair[:, 1] = np.roll(pair[:, 1], 1)
        data.append(
            (
                batch([graphs[i] for i in ids]),
                mx.array([labels[i] for i in ids]),
                mx.array(pair),
            )
        )
    if strength and not any(p.shape[0] for _, _, p in data):
        raise ValueError("Relational fitting requires grouped variants")
    return optimize(data, initial, rng, epochs, lr, 0.02, strength)


def adapt(weights, graphs, labels, steps, lr, contrast):
    data = [(batch(graphs), mx.array(labels), mx.arange(len(labels)).reshape(-1, 2))]
    return optimize(data, weights, np.random.default_rng(0), steps, lr, 0.01, contrast)[
        0
    ]
