"""Fast, conditional inference for partially observed, independently relabeled group tables."""

import numpy as np


def witness_probe(n, observed, labels, queries, *, limit=12):
    """Return a prediction and number of agreeing peer witnesses (zero on conflict).
    Assumes partial Latin rows/columns, with pair transitions identical on any overlap.
    """
    import torch

    if (
        type(n) != int
        or not 3 <= n <= 128
        or type(limit) != int
        or not 1 <= limit <= 128
    ):
        raise ValueError("Expected small categorical tables")
    if any(
        t.device.type != "cpu" or t.dtype != torch.long or t.ndim != 1 or not t.numel()
        for t in (observed, labels, queries)
    ):
        raise ValueError("Expected CPU long vectors")
    tr, y, q = [t.numpy() for t in (observed, labels, queries)]
    ids = np.r_[tr, q]
    if (
        len(tr) != len(y)
        or len(np.unique(ids)) != len(ids)
        or ids.min() < 0
        or ids.max() >= n * n
        or y.min() < 0
        or y.max() >= n
    ):
        raise ValueError("Expected unique, disjoint pairs and in-range labels")
    i, j = np.divmod(tr, n)
    if len(np.unique(i * n + y)) != len(y) or len(np.unique(j * n + y)) != len(y):
        raise ValueError(
            "Repeated row or column label violates partial Latin assumption"
        )
    t = np.full((n + 1, n + 1), n, dtype=np.int64)
    row = t.copy()
    col = t.copy()
    t[i, j] = y
    row[j, y] = i
    col[i, y] = j

    # For each query choose observed neighboring rows b, then a shared column k.
    # Table entries at n are sentinels. No label is ever imputed recursively.
    def chunk(query):
        a, j = np.divmod(query, n)
        slots = min(limit, n)
        b = np.argpartition((t[:n, j].T == n), slots - 1, axis=1)[:, :slots]
        v = t[b, j[:, None]]
        # Precomputed first shared column per row pair.
        k = shared[a[:, None], b]
        x = t[a[:, None], k]
        z = t[b, k]
        # Rows c,d at peer column l agree on the change z -> x.
        l = np.arange(n)
        c = row[l, x[:, :, None]]
        d = row[l, z[:, :, None]]
        cand = t[c, col[d, v[:, :, None]]]
        cand[(c == a[:, None, None]) | (d == b[:, :, None])] = n
        best = cand.min(axis=(1, 2))
        count = (cand != n).sum(axis=(1, 2))
        conflict = ((cand != n) & (cand != best[:, None, None])).any(axis=(1, 2))
        return np.minimum(best, n - 1), np.where(conflict, 0, count)

    valid = t[:n, :n] != n
    joint = valid[:, None, :] & valid[None, :, :]
    shared = np.where(joint.any(2), joint.argmax(2), n)
    outputs = [chunk(q[k : k + 512]) for k in range(0, len(q), 512)]
    return tuple(torch.from_numpy(np.concatenate(v)) for v in zip(*outputs))


def cautious_release(train, probe, previous, n):
    """Wilson lower endpoint as a conservative decision statistic, not a coverage claim."""
    if n < 1:
        raise ValueError("No witnesses")
    p = probe[1]
    z = 1.645
    lower = (
        p + z * z / (2 * n) - z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    ) / (1 + z * z / n)
    return train[1] >= 0.99 and lower >= 0.92 and previous[1] >= 0.80 and probe[2] > 0


from .relational_gate import RelationalGate


class CautiousGate(RelationalGate):
    """A confirmation rule. Use with probe counts from witness_probe and 25-step updates."""

    def __init__(
        self, model, optimizer, recipe, action_model=None, *, count, force=None
    ):
        if type(count) != int or count <= 0:
            raise ValueError("Expected a positive probe count")
        super().__init__(
            model, optimizer, recipe, action_model, force=force, release="never"
        )
        self.count = count

    def observe(self, step, train, probe=None, features=None):
        if probe is None:
            raise ValueError("Missing probe")
        prev = self.last
        super().observe(step, train, probe, features)
        if self.started is None or step <= self.started:
            return
        h = self.harness
        row = self.log[-1]
        if h.released:
            self.bad = self.bad + 1 if probe[1] < 0.80 else 0
            if self.bad >= 2:
                h.released = False
                self.restarts.append(step)
                row["op"] = "resume"
        elif cautious_release(train, probe, prev, self.count):
            self.bad = 0
            h.released = True
            self.exits.append(step)
            row["op"] = "release"
        row["released"] = h.released
