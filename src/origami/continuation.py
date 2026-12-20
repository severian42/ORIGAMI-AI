"""Offline MLX scoring of the first four observed tokens after a proposed gap."""

import numpy as np
from time import perf_counter as clock


def score_board(m, t, lf, heads, suffix, ids, kind, tag="", *, crossed=None):
    """Score aligned suffixes with optional within-quartet swaps on SmolLM2."""
    import mlx.core as mx
    import mlx.nn as nn

    if (
        kind not in ("smol", "lfm")
        or len(heads) != len(suffix)
        or len(heads) != ids.shape[1]
        or len(heads) % 4
    ):
        raise ValueError("expected aligned quartets and either smol or lfm")
    if crossed is None:
        crossed = kind == "smol"
    if crossed and kind != "smol":
        raise ValueError("crossing requires the small observer")
    start = clock()
    a = dict(ids=ids)
    n = len(heads)
    bos = 0 if kind == "smol" else 124894
    enc = lambda s: t.encode(s, add_special_tokens=False).ids
    left = [[bos] + enc(s) for s in heads]
    right = [enc(s)[:4] for s in suffix]
    foil = np.roll(np.arange(n).reshape(-1, 4), -1, axis=1).ravel()
    contexts = [(0, 0), (0, 1), (1, 0), (1, 1)] if crossed else [(0, 0)]
    keys = {}
    candidate = {}
    idx = np.full((*a["ids"].shape, len(contexts)), -1, "i")
    for i in range(n):
        for ix, (u, v) in enumerate(contexts):
            h = foil[i] if u else i
            j = foil[i] if v else i
            if not right[j]:
                continue
            for b, row in enumerate(a["ids"][:, i]):
                for slot, w in enumerate(row):
                    key = (h, j, int(w))
                    if key not in keys:
                        keys[key] = len(keys)
                    idx[b, i, slot, ix] = keys[key]
    lens = []
    lines = []
    arities = []
    for h, j, w in keys:
        if w not in candidate:
            candidate[w] = enc(lf.decode([w]))
        if kind == "lfm":
            assert candidate[w] == [w]
        lines.append(left[h] + candidate[w] + right[j])
        lens.append(len(lines[-1]))
        arities.append(len(right[j]))
    prep = clock() - start
    order = np.argsort(lens, kind="stable")
    costs = np.zeros((len(lines) + 1, 4), "f")
    size = 192 if kind == "smol" else 64
    n_tokens = 0
    tic = clock()
    for z0 in range(0, len(order), size):
        ix = order[z0 : z0 + size]
        x = np.zeros((len(ix), lens[ix[-1]]), "i")
        rr = []
        qq = []
        kk = []
        for row, index in enumerate(ix):
            line = lines[index]
            l = len(line)
            cnt = arities[index]
            x[row, :l] = line
            rr.extend([row] * cnt)
            qq.extend(range(l - cnt - 1, l - 1))
            kk.extend(range(cnt))
        xx = mx.array(x)
        r1 = np.array(rr, "i")
        q1 = np.array(qq, "i")
        n_tokens += x.size
        emb = m.model.embed_tokens
        h = m.model(xx)
        z = emb.as_linear(h[mx.array(r1), mx.array(q1)]).astype(mx.float32)
        target = mx.array(x[r1, q1 + 1])
        loss = nn.losses.cross_entropy(z, target)
        costs[ix[r1], kk] = np.asarray(loss)
        if z0 == 0:
            baseline = m(xx[:2]).astype(mx.float32)
            check = nn.losses.cross_entropy(baseline[:, :-1], xx[:2, 1:])
            ref = np.asarray(check)[r1[r1 < 2], q1[r1 < 2]]
            assert np.max(np.abs(np.asarray(loss)[r1 < 2] - ref)) < 0.8
        if tag and z0 % (size * 160) == 0:
            print(kind, tag, z0, len(order), round(clock() - tic, 2), flush=True)
    duration = clock() - tic
    assert np.isfinite(costs).all()
    return dict(
        nll=costs[idx],
        length=np.array(list(map(len, right))),
        seconds=duration,
        prep=prep,
        records=len(lines),
        tokens=n_tokens,
    )
