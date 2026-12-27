"""Bounded writes at operand positions before full-attention decoder blocks."""

import numpy as np
from .engram import _finite
from .consolidation_backend import matrix


def directions(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if (norm < 1e-10).any():
        raise ValueError("Degenerate residual")
    return _finite(x / norm), norm


def learn(x, cap):
    """Teacher and transported rows alternate in matched pairs, code 0 then 1."""
    u, _ = directions(x)
    missing = (u[::2] - u[1::2]).reshape(-1, 2, x.shape[-1])
    mu = missing.mean(axis=0)
    mag = np.linalg.norm(mu, axis=-1)
    step = mu * np.minimum(1.0, 0.97 * cap / np.maximum(mag, 1e-12))[:, None]
    return step, mag.tolist()


def edit(x, step):
    _, norms = directions(x)
    return _finite(x + norms * step)


def verify_move(start, end, cap):
    distance = _finite(
        np.linalg.norm(end - start, axis=-1) / directions(start)[1].ravel()
    )
    if np.max(distance) > cap + 1e-6:
        raise ValueError("Transport budget exceeded after rounding")
    return distance


def run(layer, rows, slots, choices, sites, cap, offsets=None):
    """One native pass, only touching the marked positions. Fit with paired rows."""
    n, m = layer.n, layer.m
    fit = offsets is None
    table = {} if fit else offsets
    movement, gaps = {}, {}
    a = matrix(rows)
    rr = np.repeat(np.arange(len(rows)), len(slots[0]))
    cc = np.asarray(slots).ravel()
    if len(rr) != len(cc) or any(
        c < 0 or c >= len(rows[i]) - 1 for i, c in zip(rr, cc)
    ):
        raise ValueError("Write must precede readout")
    if fit:
        if len(rows) % 4 or len(cc) != len(rows):
            raise ValueError("Expected two matched pairs per context")
        rr, cc = rr[1::2], cc[1::2]
    idx = np.asarray(choices).ravel()
    if idx.shape != rr.shape or not np.isin(idx, [0, 1]).all():
        raise ValueError("Unknown code")

    def shifted(site, raw):
        if site in movement:
            raise RuntimeError("Duplicate write")
        if fit:
            table[site], gaps[site] = learn(raw, cap)
            raw = raw[1::2]
        return raw, edit(raw, table[site][idx])

    with n._original():
        if layer.mlx:
            import mlx.core as mx
            from mlx_lm.models.base import create_attention_mask

            x = m.embed_tokens(mx.array(a))
            mask = create_attention_mask(x)
            r, c = mx.array(rr), mx.array(cc)
            batch = mx.arange(len(rows))
            stop = mx.array([len(row) - 1 for row in rows])
            for j, block in enumerate(m.layers):
                if j in sites:
                    raw = x[batch, stop - 1] if fit else x[r, c]
                    start, new = shifted(j, np.array(raw.astype(mx.float32), copy=True))
                    # Addition at unique indices, with a check on the *actual* rounded write.
                    x = x.at[r, c].add(mx.array(new).astype(x.dtype) - x[r, c])
                    movement[j] = verify_move(
                        start, np.array(x[r, c].astype(mx.float32), copy=True), cap
                    )
                x = block(x, mask)
            h = m.norm(x[batch, stop])
            head = getattr(n.net, "lm_head", None)
            logits = (
                head(h) if head is not None else m.embed_tokens.as_linear(h)
            ).astype(mx.float32)
            top = mx.argmax(logits, axis=-1)
            peak = mx.max(logits, axis=-1) - mx.logsumexp(logits, axis=-1)
            mx.eval(h, peak, top)
            hidden = np.array(h.astype(mx.float32), copy=True)
            ids, lp = top.tolist(), np.array(peak, copy=True)
        else:
            import torch

            def hook_for(j):
                def hook(module, args):
                    x = args[0]
                    r = torch.as_tensor(rr, device=x.device)
                    c = torch.as_tensor(cc, device=x.device)
                    raw = (
                        x[
                            torch.arange(len(rows), device=x.device),
                            torch.as_tensor(
                                [len(row) - 2 for row in rows], device=x.device
                            ),
                        ]
                        if fit
                        else x[r, c]
                    )
                    start, new = shifted(j, raw.float().cpu().numpy())
                    out = x.clone()
                    out[r, c] = torch.as_tensor(new, device=x.device, dtype=x.dtype)
                    movement[j] = verify_move(
                        start, out[r, c].float().cpu().numpy(), cap
                    )
                    return (out, *args[1:])

                return hook

            hooks = []
            with torch.inference_mode():
                try:
                    for j in sites:
                        hooks.append(m.layers[j].register_forward_pre_hook(hook_for(j)))
                    full = m(
                        input_ids=torch.as_tensor(a, device=n.device, dtype=torch.long),
                        use_cache=False,
                    ).last_hidden_state
                    h = full[
                        torch.arange(len(rows), device=n.device),
                        torch.tensor([len(row) - 1 for row in rows], device=n.device),
                    ]
                    logits = n.net.lm_head(h).float()
                    top = logits.argmax(-1)
                    lp = (logits.amax(-1) - torch.logsumexp(logits, -1)).cpu().numpy()
                    ids = top.tolist()
                    hidden = h.float().cpu().numpy()
                finally:
                    for hook in hooks:
                        hook.remove()
    if tuple(movement) != tuple(sites):
        raise RuntimeError("Incomplete transport")
    return (
        table,
        dict(
            ids=ids,
            log_probability=_finite(lp).tolist(),
            positions=a.size,
            changes={j: v.tolist() for j, v in movement.items()},
            gaps=gaps,
        ),
        _finite(hidden),
    )
