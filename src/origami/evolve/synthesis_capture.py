"""Read frozen activations, lexical control and logits from the same causal pass."""

from time import perf_counter
import numpy as np
from .receiver_session import _encode
from .mastery import _inverse


def vocabulary(e, labels, inverse):
    if (
        not isinstance(labels, (tuple, list))
        or not 2 <= len(labels) <= 32
        or any(not isinstance(s, str) or not s.strip() for s in labels)
    ):
        raise ValueError("Use 2–32 explicit answer tokens")
    ids = [e.tok.encode(t, add_special_tokens=False) for t in labels]
    if any(len(i) != 1 for i in ids) or len({i[0] for i in ids}) != len(ids):
        raise ValueError("Labels must each encode to a distinct token")
    return [i[0] for i in ids], _inverse(inverse, len(ids))


def _native(e, group, labels):
    n = len(group)
    lengths = [len(r) for r in group]
    width = max(max(lengths), 17 if e.backend == "mlx" else 1)
    if width * n > 16384 or n * e.vocab_size > 16000000:
        raise ValueError("Reduce capture batch size")
    padded = [r + [0] * (width - len(r)) for r in group]
    if e.backend == "mlx":
        import mlx.core as mx

        ids = mx.array(padded)
        size = mx.array(lengths)
        mask = (mx.arange(width)[None, :] < size[:, None])[:, :, None]

        def pool(x):
            return (x.astype(mx.float32) * mask).sum(1) / size[:, None]

        net = e.net.model
        states = net(ids)
        last = states[mx.arange(n)[:, None], (size - 1)[:, None]]
        z = e._project(last)[:, 0, :][:, mx.array(labels)]
        h = mx.stack(
            [
                last[:, 0, :].astype(mx.float32),
                pool(states),
                pool(net.embed_tokens(ids)),
            ],
            1,
        )
        mx.eval(z, h)
        return np.asarray(z), np.asarray(h)
    import torch

    with torch.inference_mode():
        ids = torch.tensor(padded, device=e.device)
        size = torch.tensor(lengths, device=e.device)
        mask = (torch.arange(width, device=e.device)[None, :] < size[:, None])[
            :, :, None
        ]

        def pool(x):
            return (x.float() * mask).sum(1) / size[:, None]

        states = e.net.model(input_ids=ids, use_cache=False).last_hidden_state
        last = states[torch.arange(n, device=e.device), size - 1]
        z = e.net.lm_head(last)[:, labels].float()
        h = torch.stack(
            [last.float(), pool(states), pool(e.net.get_input_embeddings()(ids))], 1
        )
        return z.cpu().numpy(), h.cpu().numpy()


def capture(e, rows, forms, ids, keys, seen, *, labeled=True, check=False):
    e._require("ready")
    start = perf_counter()
    flat = _encode(e, rows, keys, seen, forms, labeled=labeled, classes=len(ids))
    order = sorted(range(len(flat)), key=lambda j: len(flat[j][0]))
    batch = min(e.config.batch, 32)
    work = 0
    H = None
    err = None
    with e._original():
        for i in range(0, len(order), batch):
            index = order[i : i + batch]
            group = [list(flat[j][0]) for j in index]
            z, h = _native(e, group, ids)
            if not np.isfinite(h).all() or not np.isfinite(z).all():
                raise ArithmeticError("Nonfinite representations")
            if H is None:
                if len(order) * h.shape[-1] * 3 > 48_000_000:
                    raise ValueError("Reduce synthesis panel size")
                H = np.empty((len(flat), *h.shape[1:]), np.float32)
                Z = np.empty((len(flat), len(ids)), np.float32)
            if check and i == 0:
                from .receiver_session import _measure

                saved = e.work.copy()
                try:
                    ref = _measure(e, [flat[j] for j in index], ids)
                finally:
                    e.work.update(saved)
                err = float(np.max(np.abs(z - ref)))
                if err > 1e-4 or not np.array_equal(ref.argmax(1), z.argmax(1)):
                    raise ValueError(
                        f"Frozen selected logits disagree with the original receiver ({err})"
                    )
            H[index] = h
            Z[index] = z
            work += len(index) * max(
                max(map(len, group)), 17 if e.backend == "mlx" else 1
            )
    shape = (len(rows), len(forms), 2)
    return (
        Z.reshape(*shape, -1),
        H.reshape(*shape, 3, -1),
        dict(
            prompts=len(flat),
            tokens=sum(len(r[0]) for r in flat),
            positions=work,
            seconds=perf_counter() - start,
            check_max_error=err,
        ),
    )
