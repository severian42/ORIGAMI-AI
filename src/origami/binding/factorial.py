"""Factor the effects of carrier exchange, presentation order and A/B labels."""

from .core import views
from .engine import prepare
from ..free.readout import batch
from time import perf_counter
import numpy as np


def cells(kind, q, docs, opts):
    p, a, use = views(kind, q, docs, opts, "pointer")
    if use != "pointer":
        return None
    b, _, _ = views(kind, q, docs, opts, "bridge")
    c, _, _ = views(kind, q, docs, list(opts)[::-1], "bridge")
    assert p[0] == b[0] and p[3] == b[1]
    assert p[2][0] == c[0][0] and p[1][0] == c[1][0]
    return [t for t, _ in p] + [b[2][0], c[3][0], c[2][0], b[3][0]]


def components(raw):
    z = np.asarray(raw, dtype=float)
    if z.shape != (8, 2) or not np.isfinite(z).all():
        raise ValueError("Expected eight two-choice readings")
    margins = (z[:, 0] - z[:, 1]).reshape(2, 2, 2)
    coeff = np.array([[1, 1], [1, -1]]) / 2
    # Transform axes in order exchange, label order, evidence order.
    H = np.einsum("ai,bj,ck,ijk->abc", coeff, coeff, coeff, margins)
    f = float(H[0, 1, 0] + H[1, 1, 0])
    c = float(H[0, 1, 0] - H[1, 1, 0])
    return dict(
        factual=f,
        counterfactual=c,
        differential=float(H[1, 1, 0]),
        shared=float(H[0, 1, 0]),
        coupling=float(H[1, 0, 1]),
        effect_reverses=bool(f * c < 0),
        coefficients=H.tolist(),
    )


def measure_binding(
    app, question, choices, *, at=None, history=False, token_budget=None
):
    """Full eight-view diagnostic, independent of bind(). Never commits an edit."""
    start = perf_counter()
    with app._lock:
        records = app.memory.view(at, history=history)
        docs = [r.text for r in records.values()]
        limit = app._context if token_budget is None else token_budget
        if type(limit) != int or not 1 <= limit <= app._context:
            raise ValueError("Invalid budget")
        e = app._load()
        if e.adapter is not None:
            raise ValueError("Requires a frozen reader")
        prompts = cells(e.kind, question, docs, choices)
        if prompts is None:
            return dict(status="unresolved", views=0, seconds=perf_counter() - start)
        seq = [e.encode(t) for t in prompts]
        width = max(map(len, seq))
        if width > min(limit, 4096):
            raise ValueError("Every view must fit")
        n = min(8, 4096 // width)
        raw = np.vstack(
            [batch(e, seq[i : i + n], width)[0][:, :2] for i in range(0, 8, n)]
        )
        return dict(
            status="ok",
            sources=list(records),
            views=8,
            model_batches=(8 + n - 1) // n,
            tokens=sum(map(len, seq)),
            padded=8 * width,
            seconds=perf_counter() - start,
            **components(raw)
        )
