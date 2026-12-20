"""Experimental MLX adapter for explicit two-source memory. No training at use time."""

from pathlib import Path
from .protected_mlx import ProtectedReceiver, mx, np
from .protected import Page
from .compositional import COLORS


class ProtectedReader:
    def __init__(self, model, tokenizer, kind, store):
        self.engine = ProtectedReceiver(model, tokenizer, kind)
        with np.load(Path(store) / (kind + "_release.npz"), allow_pickle=False) as data:
            self.weights = {k: mx.array(data[k]) for k in ("ce", "orig")}
        if any(w.shape != (4, 4, 2048) for w in self.weights.values()):
            raise ValueError("Incorrect receiver dimensions")

    def follow(self, pages, start, method="ce"):
        """Unrestricted greedy, one fresh forward per hop. Stop on non-color output."""
        if method not in self.weights:
            raise ValueError("Choose ce or orig")
        e = self.engine
        codes = np.asarray(e.codes).tolist()
        q = start
        trace = []
        for page in pages:
            if not isinstance(page, Page):
                raise TypeError("Expected Page")
            operands = page.operands(q)
            values = mx.array([(*operands, 0, 0)])
            z = e.primitive(self.weights[method], values, cache=False)
            raw = int(mx.argmax(z, 1).item())
            result = codes.index(raw) if raw in codes else None
            trace.append(
                dict(
                    query=q,
                    addresses=page.routes[q],
                    token=raw,
                    value=result,
                    color=None if result is None else COLORS[result],
                )
            )
            if result is None:
                break
            q = result
        return trace
