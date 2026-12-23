"""An optional per-prompt adapter switch. Operates on frozen mean input embeddings."""

from contextlib import contextmanager
import numpy as np
from .traces import unit
from .boundary import Boundary


def fit_scope(x, n, support=0.5):
    """Fit a ridge discriminator, then abstain unless separated from the train negatives."""
    h = unit(x)
    if n <= 0 or n >= len(h):
        raise ValueError("Missing scope references")
    y = np.where(np.arange(len(h)) < n, 1.0, -1.0)
    gram = h @ h.T
    w = h.T @ np.linalg.solve(gram + 0.05 * np.eye(len(h)), y)
    score = h @ w
    cutoff = max(0.0, float(score[n:].max()) + 0.05)
    # Interpolate toward the lower tail of actual positive responses. Reject
    # unsupported regions even if the ridge discriminator weakly prefers them.
    cutoff += support * max(0.0, float(np.quantile(score[:n], 0.1)) - cutoff)
    if (score[:n] > cutoff).mean() < 0.8:
        raise ValueError("Discovery and protected prompts overlap in scope")
    return np.r_[w, cutoff].astype(np.float32)


class Scope(Boundary):
    def _features(self, rows):
        import torch

        answer = []
        with torch.no_grad():
            for i in range(0, len(rows), 16):
                batch = rows[i : i + 16]
                width = max(len(x[0]) for x in batch)
                ids = torch.tensor(
                    [x[0] + [0] * (width - len(x[0])) for x in batch],
                    device=self.device,
                )
                h = self.net.get_input_embeddings()(ids).float()
                mask = (
                    torch.arange(width, device=self.device)[None, :]
                    < torch.tensor([len(x[0]) for x in batch], device=self.device)[
                        :, None
                    ]
                )
                answer.append((h * mask[:, :, None]).sum(1).cpu().numpy())
                self.work["embedding_positions"] += ids.numel()
        return unit(np.vstack(answer))

    def _switches(self, rows):
        v = self.fold.vector("scope")
        on = self._features(rows) @ v[:-1] > v[-1]
        if self.config.selective:
            on &= self._boundary_scores(rows) > 0
        return on

    def route(self, prompts):
        """Return the actual learned deployment decisions for these prompts."""
        self._require("mounted", "fitted", "audited")
        rows = self._prompts(prompts, None)
        return (
            self._switches(rows).tolist() if self.config.scoped else [True] * len(rows)
        )

    @contextmanager
    def _force_on(self):
        original = self._use_scope
        try:
            self._use_scope = False
            yield
        finally:
            self._use_scope = original

    @contextmanager
    def _route(self, rows):

        if not self._use_scope:
            yield
            return
        flags = self._switches(rows)
        if self.backend == "mlx":
            import mlx.core as mx

            gate = mx.array(flags)[:, None, None]
        else:
            import torch

            gate = torch.tensor(flags, device=self.device)[:, None, None]
        try:
            for mod in self.fold.blocks.values():
                mod.gate = gate
            yield
        finally:
            for mod in self.fold.blocks.values():
                mod.gate = None

    def _decode(self, rows, **kwargs):
        if not self._use_scope:
            return super()._decode(rows, **kwargs)
        out = []
        for i in range(0, len(rows), self.cfg.decode_batch):
            batch = rows[i : i + self.cfg.decode_batch]
            with self._route(batch):
                out.extend(super()._decode(batch, **kwargs))
        return out
