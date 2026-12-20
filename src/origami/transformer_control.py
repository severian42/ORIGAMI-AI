"""Small categorical transformer controller. Experimental, CPU only."""

import math
from .hidden import from_logits, from_rows, power_features
from .grok_control import predict


class HiddenGrokController:
    """G09. Operands are anonymous token IDs i*n+j. The model maps IDs to n logits.

    Calibration is specific to the benchmark schedule and architecture.
    Even with no calibration, complete() can infer labels for an unlabeled pool.
    This method assumes repeated changes across rows. It cannot certify the prior.
    """

    def __init__(self, n, calibration=None):
        if type(n) is not int or not 3 <= n <= 32:
            raise ValueError(
                "Use 3 to 32 symbols per operand. Dense similarity needs n^4 storage."
            )
        self.n = n
        self.calibration = calibration
        self._previous = None

    def _validate(self, *parts):
        import torch

        if any(
            x.device.type != "cpu"
            or x.ndim != 1
            or x.dtype != torch.long
            or not x.numel()
            for x in parts
        ):
            raise ValueError("Expected nonempty CPU int64 ID vectors")
        ids = torch.cat(parts)
        if ids.min() < 0 or ids.max() >= self.n**2 or len(ids) != ids.unique().numel():
            raise ValueError("Use disjoint, unique, in-range pairs")

    def complete(self, model, seen, pool):
        """Infer new labels from model predictions alone. Return labels and raw vote scores."""
        import torch

        self._validate(seen, pool)
        with torch.no_grad():
            visible = torch.cat([seen, pool]).sort().values
            z = model(visible)
            if z.shape != (len(visible), self.n) or not torch.isfinite(z).all():
                raise ValueError("Expected one finite logit vector per pair")
            grid = torch.zeros(self.n**2, self.n)
            grid[visible] = z.float()
            s, _ = from_logits(grid, 0.75)
            scores = s.flatten(0, 1)[pool]
            return scores.argmax(1), scores

    def observe(self, step, model, train, labels, monitor, targets, pool):
        """Call on the same splits at steps 50 and 100. Forecast from 100 onward."""
        import torch
        from torch.nn.functional import cross_entropy

        if self.calibration is None:
            raise ValueError("Forecasts require the G09 calibration")
        self._validate(train, monitor, pool)
        key = tuple(tuple(v.tolist()) for v in (train, labels, monitor, targets, pool))
        if step != 50 and (
            step != 100 or self._previous is None or self._previous[0] != key
        ):
            raise ValueError("Observe step 50 before step 100 with unchanged splits")
        with torch.no_grad():

            def accuracy(z, y):
                return (z.argmax(1) == y).float().mean().item()

            a, b, p = model(train), model(monitor), model(pool)
            basic = [
                len(train) / self.n**2,
                accuracy(a, labels),
                cross_entropy(a, labels).item(),
                cross_entropy(b, targets).item(),
                accuracy(b, targets),
                float(a.std()),
                float(b.std()),
                float(p.softmax(1).amax(1).mean()),
                float(model.embedding.norm() / len(model.embedding) ** 0.5),
            ]
            s, _ = from_rows(self.n, train, labels)
            g = s.flatten(0, 1)[pool].argmax(1)
            extra = power_features(self.n, train, labels) + [
                accuracy(p, g),
                float(cross_entropy(p, g)),
            ]
        if step == 50:
            self._previous = key, basic[3], extra[-1]
            return None
        basic.append(basic[3] - self._previous[1])
        full = basic + extra + [extra[-1] - self._previous[2]]
        self._previous = None
        return {
            arm: dict(
                basic=predict(m["basic"], basic),
                augmented=predict(m["augmented"], full),
            )
            for arm, m in self.calibration.items()
        }

    @staticmethod
    def before_step(optimizer, offset):
        """Cosine arm. Offset zero is the first update after step 100."""
        if type(offset) is not int or offset < 0:
            raise ValueError("Invalid offset")
        for group in optimizer.param_groups:
            group.update(
                lr=0.005
                * (
                    0.15 + 0.425 * (1 + math.cos(math.pi * min(1, (offset + 1) / 1600)))
                ),
                weight_decay=2.0,
            )
