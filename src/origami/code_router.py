"""Experimental three-way routing on frozen representations."""

import numpy as np

if __package__:
    from .local_codes import CodeMemory
    from .align_codes import translate
    from .inverse_codes import stable_targets, gram, softmax
else:
    from local_codes import CodeMemory
    from align_codes import translate
    from inverse_codes import stable_targets, gram, softmax


class LocalCodeRouter:
    """Fit source conventions using trusted examples and reuse a readout.

    Source and trusted tensors are [examples, formats, views, width].
    Queries and repeated anchor tensors are [examples, views, width].
    Defaults were fitted for the G24 three-token task, not open generation.
    """

    def __init__(
        self,
        source,
        observed,
        trusted,
        labels,
        *,
        format_index=-1,
        scale=16.0,
        noise=0.2,
        temperature=3.0,
        collision_prior=0.5,
        penalty=0.3,
        readout_scale=8.0
    ):
        x, a = np.asarray(source), np.asarray(trusted)
        y, z = np.asarray(observed), np.asarray(labels)
        if (
            x.ndim != 4
            or a.shape[1:] != x.shape[1:]
            or len(x) < 1
            or not -x.shape[1] <= format_index < x.shape[1]
        ):
            raise ValueError("expected matching [examples, formats, views, width]")
        if (
            any(
                v.dtype.kind not in "iu"
                or v.shape != (len(w),)
                or not np.isin(v, [0, 1, 2]).all()
                for v, w in [(y, x), (z, a)]
            )
            or len(np.unique(z)) != 3
        ):
            raise ValueError("need integer codes and trusted coverage of all three")
        bank = np.concatenate([x, a])
        features = bank.transpose(0, 2, 1, 3).reshape(len(bank), -1, bank.shape[-1])
        target, diag = stable_targets(
            gram(features),
            z,
            y,
            scale=scale,
            noise=noise,
            temperature=temperature,
            collision_prior=collision_prior,
        )
        self.source_targets = target
        self.diagnostics = dict(
            zip(
                (
                    "map_entropy",
                    "collision_mass",
                    "deletion_agreement",
                    "average_confidence",
                    "semantic_agreement",
                    "mean_adjustment",
                ),
                map(float, diag),
            )
        )
        self.anchors = a[:, format_index].copy()
        self.readout = CodeMemory(
            bank[:, format_index],
            np.vstack([target, np.eye(3)[z]]),
            penalty,
            readout_scale,
        )
        self.offset = np.zeros_like(self.readout.center)

    def align(self, repeated):
        """Replace the offset using the same trusted examples in the new format."""
        self.offset = -translate(
            self.anchors, repeated, np.zeros_like(self.readout.center)
        )
        return self

    def scores(self, query):
        return self.readout.scores(np.asarray(query) - self.offset)

    def predict(self, query):
        return self.scores(query).argmax(-1)
