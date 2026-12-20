"""Single-checkpoint toolkit for native and continuous intrinsic inference."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .engine import Intrinsic
from .continuous import Continuous, Readout
from .control import Budget, decide
from .metric import measure_pairs, reconstruct
from .curve import synthesize
from .records import Relation
from .geometry import tune


@dataclass(frozen=True)
class Measurement:
    relation: Relation
    depths: tuple[int, ...]
    features: tuple[float, ...]
    encoder_tokens: int
    seconds: float


def fit_direction(train, labels, development, development_labels, *, method="inverse"):
    """Fit only on joint outcomes. Supply independent training and development cases."""

    def validate(inputs, targets):
        x = np.asarray(inputs, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        if (
            x.ndim != 4
            or not len(x)
            or x.shape[1:] != (2, 2, 15)
            or y.shape != (len(x),)
            or not np.isin(y, [-1, 1]).all()
            or not np.isfinite(x).all()
            or abs(x).max() > 1.00001
        ):
            raise ValueError("Expected N×2×2×15 cosines and N joint signs")
        if np.allclose(x[:, :, 0], x[:, :, 1]):
            raise ValueError("Indistinguishable candidates")
        return x, y

    x, y = validate(train, labels)
    d, yd = validate(development, development_labels)
    return tune(x, y, d, yd, method)[0]


class RelationalEngine(Continuous):
    """One model, two calibrated interfaces. Use one session at a time."""

    def __init__(self, model="smol"):
        super().__init__(model)
        self.binary = Intrinsic(_reader=self._reader)

    def close(self):
        self.binary.close()
        super().close()

    @property
    def profile(self):
        return self._id

    def measure(self, first, second):
        """Reconstruct one addressable semantic similarity from two sentences."""
        r = self._reader
        t = perf_counter()
        count = r.work["encoder"]
        x = measure_pairs(r, [(first, second)])
        _, p = reconstruct(x, self._metric)
        record = Relation(self.profile, tuple(map(float, p[0])))
        return Measurement(
            record,
            r.bands,
            tuple(map(float, x[0])),
            r.work["encoder"] - count,
            perf_counter() - t,
        )

    def vectors(self, *records, mode="mixed"):
        """Preview the exact normalized-coordinate displacements. Missing B stays untouched."""
        if not 1 <= len(records) <= 2 or any(
            not isinstance(a, Relation) or a.profile != self.profile for a in records
        ):
            raise ValueError("Use one or two records from this profile")
        return self._vectors(tuple(a.score for a in records), mode)

    def _vectors(self, values, mode):
        if mode not in self._curves:
            raise ValueError("Choose local or mixed")
        pair = values if len(values) == 2 else (values[0], 0.0)
        d = synthesize(np.array([pair]) / 9, self._curves[mode])[0]
        if len(values) == 1:
            d[1] = 0.0
        return d

    def _read(self, values, prompts, mode):
        start = perf_counter()
        r = self._reader
        before = r.work.copy()
        if mode == "text":
            # A constant 0 fills the unused digit. No unaddressed value is read.
            pair = values if len(values) == 2 else (values[0], 0.0)
            z = r.ask_many(np.array([pair]) / 9, prompts, text=True)[0]
        else:
            frames = [r.query(p) for p in prompts]
            z = r.run(
                frames,
                np.repeat(self._vectors(values, mode)[None], len(prompts), axis=0),
            )
        words = tuple(r.engine.tok.decode([int(i)]) for i in z[:, 0])
        return Readout(
            words,
            tuple(map(float, z[:, 2] - z[:, 1])),
            {k: v - before[k] for k, v in r.work.items()},
            perf_counter() - start,
            mode,
        )

    def decide(self, memory, question, *, budget=Budget()):
        """A missing or ambiguous record costs no reader calls."""
        self._reader
        return decide(memory, question, self.profile, budget, self._read)

    def inspect(self, *, form=0):
        """A finite interface assay and layer-wise interaction trace, not an accuracy estimate."""
        r = self._reader
        before = r.work.copy()
        start = perf_counter()
        check = self.binary.assay(form)
        trace = self.binary.interaction(form)
        cost = {k: v - before[k] for k, v in r.work.items()}
        # The four factorial probes call layers directly without emit().
        cost["suffix"] += 4 * len(r.frame(False, form).tokens)
        return dict(
            model=self.kind,
            profile=self.profile,
            depth=self.layer,
            bands=r.bands,
            binary_interface=check,
            interaction=trace,
            work=cost,
            factorial_probes=4,
            seconds=perf_counter() - start,
        )

    def verify(self, a, b, *, mode="mixed"):
        """Run live interventions on fixed tokens. Return both successes and collateral changes."""
        r = self._reader
        t = perf_counter()
        before = r.work.copy()
        prompts = (
            "Is A greater than B?",
            "Is A less than B?",
            "Is A above 3?",
            "Is B below 6?",
        )
        frames = [r.query(q) for q in prompts]
        d = self.vectors(a, b, mode=mode)
        swapped = self.vectors(b, a, mode=mode)
        z = {}
        for name, w in [
            ("off", None),
            ("both", d),
            ("only_a", d * [[1.0], [0.0]]),
            ("only_b", d * [[0.0], [1.0]]),
            ("swap", swapped),
            ("repeat", d),
            ("restore", None),
        ]:
            z[name] = r.run(
                frames,
                (
                    None
                    if w is None
                    else np.repeat(w[None].astype("f"), len(frames), axis=0)
                ),
            )
        words = {
            k: tuple(r.engine.tok.decode([int(i)]).strip() for i in a[:, 0])
            for k, a in z.items()
        }
        return dict(
            questions=prompts,
            words=words,
            restored=bool(np.array_equal(z["off"], z["restore"])),
            repeatable=bool(np.array_equal(z["both"], z["repeat"])),
            margins={k: (a[:, 2] - a[:, 1]).tolist() for k, a in z.items()},
            norm=np.linalg.norm(d, axis=-1).tolist(),
            collateral_changes=dict(
                a_question=words["both"][2] != words["only_a"][2],
                b_question=words["both"][3] != words["only_b"][3],
            ),
            work={k: v - before[k] for k, v in r.work.items()},
            seconds=perf_counter() - t,
        )
