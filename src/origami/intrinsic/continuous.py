"""2.1 experimental public API. Data are measured before any question is supplied."""

from dataclasses import dataclass
from .packs import pack
import json
from time import perf_counter
import numpy as np
from .curve import CurveReader, basis, synthesize
from .metric import measure_pairs, reconstruct


@dataclass(frozen=True)
class RelationPage:
    """Two scalar similarities and response curves. No source text is retained."""

    profile: str
    values: tuple[float, float]
    curves: tuple[tuple[float, ...], tuple[float, ...]]
    encoder_tokens: int
    seconds: float

    def __post_init__(self):
        if (
            type(self.values) != tuple
            or len(self.values) != 2
            or type(self.curves) != tuple
            or any(type(c) != tuple for c in self.curves)
        ):
            raise ValueError("Use immutable score pairs and profiles")
        basis([self.values])
        a = np.asarray(self.curves, dtype=float)
        if (
            a.shape != (2, 16)
            or not np.isfinite(a).all()
            or np.min(a) < 0
            or np.max(a) > 1
            or np.any(np.diff(a) > 1e-8)
            or not np.allclose(a.mean(1), self.values)
        ):
            raise ValueError("Invalid response profile")


@dataclass(frozen=True)
class Readout:
    words: tuple[str, ...]
    margins: tuple[float, ...]
    work: dict
    seconds: float
    mode: str


class Continuous:
    """Measure once. Ask short Yes/No questions about the A and B scores on a 0–9 scale."""

    def __init__(self, model="smol"):
        self._r = r = CurveReader(model)
        path = pack(f"{r.kind}_continuous.npz")
        from ..integrated.runtime import digest

        with np.load(path, allow_pickle=False) as z:
            if int(z["version"]) != 21 or str(z["fingerprint"]) != r.engine.fingerprint:
                raise ValueError("Checkpoint and writer differ")
            self._metric = json.loads(str(z["model"]))
            self._curves = {k: z[k] for k in ("local", "mixed")}
            for c in self._curves.values():
                synthesize([[0.0, 1.0]], c)
        self._id = digest(path)
        self.kind = r.kind
        self.layer = r.depth

    def close(self):
        self._r = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def _reader(self):
        if self._r is None:
            raise RuntimeError("Session is closed")
        return self._r

    def capture(self, a, b):
        r = self._reader
        t = perf_counter()
        count = r.work["encoder"]
        x = measure_pairs(r, [a, b])
        v, p = reconstruct(x, self._metric)
        return RelationPage(
            self._id,
            tuple(map(float, v)),
            tuple(tuple(map(float, row)) for row in p),
            r.work["encoder"] - count,
            perf_counter() - t,
        )

    def ask(self, page, *questions, mode="local"):
        if not isinstance(page, RelationPage) or page.profile != self._id:
            raise ValueError("Use a page measured with this profile")
        if mode not in ("local", "mixed", "text", "off"):
            raise ValueError("Expected local, mixed, text or off")
        if not 1 <= len(questions) <= 64:
            raise ValueError("Ask between 1 and 64 questions")
        r = self._reader
        t = perf_counter()
        before = r.work.copy()
        z = r.ask_many(
            [page.values], questions, self._curves.get(mode), text=mode == "text"
        )[0]
        words = tuple(r.engine.tok.decode([int(i)]) for i in z[:, 0])
        return Readout(
            words,
            tuple(map(float, z[:, 2] - z[:, 1])),
            {k: v - before[k] for k, v in r.work.items()},
            perf_counter() - t,
            mode,
        )
