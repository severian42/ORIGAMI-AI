"""Experimental local two-desk comparison. No inference-time access to a joint label."""

from .packs import pack
from time import perf_counter
import json
import numpy as np
from .geometry import Direction
from .receiver import Receiver
from .policy import Evidence, Observation, Response


class Intrinsic:
    """Two routes, two sites. Single user and one active MLX session per process."""

    def __init__(self, model="smol", *, _reader=None):
        r = Receiver(model) if _reader is None else _reader
        self._r = r
        profile = pack(f"{r.kind}.npz")
        with np.load(profile, allow_pickle=False) as z:
            if int(z["version"]) != 2 or str(z["fingerprint"]) != r.engine.fingerprint:
                raise ValueError("Checkpoint differs from writer calibration")
            self._writers = {"compact": z["writer"], "visible": z["context"]}
            self._direction = Direction(**json.loads(str(z["direction"])))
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
            raise RuntimeError("Intrinsic session is closed")
        return self._r

    def measure(self, *desks, direction=None):
        """Return each local comparison, not the composed answer."""
        if direction is not None and not isinstance(direction, Direction):
            raise TypeError("Expected a fitted Direction")
        a = self._reader.measure(desks)
        return dict(
            bands=self._reader.bands,
            cosines=a,
            projection=(direction or self._direction).project(a),
        )

    def compare(
        self,
        left,
        right,
        *,
        memory=None,
        mode="visible",
        task="intent",
        form=0,
        opposite=False,
        mask=(1, 1),
        direction=None,
    ):
        """Ask both polarities. A returned word always came from the unrestricted vocabulary.
        'adaptive' reads plain first, then optionally visible and compact. 'mask' is for
        causal experiments only, never derived from the answer.
        """
        if mode not in ("plain", "compact", "visible", "adaptive") or form not in (
            0,
            1,
            2,
        ):
            raise ValueError("Unknown route or wording")
        if (
            task not in ("intent", "emotion")
            or len(mask) != 2
            or not all(s in (-1, 0, 1) for s in mask)
        ):
            raise ValueError("Invalid task or edit mask")
        if type(opposite) != bool:
            raise TypeError("opposite must be Boolean")
        r = self._reader
        start = perf_counter()
        before = r.work.copy()
        store = memory if memory is not None else Evidence()
        pair = tuple(store.resolve(k) for k in (left, right))
        trace = []
        proj = ()

        def result(action, word=None):
            cost = {k: v - before[k] for k, v in r.work.items()}
            return Response(
                word,
                action,
                tuple(trace),
                proj,
                cost,
                perf_counter() - start,
                tuple(
                    k
                    for k, v in zip((left, right), pair)
                    if isinstance(k, str) and v is not None
                ),
            )

        if any(
            d is not None and not all(isinstance(s, str) for s in d.texts())
            for d in pair
        ):
            raise ValueError("Each desk must contain three strings")
        if None in pair or any(
            d.first.strip().casefold() == d.second.strip().casefold() for d in pair
        ):
            return result("need_evidence")
        if any(
            not s.strip() or "<|" in s or "|>" in s or len(s) > 1600
            for d in pair
            for s in d.texts()
        ):
            raise ValueError("Supply plain nonempty text")

        def ask(path, wording):
            frames = [
                r.frame(q, wording, None if path == "compact" else pair, task)
                for q in (0, 1)
            ]
            signals = None if path == "plain" else np.tile(np.sign(proj) * mask, (2, 1))
            z = r.emit(frames, signals, self._writers.get(path))
            words = tuple(r.engine.tok.decode([int(t)]) for t in z[:, 0])
            obs = Observation(
                path, wording, words, tuple(float(x) for x in z[:, 2] - z[:, 1])
            )
            trace.append(obs)
            return obs

        if mode in ("plain", "adaptive"):
            base = ask("plain", form)
            if mode == "plain" or base.reliable_form:
                return result("preserve", base.words[opposite].strip())
        proj = tuple(
            map(
                float,
                (
                    self.measure(*pair)
                    if direction is None
                    else self.measure(*pair, direction=direction)
                )["projection"],
            )
        )
        if not all(proj):
            return result("need_evidence")
        if mode == "adaptive" and min(map(abs, proj)) < 0.05:
            return result("need_evidence")
        answer = ask("visible" if mode == "adaptive" else mode, form)
        if mode == "adaptive" and not answer.reliable_form:
            # Remove interference from raw text on a single bounded retry. No guessed label enters it.
            answer = ask("compact", 0)
            if not answer.reliable_form:
                return result("abstain")
        return result(
            "retry" if len(trace) == 3 else "reconstruct",
            answer.words[opposite].strip(),
        )

    def interaction(self, form=0):
        """Measure when both local signals begin to interact at the final query token.
        Four controlled writes. Constant token IDs. No language case labels.
        """
        r = self._reader
        mx = r.mx
        signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype="f")
        h, s, end = r.prefix([r.frame(False, form)] * 4)
        h = r.write(h, s, mx.array(signs[:, :, None] * self._writers["compact"]))

        def mixed(z):
            return (z[0] - z[1] - z[2] + z[3]) * 0.25

        by_layer = {}
        for k in range(r.depth, r.L + 1):
            if k > r.depth:
                h = r.through(h, k - 1, k)
            v = h[:, -1].astype(mx.float32)
            num = mx.sqrt(mx.sum(mixed(v) ** 2))
            den = mx.sqrt(mx.mean(mx.sum(v * v, axis=-1)))
            by_layer[k] = float(num / den)
        z = r.embed.as_linear(r.norm(h[:, -1]))[:, mx.array(r.yesno)].astype(mx.float32)
        r.engine.sync(z)
        margins = np.asarray(z[:, 1] - z[:, 0])
        return dict(
            relative_interaction=by_layer,
            margins=margins.tolist(),
            yes_minus_no_interaction=float(mixed(margins)),
        )

    def assay(self, form=0):
        """Test all four latent pairs before trusting a compact reader wording.

        This is a finite interface check, never a score on the interpretation of text.
        The diagnostic does not choose a writer based on any user document.
        """
        if form not in (0, 1, 2):
            raise ValueError("Unknown wording")
        r = self._reader
        signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype="f")
        frames = [r.frame(i % 2, form) for i in range(8)]
        z = r.emit(frames, signs.repeat(2, axis=0), self._writers["compact"])
        goal = np.array(r.yesno)[[1, 0, 0, 1, 0, 1, 1, 0]]
        hits = z[:, 0] == goal
        return dict(
            form=form,
            supported=bool(hits.all()),
            hits=int(hits.sum()),
            reads=len(frames),
            words=[r.engine.tok.decode([int(t)]) for t in z[:, 0]],
            margins=(z[:, 2] - z[:, 1]).tolist(),
        )
