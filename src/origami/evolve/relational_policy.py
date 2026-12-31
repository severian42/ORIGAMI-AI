"""Learn how two instructions govern an existing binary representation edit."""

from dataclasses import dataclass
import numpy as np

from .relational_transform import _array, _scalar, _unit


def mapped_signals(preference, before, after):
    """Return direct and remapped evidence for two aligned fields.

    Each correspondence contains two vectors before and after a possible
    exchange. A zero difference leaves the mapped channel unavailable.
    Assumes a shared coordinate system and two possible orders.
    """
    r = _array(preference, 1)
    a, b = _array(before, 3), _array(after, 3)
    if a.shape != b.shape or a.shape[:2] != (len(r), 2):
        raise ValueError("Expected paired [rows, 2, width] field representations")
    u, v = _unit(a[:, 0] - a[:, 1]), _unit(b[:, 0] - b[:, 1])
    orientation = np.clip((u * v).sum(1), -1, 1)
    direct = np.clip(r, -1, 1)
    return np.column_stack([direct, direct * orientation])


def response_codes(signals, answers):
    """Identify signed effects from independent verified binary consequences.

    signals has shape [experiments, channels] and contains only -1 or 1.
    answers has shape [requests, experiments] with labels 0 and 1.
    Codes are signed one-based channel numbers. Zero indicates no measured
    dependence on the proposed channels over this panel.
    """
    x = _array(signals, 2)
    y = np.asarray(answers)
    if (
        not 1 <= x.shape[1] <= 16
        or len(x) > 4096
        or np.any(abs(x) != 1)
        or np.any(x.sum(0) != 0)
        or np.linalg.matrix_rank(x) != x.shape[1]
    ):
        raise ValueError(
            "Vary each independent binary channel in both directions equally"
        )
    if (
        y.ndim != 2
        or not 1 <= len(y) <= 1024
        or y.shape[1] != len(x)
        or y.dtype.kind not in "iu"
        or not np.all((y == 0) | (y == 1))
    ):
        raise ValueError(
            "Expected one verified binary answer per request and experiment"
        )
    agreement = (1.0 - 2.0 * y) @ x
    idx = np.argmax(abs(agreement), axis=1)
    best = agreement[np.arange(len(y)), idx]
    if np.any((best != 0) & (abs(best) != len(x))):
        raise ValueError("Partial agreement cannot certify a unique signed effect")
    return np.sign(best).astype(int) * (1 + idx)


def _locked(a):
    result = np.array(a, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, eq=False)
class _Axis:
    center: np.ndarray
    weights: np.ndarray
    classes: np.ndarray

    @classmethod
    def fit(cls, x, y, ridge):
        unique, idx, back = np.unique(x, axis=0, return_index=True, return_inverse=True)
        if not np.array_equal(y[idx][back.reshape(-1)], y):
            raise ValueError("Identical instructions have conflicting measured effects")
        x, y = unique, y[idx]
        labels = np.unique(y)
        if len(labels) < 2:
            raise ValueError("Need at least two distinguishable effects per axis")
        mu = x.mean(0)
        z = _unit(x - mu)
        target = (y[:, None] == labels[None, :]).astype(float)
        weights = z.T @ np.linalg.solve(z @ z.T + ridge * np.eye(len(z)), target)
        return cls(*map(_locked, (mu, weights, labels)))

    def scores(self, x):
        x = _array(x, 2)
        if x.shape[1] != len(self.center):
            raise ValueError("Representation width changed")
        return _unit(x - self.center) @ self.weights

    def infer(self, x):
        z = self.scores(x)
        scores = np.sort(z, axis=1)
        return self.classes[z.argmax(1)], scores[:, -1] - scores[:, -2]


@dataclass(frozen=True)
class PolicyDecision:
    """A signed channel and the actual direction to write. Zero means no edit."""

    effect: int
    write: int
    margin: float
    reason: str


@dataclass(frozen=True, eq=False)
class RelationalPolicy:
    """Rank-one composition of a signed intent and a context-selected channel.

    Row zero is the reference request. Teach intent changes under its context
    and context changes under its intent. Optional joint witnesses must agree
    with the resulting factorization. Keep independent testing separate.
    """

    intent: _Axis
    context: _Axis
    channels: int

    @classmethod
    def fit(
        cls, intents, contexts, signals, answers, *, intent_ridge=0.3, context_ridge=0.3
    ):
        """Fit from a crossed lesson panel. Use frozen clause representations."""
        codes = response_codes(signals, answers)
        x, z = _array(intents, 2), _array(contexts, 2)
        if len(x) != len(codes) or len(z) != len(codes) or not codes[0]:
            raise ValueError(
                "Align requests and use an active reference in the first row"
            )
        left = np.all(z == z[0], axis=1)
        right = np.all(x == x[0], axis=1)
        if np.any((codes[left] != 0) & (abs(codes[left]) != abs(codes[0]))):
            raise ValueError("Intent changed channels under the reference context")
        intent = (np.sign(codes[left]) * np.sign(codes[0])).astype(int)
        aa = _Axis.fit(x[left], intent, _scalar(intent_ridge, 1e-6, 100))
        bb = _Axis.fit(z[right], codes[right], _scalar(context_ridge, 1e-6, 100))
        # Check exact bridge evidence, independently of the fitted regressors.
        map_a = {q.tobytes(): i for q, i in zip(x[left] + 0.0, intent)}
        map_b = {q.tobytes(): i for q, i in zip(z[right] + 0.0, codes[right])}
        for a, b, c in zip(x + 0.0, z + 0.0, codes):
            i, j = map_a.get(a.tobytes()), map_b.get(b.tobytes())
            if i is None or j is None or i * j != c:
                raise ValueError(
                    "Missing bridge evidence or a counterexample to composition"
                )
        return cls(aa, bb, np.asarray(signals).shape[1])

    def decide(self, intents, contexts, signals, *, margin, minimum=0.1):
        """Predict signed effects before acting. No labels or policy IDs at use.

        signals [rows, channels] are bounded signed strengths. The thresholds
        are strict. A decoded zero or weak evidence preserves the receiver.
        """
        gap = _scalar(margin, 0, 100)
        floor = _scalar(minimum, 0, 1)
        x = _array(signals, 2)
        a, ca = self.intent.infer(intents)
        b, cb = self.context.infer(contexts)
        if x.shape != (len(a), self.channels) or len(a) != len(b) or np.max(abs(x)) > 1:
            raise ValueError("Expected aligned, bounded signals for every row")
        decisions = []
        for code, g, s in zip(a * b, np.minimum(ca, cb), x):
            effect = write = 0
            if g <= gap:
                why = "uncertain"
            elif not code:
                why = "suppress"
            elif abs(s[abs(code) - 1]) <= floor:
                why = "weak_signal"
            else:
                why = "active"
                effect = int(code)
                write = int(np.sign(code) * np.sign(s[abs(code) - 1]))
            decisions.append(PolicyDecision(effect, write, float(g), why))
        return tuple(decisions)

    @staticmethod
    def _write(shape, direction, decisions, dose):
        if len(shape) != 2 or shape[0] == 0 or shape[1] == 0:
            raise ValueError("Expected a non-empty matrix of decision states")
        d = _array(direction, 1)
        scale = _scalar(dose, 0, 0.25)
        if (
            shape[0] != len(decisions)
            or shape[1] != len(d)
            or not np.isclose(np.linalg.norm(d), 1, rtol=1e-6)
        ):
            raise ValueError("Expected a unit receiver direction and aligned decisions")
        if any(
            not isinstance(row, PolicyDecision)
            or type(row.write) is not int
            or row.write not in (-1, 0, 1)
            or type(row.effect) is not int
            or abs(row.effect) > 16
            or bool(row.effect) != bool(row.write)
            or bool(row.write) != (row.reason == "active")
            or row.reason not in ("active", "uncertain", "suppress", "weak_signal")
            for row in decisions
        ):
            raise ValueError("Invalid signed writes")
        a = np.array([row.write for row in decisions])
        return scale * a, _unit(d)

    @staticmethod
    def apply(states, direction, decisions, *, dose):
        """Bound a fixed-size edit at the decision token. Return a new array."""
        h = _array(states, 2)
        coeff, unit = RelationalPolicy._write(h.shape, direction, decisions, dose)
        return h + (coeff * np.linalg.norm(h, axis=1))[:, None] * unit

    @staticmethod
    def apply_mlx(states, direction, decisions, *, dose):
        """Accept MLX decision states and a NumPy receiver direction. Return float32."""
        import mlx.core as mx

        coeff, unit = RelationalPolicy._write(states.shape, direction, decisions, dose)
        if (
            states.dtype not in (mx.float16, mx.bfloat16, mx.float32)
            or states.size > 32_000_000
        ):
            raise ValueError("Expected bounded MLX floating states")
        h = states.astype(mx.float32)
        if not mx.all(mx.abs(h) <= 1e10).item():
            raise ValueError("Expected finite bounded decision states")
        scale = mx.array(coeff.astype(np.float32)) * mx.linalg.norm(h, axis=1)
        return h + scale[:, None] * mx.array(unit.astype(np.float32))
