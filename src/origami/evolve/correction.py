"""Single-prompt intervention on two labeled, self-contained lines."""

from __future__ import annotations
from pathlib import Path
import re
import numpy as np
from .nexus import _read, _atomic, digest
from .binding import BindingConfig, BindingLearner, verify_binding

_TAG = re.compile(r"(?<![A-Za-z0-9])([A-Z])(?![A-Za-z0-9])")
_WORD = re.compile(r"[A-Za-z]+")
_IGNORE = frozenset(
    "the a to is reply with just letter name which who what was that it this and of at in from for by as has have on an are did identify select answer give return me please code".split()
)
_SUFFIX = " Reply with just the letter."


def parse_record(prompt):
    """Validate a narrow prompt format. Return field spans and labels in display order."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected nonempty text")
    lines = prompt.split("\n")
    if len(lines) != 4 or lines[-1] != "Answer:" or not lines[2].endswith(_SUFFIX):
        return None
    names = [_TAG.findall(s) for s in lines[:2]]
    if any(len(x) != 1 for x in names) or names[0] == names[1]:
        return None
    fields = []
    cursor = 0
    for i, s in enumerate(lines[:3]):
        content = s if i < 2 else s[: -len(_SUFFIX)]
        field = [
            (w.group().lower(), cursor + w.start(), cursor + w.end())
            for w in _WORD.finditer(content)
            if len(w.group()) > 1 and w.group().lower() not in _IGNORE
        ]
        if not field:
            return None
        fields.append(field)
        cursor += len(s) + 1
    return (names[0][0], names[1][0]), fields


def tangent_step(h, axis, dose, *, limit=0.12):
    """Bounded first-order gap edit. Each row has an independent radius."""
    h, axis, dose = [np.asarray(x, np.float32) for x in (h, axis, dose)]
    if (
        h.ndim != 2
        or h.shape != axis.shape
        or not h.size
        or dose.shape != (len(h),)
        or not 0 < limit <= 0.25
        or any(not np.isfinite(x).all() for x in (h, axis, dose))
        or (np.abs(dose) > 32).any()
    ):
        raise ValueError("Expected finite row vectors, valid limit and bounded dose")

    def dot(a, b):
        return np.sum(a * b, axis=1, keepdims=True)

    size = dot(h, h)
    w = axis - h * dot(h, axis) / np.maximum(size, 1e-20)
    r = np.sqrt(size / h.shape[1])
    delta = w * (dose[:, None] * r / np.maximum(dot(w, w), 1e-12))
    delta *= np.minimum(
        1.0, limit * np.sqrt(size) / np.maximum(np.sqrt(dot(delta, delta)), 1e-20)
    )
    if not np.isfinite(delta).all():
        raise FloatingPointError("Invalid residual displacement")
    return delta


def _similarity(views, slots):
    # Every input is a slice of the same prompt. No across-row normalization.
    result = []
    a, b, q = slots
    for h in views:
        h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-9)
        x, y, z = h[a], h[b], h[q]

        def features(x):
            s = x @ z.T
            return np.array(
                [s.max(), s.mean(), s.max(0).mean(), s[:, -1].max(), s.max(1).mean()]
            )

        one, two = features(x), features(y)
        result.extend(one - two)
        result.extend((one + two) / 2)
    return result


def _indices(fields, offsets):
    result = []
    for field in fields:
        matches = [
            i
            for i, (a, b) in enumerate(offsets)
            if any(a < end and b > start for _, start, end in field)
        ]
        if not matches:
            raise ValueError("Tokenizer offsets do not cover the record")
        result.append(matches)
    return result


def _lex(fields):
    a, b, q = (set(x[0] for x in f) for f in fields)

    def match(x):
        return len(x & q) / len(q)

    def gram(x):
        return max(
            [0.0]
            + [
                len(
                    {w[i : i + 3] for i in range(len(w) - 2)}
                    & {v[i : i + 3] for i in range(len(v) - 2)}
                )
                / max(1, len(w) - 2, len(v) - 2)
                for w in q
                for v in x
            ]
        )

    return [match(a) - match(b), gram(a) - gram(b), len(a) - len(b), len(q)]


def _transform(u, mean, scale):
    return np.clip((u - mean) / scale, -5.0, 5.0)


def _kernel(x, y):
    product = x @ y.T / x.shape[1]
    d = np.mean(x * x, axis=1)[:, None] + np.mean(y * y, axis=1) - 2 * product
    return 0.5 * (1 + product) + np.exp(-np.maximum(d, 0) * 0.5)


def _validate_events(events):
    from .disentangle import _pack

    _pack(events)
    prompts = []
    y = []
    for ev in events:
        for task in ("role", "order"):
            groups = []
            for r in ev[task]:
                parsed = parse_record(r["prompt"])
                if parsed is None or r["answer"] not in parsed[0]:
                    raise ValueError("Calibration needs the two-label format")
                groups.append(parsed[0])
                prompts.append(r["prompt"])
                y.append(1 if parsed[0][0] == r["answer"] else -1)
            a, b = groups[0]
            if groups != [
                (a, b),
                (a, b),
                (b, a),
                (b, a),
                (b, a),
                (b, a),
                (a, b),
                (a, b),
            ]:
                raise ValueError("Calibration rows are misaligned")
    if len(set(prompts)) != len(prompts) or len(events) < 2:
        raise ValueError("Use at least two distinct calibration events")
    return prompts, np.array(y, float)


_METHODS = (
    "paired",
    "ridge",
    "cost",
    "group",
    "shuffle",
    "lens",
    "semantic",
    "lexical",
    "cancel",
    "unconditional",
    "consensus",
    "checked",
    "ridge_checked",
    "validity",
)
_DOSES = (9, 18)
_THRESH = (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.05, 1.2, 1.5, 1.0e6)


def _solve(K, y, weight, grouping):
    # Penalize components orthogonal to the desired *response*, over either
    # eight-view calibration table. We never form a table when serving.
    n = len(y)
    permutation = np.arange(n)
    if grouping == "shuffle":
        permutation = np.random.default_rng(157).permutation(n)
    inv = np.zeros_like(K)
    for idx in permutation.reshape(-1, 8):
        G = np.diag(weight[idx])
        if grouping:
            G += 3.0 * (np.eye(8) - np.outer(y[idx], y[idx]) / 8.0)
        inv[np.ix_(idx, idx)] = np.linalg.inv(G)
    return np.linalg.solve(K + 0.35 * inv, y)


def _evaluate(rows, arms):
    hits = {}
    for key in ("0", "9", "-9", "18", "-18"):
        hits[key] = np.array(
            [r["answer"] == a["text"] for r, a in zip(rows, arms[key], strict=True)]
        )
    return hits


def _unpack(v):
    rows = v["rows"]
    meta = [parse_record(r["prompt"]) for r in rows]
    y = np.array(
        [1 if r["answer"] == m[0][0] else -1 for r, m in zip(rows, meta, strict=True)]
    )
    if any(r["answer"] not in m[0] for r, m in zip(rows, meta)) or y.tolist() != v["y"]:
        raise ValueError("Inconsistent training labels")
    return (
        np.asarray(v["x"], float),
        y,
        [digest(r["prompt"]) for r in rows],
        _evaluate(rows, v["arms"]),
    )


class CorrectionPolicy:
    """Learn one action per individual prompt using separate calibration tables."""

    def __init__(self, state, x, y, prompts, impact=None, excluded=(), settings=None):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if (
            not isinstance(state, str)
            or x.ndim != 2
            or x.shape[1] != 40
            or not 32 <= len(x) <= 1024
            or len(x) % 16
            or len(prompts) != len(x)
            or len(set(prompts)) != len(x)
            or not all(
                isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in prompts
            )
            or y.shape != (len(x),)
            or not np.isin(y, [-1, 1]).all()
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid correction data")
        if not all(
            np.array_equal(a, [1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, 1, -1])
            for a in y.reshape(-1, 16)
        ):
            raise ValueError("Missing factorial cells")
        self.state = state
        impact = np.ones_like(y) if impact is None else np.asarray(impact, float)
        if (
            impact.shape != y.shape
            or not np.isfinite(impact).all()
            or not np.all((impact >= 0.25) & (impact <= 6))
        ):
            raise ValueError("Invalid response weights")
        self.seen = frozenset(prompts) | frozenset(excluded)
        if len(self.seen) != len(prompts) + len(excluded):
            raise ValueError("Overlapping calibration rows")
        self.settings = {} if settings is None else dict(settings)
        for method, pair in self.settings.items():
            if (
                method not in _METHODS
                or len(pair) != 2
                or pair[0] not in _DOSES
                or pair[1] not in _THRESH
            ):
                raise ValueError("Invalid rule")
        self._record = dict(
            schema="origami.correction.2",
            state=state,
            x=x.tolist(),
            y=y.tolist(),
            prompts=list(prompts),
            impact=impact.tolist(),
            excluded=list(excluded),
            settings=self.settings,
        )
        self.mean = x.mean(0)
        self.scale = np.maximum(x.std(0), 0.03)
        self.x = _transform(x, self.mean, self.scale)
        self.heads = {}
        K = _kernel(self.x, self.x)
        # First-slot bias in the measured receiver. The target labels balance
        # perfectly in each eight-cell table. The serving query has no siblings.
        p = np.repeat(x[:, -1].reshape(-1, 8).mean(1), 8)
        self.bias = np.linalg.solve(K + 0.35 * np.eye(len(y)), p)
        for key, cost, groups in (
            ("paired", True, True),
            ("cost", True, False),
            ("ridge", False, False),
            ("shuffle", True, "shuffle"),
            ("group", False, True),
        ):
            self.heads[key] = _solve(K, y, impact if cost else np.ones_like(y), groups)
        for key, sl in (("lens", slice(34, None)), ("semantic", slice(None, 34))):
            z = self.x[:, sl]
            self.heads[key] = _solve(_kernel(z, z), y, np.ones_like(y), False)

    @classmethod
    def calibrate(cls, fit, dev):
        if fit["state"] != dev["state"]:
            raise ValueError("Mixed receivers")
        x, y, text, h = _unpack(fit)
        vx, vy, other, vh = _unpack(dev)
        w = np.full(len(x), 0.5)
        for dose in _DOSES:
            good = np.where(y > 0, h[str(dose)], h[str(-dose)])
            wrong = np.where(y > 0, h[str(-dose)], h[str(dose)])
            w += 0.75 * (good & ~h["0"]) + 1.5 * (~wrong & h["0"])
        pol = cls(fit["state"], x, y, text, w, other)
        scores = pol.signals(vx)
        trials = {}
        for mode, value in scores.items():
            configs = []
            names = [parse_record(row["prompt"])[0] for row in dev["rows"]]
            preferred = np.array([pair[int(v < 0)] for pair, v in zip(names, value)])
            original = np.array([row["text"] or "" for row in dev["arms"]["0"]])
            for dose in _DOSES:
                chosen = np.where(value > 0, vh[str(dose)], vh[str(-dose)])
                for threshold in _THRESH:
                    change = np.abs(value) > threshold
                    if mode in ("checked", "ridge_checked", "validity"):
                        proposal = np.where(
                            value > 0,
                            [a["text"] or "" for a in dev["arms"][str(dose)]],
                            [a["text"] or "" for a in dev["arms"][str(-dose)]],
                        )
                        change &= (proposal == preferred) & (original != preferred)
                        if mode == "validity":
                            change &= np.array(
                                [old not in pair for old, pair in zip(original, names)]
                            )
                    plus = int((change & chosen & ~vh["0"]).sum())
                    minus = int((change & ~chosen & vh["0"]).sum())
                    configs.append([dose, threshold, plus, minus, int(change.sum())])
            # Nontrivial success on dev is mandatory. Preserve wins zero-gain ties.
            best = max(
                (z for z in configs if z[3] == 0),
                key=lambda z: (z[2], -z[4], -z[0], z[1]),
            )
            pol.settings[mode] = best[:2]
            trials[mode] = dict(trials=configs, pick=best)
        # Higher-coverage comparator shares the paired direction but never abstains.
        pol.settings["unconditional"] = [pol.settings["paired"][0], 0.0]
        trials["unconditional"] = {"shared_dose": "paired", "threshold": 0.0}
        return pol, trials

    def signals(self, x):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != 40 or not np.isfinite(x).all():
            raise ValueError("Malformed observations")
        z = _transform(x, self.mean, self.scale)
        K = _kernel(z, self.x)
        res = {
            name: K @ a
            for name, a in self.heads.items()
            if name not in ("semantic", "lens")
        }
        for key, sl in (("lens", slice(34, None)), ("semantic", slice(None, 34))):
            res[key] = _kernel(z[:, sl], self.x[:, sl]) @ self.heads[key]
        res["lexical"] = x[:, 0]
        res["cancel"] = -(K @ self.bias) / 9.0
        res["unconditional"] = res["paired"]
        # Two independent *paths* through the same prompt, not independent data.
        # Require the text-only evidence and the receiver-conditioned sign to agree.
        v = res["paired"]
        w = res["semantic"]
        res["consensus"] = np.where(
            v * w > 0, np.sign(v) * np.minimum(np.abs(v), np.abs(w)), 0.0
        )
        res["checked"] = res["consensus"]
        res["ridge_checked"] = res["ridge"]
        res["validity"] = res["paired"]
        return res

    def prescribe(self, x, method="paired"):
        dose, threshold = self.settings[method]
        v = self.signals(x)[method]

        return np.where(np.abs(v) > threshold, np.sign(v) * dose, 0.0), v

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        _atomic(path, self._record)

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.stat().st_size > 4_000_000:
            raise ValueError("Oversized policy")
        r = _read(path)
        if r.pop("schema") != "origami.correction.2":
            raise ValueError("Policy version")
        return cls(**r)


_CHECKED = ("checked", "ridge_checked", "validity", "guarded", "ridge_guarded")
_ACTIONS = _METHODS + ("guarded", "ridge_guarded", "native", "rotate", "score")


def _request(method, pair, values, policy, original=None):
    if method == "native":
        return 0, 0.0, None
    key = {"score": "paired", "rotate": "paired"}.get(method, method)
    if method in _CHECKED:
        if original is None:
            raise ValueError("Need native answer for checked mode")
        invalid = original["text"] not in pair
        if method == "validity" and not invalid:
            return 0, 0.0, None
        if method in ("guarded", "ridge_guarded"):
            if invalid:
                key = "validity"
            else:
                key = "checked" if method == "guarded" else "ridge_checked"
    value = float(
        values["ridge" if method == "ridge_guarded" and key == "validity" else key]
    )
    dose, threshold = policy.settings[key]
    preferred = pair[int(value < 0)]
    if abs(value) <= threshold or (
        method in _CHECKED and original["text"] == preferred
    ):
        return 0, value, preferred
    return (dose if value > 0 else -dose), value, preferred


def _choose(method, request, original, alternative):
    dose, signal, target = request
    if not dose:
        return original, "preserve"
    if method in _CHECKED and alternative["text"] != target:
        return original, "reject"
    return alternative, "intervene"


def _repair_invalid(pair, original):
    """Conventional fallback. Only constrain a completion outside the two visible codes."""
    if original["text"] in pair:
        return original["text"], "preserve"
    first, second = original["scores"]
    if not (np.isfinite(first) and np.isfinite(second)):
        raise ValueError("Invalid native code scores")
    return pair[int(first < second)], "restrict"


class ReceiverCorrector:
    """Experimental MLX correction of two-record, single-letter decisions.

    No paired views are supplied to answer(). Modes 'paired' and 'consensus'
    decide before finishing the model. 'validity' and 'guarded' can run a
    second tail and continuation over the same prompt. 'invalid_forced'
    preserves valid codes and needs no fitted policy.
    """

    def __init__(self, model, *, checkpoint=None, policy=None):
        cfg = (
            BindingConfig()
            if checkpoint is None
            else BindingConfig(**verify_binding(checkpoint)["config"])
        )
        self._runner = BindingLearner(model, config=cfg)
        try:
            if checkpoint is not None:
                self._runner.load_candidate(checkpoint)
            self._stamp = self._runner.n.fold.identifier()
            self._policy = None
            if policy is not None:
                self._policy = CorrectionPolicy.load(policy)
                self._check()
        except Exception:
            self.close()
            raise

    def __enter__(self):
        self._runner._check()
        return self

    def __exit__(self, *args):
        self.close()

    def _check(self):
        self._runner._check()
        if self._policy is None or set(self._policy.settings) != set(_METHODS):
            raise ValueError("Calibrate or load a complete correction policy")
        if self._policy.state != self._stamp:
            raise ValueError("Policy does not match receiver")

    def close(self):
        self._policy = None
        self._runner.close()

    def calibrate(self, teach, development, *, save_to=None, seconds=900):
        """Use separate, complete order_event tables. Fit only a lightweight policy."""
        from .correction_mlx import observe
        from time import monotonic

        self._runner._check()
        if type(seconds) not in (float, int) or not 0 < seconds <= 3600:
            raise ValueError("Use a bounded calibration time")
        a, _ = _validate_events(teach)
        b, _ = _validate_events(development)
        if set(a) & set(b):
            raise ValueError("Overlapping events")
        if save_to is not None and Path(save_to).exists():
            raise FileExistsError(save_to)
        from .disentangle import _pack

        for ev in (teach, development):
            self._runner._audit_rows(_pack(ev))
        deadline = monotonic() + seconds
        records = [
            observe(self._runner.n, ev, self._stamp, deadline)
            for ev in (teach, development)
        ]
        policy, trials = CorrectionPolicy.calibrate(*records)
        if self._runner.n.fold.identifier() != self._stamp:
            raise ArithmeticError("Weight change during measurement")
        if save_to is not None:
            policy.save(save_to)
        self._policy = policy
        return dict(
            receiver=self._stamp,
            selection=trials,
            rows=[len(a), len(b)],
            research_only=True,
        )

    def answer(self, prompt, *, method="validity"):
        """Answer one new prompt. Out-of-format text always follows native decoding."""
        from .correction_mlx import respond

        if method not in (*_ACTIONS, "invalid_forced"):
            raise ValueError("Unknown correction method")
        if self._policy is None and method in ("invalid_forced", "native"):
            self._runner._check()
        else:
            self._check()
        if parse_record(prompt) is None:
            return dict(
                answer=self._runner.generate([prompt], tokens=6)[0],
                action="outside",
                method=method,
                continuations=1,
            )
        if self._policy is not None and digest(prompt) in self._policy.seen:
            raise ValueError("Prompt already used for calibration")
        return respond(self._runner.n, self._policy, prompt, method)
