"""Bounded classification with a verified Evolve branch and frozen receiver states."""

from contextlib import ExitStack
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from hashlib import sha256
from unicodedata import normalize

import numpy as np


@dataclass(frozen=True)
class EvidenceDecision:
    """One auditable action. A review always carries answer=None."""

    answer: str | None
    action: str
    reason: str
    evolve: str | None
    frozen: str | None
    policy: str
    margin: float
    scores: dict
    routed: bool
    warning: str | None = None
    layer: int | None = None

    def restrict(self, *, evolve, frozen):
        """Only permit answers independently cleared by at least one upstream policy.

        Pass None for a refusal. This can remove an answer but never create one.
        Use blocked instead for a mandatory veto regardless of the other path.
        """
        allowed = _labels([evolve, frozen], 2)
        if self.answer is None or self.answer in allowed:
            return self
        return replace(
            self,
            answer=None,
            action="review",
            reason=(
                "both deferred" if allowed == [None, None] else "no approved proposal"
            ),
        )

    def to_dict(self):
        """Return a JSON-safe record without a prompt or hidden state."""
        return asdict(self)


def _text_keys(texts):
    return {
        sha256(" ".join(normalize("NFKC", t).casefold().split()).encode()).digest()
        for t in texts
    }


def _matrix(states, limit):
    a = np.asarray(states)
    if (
        a.ndim != 2
        or a.dtype.kind not in "fiu"
        or not 1 <= len(a) <= limit
        or not 1 <= a.shape[1] <= 32768
        or not np.isfinite(a).all()
        or np.abs(a.astype(float)).max() > 1e15
    ):
        raise ValueError(f"Use 1–{limit} finite real state vectors")
    return a.astype(float)


def _labels(values, n):
    if (
        not isinstance(values, (list, tuple))
        or len(values) != n
        or any(
            x is not None and (not isinstance(x, str) or not x.strip() or len(x) > 512)
            for x in values
        )
    ):
        raise ValueError("Supply one short nonempty label or None per row")
    return list(values)


def _flags(flags, n, default):
    if flags is None:
        return np.full(n, default, dtype=bool)
    a = np.asarray(flags)
    if a.shape != (n,) or a.dtype.kind != "b":
        raise ValueError("Expected one Boolean decision per row")
    return a


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _blocks(train, query, votes, new):
    mean = train.mean(axis=0)
    a, b = _unit(train - mean), _unit(query - mean)
    return (a @ a.T, votes @ votes.T), (b @ a.T, new @ votes.T)


def _kernel(block, kind):
    f, e = block
    if kind == "evolve":
        return 1 + e
    if kind == "frozen":
        return 1 + f
    if kind == "additive":
        return 1 + f + e
    return (1 + f) * (1 + e)


def _read(scores, cutoff):
    order = np.argsort(-scores, axis=1, kind="stable")
    gap = np.take_along_axis(scores, order[:, :2], axis=1)
    margin = gap[:, 0] - gap[:, 1]
    return np.where(margin > cutoff, order[:, 0], 0), margin


class EvidenceIntegrator:
    """Fit a receiver on disjoint labeled examples. Index zero means review.

    The frozen-state kernel F and same-vote kernel E give a joint kernel
    1 + F + E + F*E. The product lets a vote's effect vary by neighborhood.
    A grouped cross-fit can select a simpler receiver instead.
    """

    def __init__(self, *, false_cost=1.0):
        if type(false_cost) not in (int, float) or not 1 <= false_cost <= 100:
            raise ValueError("false_cost must be between 1 and 100")
        self.false_cost = false_cost
        self._ready = False

    def _vote(self, answers):
        # Abstention or malformed generation has no positive vote.
        return np.array(
            [[float(x == label) for label in self.labels[1:]] for x in answers]
        )

    def fit(self, states, answers, targets, *, groups=None, routed=None):
        """Fit once. Use None for requests that should be reviewed. Group related rows."""
        if self._ready:
            raise RuntimeError("Create a new receiver to recalibrate")
        x = _matrix(states, 512)
        n = len(x)
        actual = _labels(targets, n)
        active = _flags(routed, n, True)
        keys = sorted(set(actual) - {None})
        if not 2 <= len(keys) <= 64 or any(actual.count(k) < 2 for k in set(actual)):
            raise ValueError(
                "Use 2–64 classes and at least two rows per observed class including review"
            )
        self.labels = (None, *keys)
        y = np.array([self.labels.index(j) for j in actual])
        Y = np.eye(len(self.labels))[y]
        v = self._vote(_labels(answers, n)) * active[:, None]
        if groups is None:
            groups = [str(i) for i in range(n)]
        g = _labels(groups, n)
        if None in g or len(set(g)) < 4:
            raise ValueError("Use at least four independent groups")
        if any(len({k for k, t in zip(g, actual) if t == a}) < 2 for a in set(actual)):
            raise ValueError("Use two or more groups per observed class")
        # Fixed partitions, independent of order within a group. No held-out centering.
        order = np.random.default_rng(42).permutation(sorted(set(g)))
        fold = {k: i % 4 for i, k in enumerate(order)}
        ids = np.array([fold[k] for k in g])
        configs = [
            (k, a)
            for k in ("frozen", "evolve", "additive", "interaction")
            for a in (0.1, 1.0, 4.0)
        ]
        oof = {c: np.empty_like(Y) for c in configs}
        for i in range(4):
            mask = ids == i
            A, B = _blocks(x[~mask], x[mask], v[~mask], v[mask])
            for k, a in configs:
                w = np.linalg.solve(_kernel(A, k) + a * np.eye((~mask).sum()), Y[~mask])
                oof[k, a][mask] = _kernel(B, k) @ w

        def loss(p):
            return float(np.sum((p != y) * np.where(y == 0, self.false_cost, 1.0)))

        def tune(kind):
            options = []
            for (k, a), s in oof.items():
                if k != kind:
                    continue
                for cut in (0.0, 0.05, 0.15):
                    pred = _read(s, cut)[0]
                    if k == "evolve":
                        pred = np.where(
                            (v.sum(1) > 0) & (pred == 1 + v.argmax(1)), pred, 0
                        )
                    if k in ("additive", "interaction"):
                        pred = np.where((pred == fp) | (pred == ep), pred, 0)
                    if k != "frozen":
                        pred = np.where(active, pred, 0)
                    options.append((loss(pred), -a, cut, pred))
            risk, neg, cut, p = min(options, key=lambda t: t[:3])
            self.settings[kind] = dict(loss=risk, ridge=-neg, cutoff=cut)
            return p

        self.settings = {}
        fp = tune("frozen")
        ep = tune("evolve")
        for k in ("additive", "interaction"):
            tune(k)
        fs = oof["frozen", self.settings["frozen"]["ridge"]]
        ev = np.column_stack([1 - v.sum(1), v])
        options = []
        for weight in (0.2, 0.4, 0.6, 0.8):
            for cut in (0.0, 0.05, 0.15):
                p = _read(fs * (1 - weight) + ev * weight, cut)[0]
                p = np.where(active & ((p == fp) | (p == ep)), p, 0)
                options.append((loss(p), weight, cut))
        risk, weight, cut = min(options)
        self.settings["mix"] = dict(loss=risk, weight=weight, cutoff=cut)
        # Resolve equal development losses in favor of a single receiver.
        self.settings["frozen"]["scoped_loss"] = loss(np.where(active, fp, 0))
        self.selected = min(
            ("frozen", "evolve", "mix", "additive", "interaction"),
            key=lambda k: (
                loss(np.where(active, fp, 0))
                if k == "frozen"
                else self.settings[k]["loss"]
            ),
        )
        self._mean = x.mean(0)
        self._states = _unit(x - self._mean)
        self._votes = v
        block = (self._states @ self._states.T, v @ v.T)
        self._weights = {
            k: np.linalg.solve(_kernel(block, k) + cfg["ridge"] * np.eye(n), Y)
            for k, cfg in self.settings.items()
            if k != "mix"
        }
        self._review_seen = None in actual
        self._groups = set(g)
        self._confirmed = False
        self._ready = True
        return self

    def confirm(
        self, states, answers, targets, *, groups, routed=None, incumbent="evolve"
    ):
        """Freeze one challenge against the declared incumbent using new groups.

        Apply only once, before final scoring. No parameter or cutoff is refitted.
        """
        if not self._ready or self._confirmed:
            raise RuntimeError("Confirm once after fitting, before final evaluation")
        if incumbent not in ("evolve", "frozen"):
            raise ValueError("Use the evolve or frozen incumbent")
        x = _matrix(states, 256)
        n = len(x)
        actual = _labels(targets, n)
        g = _labels(groups, n)
        if None in g or len(set(g)) < 4 or self._groups.intersection(g):
            raise ValueError(
                "Supply at least four confirmation groups disjoint from fitting"
            )
        if (
            set(actual) - set(self.labels)
            or set(self.labels[1:]) - set(actual)
            or (self._review_seen and None not in actual)
        ):
            raise ValueError("Cover all calibrated classes in confirmation")
        proposal = self.selected
        previous = self.decide(x, answers, routed=routed, policy=incumbent)
        proposed = self.decide(x, answers, routed=routed, policy=proposal)
        delta = dict.fromkeys(g, 0.0)
        fixes = breaks = new_false = 0
        for key, y, b, c in zip(g, actual, previous, proposed):
            old = b.answer == y
            new = c.answer == y
            fixes += int(new and not old)
            breaks += int(old and not new)
            new_false += int(y is None and old and not new)
            delta[key] += (int(new) - int(old)) * (
                self.false_cost if y is None else 1.0
            )
        saving = sum(delta.values())
        worst = saving - max(delta.values())
        use = saving > 1e-9 and worst > 1e-9 and not new_false
        self.selected = proposal if use else incumbent
        self._confirmed = True
        self._groups.update(g)
        return dict(
            incumbent=incumbent,
            challenger=proposal,
            selected=self.selected,
            corrected=fixes,
            broken=breaks,
            new_false_answers=new_false,
            n=n,
            groups=len(delta),
            saving=saving,
            worst_leave_one_group_out=worst,
        )

    def decide(self, states, answers, *, routed=None, blocked=None, policy="adaptive"):
        """Choose a receiver, request review or honor an application veto."""
        if not self._ready:
            raise RuntimeError("Fit the receiver before use")
        x = _matrix(states, 256)
        if x.shape[1] != self._states.shape[1]:
            raise ValueError("State width changed")
        active = _flags(routed, len(x), True)
        veto = _flags(blocked, len(x), False)
        v = self._vote(_labels(answers, len(x))) * active[:, None]
        k = self.selected if policy == "adaptive" else policy
        if k not in self.settings:
            raise ValueError("Unknown evidence policy")
        b = (_unit(x - self._mean) @ self._states.T, v @ self._votes.T)
        fs = _kernel(b, "frozen") @ self._weights["frozen"]
        es = _kernel(b, "evolve") @ self._weights["evolve"]
        fp = _read(fs, self.settings["frozen"]["cutoff"])[0]
        ep = _read(es, self.settings["evolve"]["cutoff"])[0]
        raw = np.where(v.sum(1) > 0, 1 + v.argmax(1), 0)
        ep = np.where(ep == raw, ep, 0)
        if k == "mix":
            w = self.settings["mix"]["weight"]
            s = (1 - w) * fs + w * np.column_stack([1 - v.sum(1), v])
        elif k == "frozen":
            s = fs
        elif k == "evolve":
            s = es
        else:
            s = _kernel(b, k) @ self._weights[k]
        # Counterfactual score change with this vote masked, same fitted weights.
        if k == "mix":
            delta = w * (
                np.column_stack([1 - v.sum(1), v]) - np.eye(len(self.labels))[0]
            )
        elif k == "frozen":
            delta = np.zeros_like(fs)
        else:
            delta = s - _kernel((b[0], np.zeros_like(b[1])), k) @ self._weights[k]
        pick, gap = _read(s, self.settings[k]["cutoff"])
        results = []
        for i, j in enumerate(pick):
            reason = "selected"
            if veto[i]:
                reason = "application veto"
            elif not active[i]:
                reason = "outside adapter scope"
            elif not fp[i] and not ep[i]:
                reason = "both deferred"
            elif not j:
                reason = "review or small margin"
            elif (k == "evolve" and j != ep[i]) or j not in (fp[i], ep[i]):
                reason = "no supporting receiver"
            elif fp[i] == ep[i]:
                reason = "agreement"
            answer = self.labels[j] if reason in ("selected", "agreement") else None
            results.append(
                EvidenceDecision(
                    answer,
                    "answer" if answer is not None else "review",
                    reason,
                    self.labels[raw[i]],
                    self.labels[fp[i]],
                    k,
                    float(gap[i]),
                    dict(
                        review=float(s[i, 0]),
                        labels=dict(zip(self.labels[1:], s[i, 1:].tolist())),
                        evolve_eligible=bool(ep[i]),
                        vote_effect=dict(zip(self.labels[1:], delta[i, 1:].tolist())),
                        review_effect=float(delta[i, 0]),
                    ),
                    bool(active[i]),
                )
            )
        return results


class EvidenceSession:
    """Context-managed local HF or MLX session. Opens a verified branch and a frozen model.

    Invalid or missing artifacts raise by default. Set on_error="review" for
    explicit, fail-closed service responses. No unverified fallback generation.
    """

    def __init__(
        self,
        model,
        run,
        *,
        template="{text}",
        device="auto",
        backend="auto",
        layer=None,
        max_weight_gb=4,
        false_cost=1.0,
        on_error="raise",
    ):
        if (
            not isinstance(template, str)
            or template.count("{text}") != 1
            or len(template) > 2048
            or on_error not in ("raise", "review")
            or type(max_weight_gb) != int
            or not 1 <= max_weight_gb <= 64
        ):
            raise ValueError("Check template, on_error and per-model weight limit")
        self.receiver = EvidenceIntegrator(false_cost=false_cost)
        self.model, self.run, self.template = model, Path(run), template
        self.device, self.layer, self.limit = device, layer, max_weight_gb
        self.backend = backend
        self.on_error = on_error
        self.warning = None
        self._stack = None
        self._closed = False

    def __enter__(self):
        from .evolve import load_verified
        from .portable.session import from_pretrained

        if self._closed or self._stack is not None:
            raise RuntimeError("Use a fresh session")
        stack = ExitStack()
        with stack:
            try:
                self._skill = stack.enter_context(
                    load_verified(
                        self.model,
                        self.run / "skill.safetensors",
                        self.run / "report.json",
                        device=self.device,
                        backend=self.backend,
                        max_weight_gb=self.limit,
                    )
                )
                self._base = stack.enter_context(
                    from_pretrained(
                        self.model,
                        backend=getattr(self._skill, "backend", "hf"),
                        device=self.device,
                        download=False,
                        max_weight_gb=self.limit,
                    )
                )
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
                ImportError,
            ) as exc:
                if self.on_error == "raise":
                    raise
                self.warning = (
                    f"Could not open verified evidence session ({type(exc).__name__})"
                )
                stack.close()
            if self.warning is None:
                if self.layer is None:
                    self.layer = self._base.layers[1]
                if type(self.layer) != int or self.layer not in self._base.layers:
                    raise ValueError(
                        f"Choose a measured layer from {self._base.layers}"
                    )
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Release both decoders and calibrated reference states."""
        self._closed = True
        if self._stack is not None:
            self._stack.close()
            self._stack = None
        self.receiver = None
        self._fit_text = set()

    def _check(self, texts, limit):
        if self._stack is None:
            raise RuntimeError("Use with EvidenceSession(...)")
        if (
            not isinstance(texts, (list, tuple))
            or not 1 <= len(texts) <= limit
            or any(
                not isinstance(t, str) or not t.strip() or len(t) > 32768 for t in texts
            )
        ):
            raise ValueError(f"Supply 1–{limit} nonempty texts")

    def _measure(self, texts):
        states = []
        answers = []
        active = []
        for i in range(0, len(texts), 16):
            batch = texts[i : i + 16]
            prompts = [self.template.replace("{text}", t) for t in batch]
            if self._skill.config.selective:
                decisions = self._skill.decide(prompts)
                flags = [d["routed"] for d in decisions]
                votes = [d["answer"] for d in decisions]
            else:
                flags = self._skill.route(prompts)
                selected = [q for q, f in zip(prompts, flags) if f]
                gen = iter(self._skill.generate(selected) if selected else [])
                votes = [next(gen) if f else None for f in flags]
            answers.extend(votes)
            active.extend(flags)
            states.append(self._base.states(batch, layer=self.layer, pooled=True))
        return np.vstack(states), answers, active

    def measure(self, texts):
        """Return pooled states, adapter completions and scope flags for diagnostics."""
        self._check(texts, 256)
        if self.warning:
            raise RuntimeError(self.warning)
        return self._measure(texts)

    def fit(self, examples, *, groups=None):
        """Fit from (text, label or None) rows distinct from teaching and final tests."""
        if not isinstance(examples, (list, tuple)) or any(
            not isinstance(row, (list, tuple)) or len(row) != 2 for row in examples
        ):
            raise ValueError("Expected (text, target) pairs")
        texts = [x[0] for x in examples]
        self._check(texts, 512)
        if len(_text_keys(texts)) != len(texts):
            raise ValueError("Duplicate calibration request")
        if not self.warning:
            try:
                x, v, r = self._measure(texts)
            except (RuntimeError, OSError, ValueError) as exc:
                if self.on_error == "raise":
                    raise
                self.warning = f"Calibration unavailable ({type(exc).__name__})"
                return self
            self.receiver.fit(x, v, [y for _, y in examples], groups=groups, routed=r)
            self._fit_text = _text_keys(texts)
        return self

    def confirm(self, examples, *, groups, incumbent="evolve"):
        """Compare the cross-fit winner to one incumbent on a separate queue, once."""
        if (
            self.warning
            or self.receiver is None
            or not self.receiver._ready
            or self.receiver._confirmed
        ):
            raise RuntimeError("Confirm once in a calibrated, available session")
        if not isinstance(examples, (list, tuple)) or any(
            not isinstance(row, (list, tuple)) or len(row) != 2 for row in examples
        ):
            raise ValueError("Expected (text, target) pairs")
        texts = [row[0] for row in examples]
        self._check(texts, 256)
        keys = _text_keys(texts)
        if len(keys) != len(texts) or keys.intersection(self._fit_text):
            raise ValueError("Duplicate or overlapping confirmation request")
        x, v, r = self._measure(texts)
        return self.receiver.confirm(
            x, v, [y for _, y in examples], groups=groups, routed=r, incumbent=incumbent
        )

    def decide(self, texts, *, blocked=None, policy="adaptive"):
        """Return one EvidenceDecision per request. blocked=True always forces review."""

        self._check(texts, 256)
        _flags(blocked, len(texts), False)
        warning = self.warning
        if not warning:
            try:
                x, v, r = self.measure(texts)
            except (RuntimeError, OSError, ValueError) as exc:
                if self.on_error == "raise":
                    raise
                warning = f"Evidence unavailable ({type(exc).__name__})"
        if warning:
            return [
                EvidenceDecision(
                    None,
                    "review",
                    "unavailable",
                    None,
                    None,
                    policy,
                    0.0,
                    {},
                    False,
                    warning,
                )
                for _ in texts
            ]
        return [
            replace(row, layer=self.layer)
            for row in self.receiver.decide(
                x, v, routed=r, blocked=blocked, policy=policy
            )
        ]
