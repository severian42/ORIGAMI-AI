"""Map separated natural-language steps to a verified operator alphabet."""

from __future__ import annotations
from collections import Counter
from itertools import product
from copy import deepcopy
import re
from time import perf_counter
import numpy as np
from .discovery import _name, _seal
from .dynamics import DynamicsReceiver, _label, _run
from .synthesis_capture import _native
from ..learning.trainer import normalize


def _capture(e, phrases, seen=None):
    e._require("ready")
    if not 1 <= len(phrases) <= 256 or not all(_name(p) for p in phrases):
        raise ValueError("Use 1–256 short step descriptions")
    start = perf_counter()
    data = e._prompts(
        [f"Instruction: {p}\nThe single requested action is" for p in phrases], seen
    )
    batch = min(e.config.batch, 32)
    positions = 0
    parts = []
    with e._original():
        for i in range(0, len(data), batch):
            q = [a[0] for a in data[i : i + batch]]
            _, h = _native(e, q, [0])
            if (
                not np.isfinite(h).all()
                or len(h.shape) != 3
                or h.shape[1] != 3
                or len(data) * 3 * h.shape[2] > 12000000
            ):
                raise ValueError("Invalid or oversized command features")
            positions += len(q) * max(max(map(len, q)), 17 if e.backend == "mlx" else 1)
            parts.append(h)
    return np.concatenate(parts), dict(
        prompts=len(data),
        tokens=sum(len(a[0]) for a in data),
        positions=positions,
        seconds=perf_counter() - start,
    )


def _text(phrases, mode, columns=None):
    rows = []
    for p in phrases:
        w = normalize(p)
        tok = re.findall(r"\w+", w)
        if mode == "char":
            row = Counter(
                w[i : i + n] for n in range(2, 6) for i in range(len(w) + 1 - n)
            )
        elif mode == "position":
            row = Counter((v, min(3, j * 4 // len(tok))) for j, v in enumerate(tok))
            row.update(tok)
        else:
            row = Counter(
                " ".join(tok[i : i + n])
                for n in range(1, 4 if mode == "grams" else 2)
                for i in range(len(tok) + 1 - n)
            )
        rows.append(row)
    if columns is None:
        columns = list(dict.fromkeys(k for r in rows for k in r))
    return np.array([[r[c] for c in columns] for r in rows], float), columns


def _view(p, h, mode, keys=None):
    if mode in ("last", "mean", "static"):
        return h[:, ("last", "mean", "static").index(mode)].astype(float), None
    if mode == "joint":
        return h[:, :2].reshape(len(h), -1).astype(float), None
    return _text(p, mode, keys)


def _norm(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def _effect_space(receiver):
    # The supervised target is the action's effect on every short continuation,
    # not the arbitrary spelling, magnitude or matrix coordinates of the action.
    rows = []
    prg = receiver.report["program"]
    for n in range(4):
        for w in product(receiver.symbols, repeat=n):
            for j in range(n + 1):
                rows.append(
                    [
                        _run(prg, w[:j] + (s,) + w[j:])["answer"]
                        for s in receiver.symbols
                    ]
                )
    return np.array(rows, float).T


def _choose(scores):
    ids = scores.argmax(1)
    delta = np.diff(np.sort(scores, axis=1)[:, -2:], axis=1)[:, 0]
    return np.where(delta <= 1e-8, -1, ids)


def _model(x, y, targets, kind, lam):
    mu = x.mean(0)
    a = _norm(x - mu)
    if kind == "centroid":
        centers = _norm(np.stack([a[y == j].mean(0) for j in range(len(targets))]))
        return lambda b: _choose(_norm(b - mu) @ centers.T)
    gram = a @ a.T
    k = lambda t: t if kind == "linear" else t + 0.5 * t * t
    lookup = np.eye(len(targets))[y]
    alpha = np.linalg.solve(k(gram) + lam * np.eye(len(y)), lookup - lookup.mean(0))
    # Expected squared distance to each observed response profile, up to a constant.
    geometry = 2 * targets @ targets.T
    bias = (targets**2).sum(1)

    def predict(b):
        weights = k(_norm(b - mu) @ a.T) @ alpha + lookup.mean(0)
        return _choose(weights @ geometry - bias)

    return predict


def _search(train, dev, profiles, modes):
    p, h, y = train
    q, v, t = dev
    options = []
    for mode in modes:
        x, keys = _view(p, h, mode)
        b, _ = _view(q, v, mode, keys)
        for kind, l in [("centroid", 0.0)] + list(
            product(("linear", "quadratic"), (0.003, 0.03, 0.3, 3.0))
        ):
            f = _model(x, y, profiles, kind, l)
            options.append(dict(recipe=(mode, kind, l), hits=int((f(b) == t).sum())))
    return max(options, key=lambda r: r["hits"]), options


def _compile(train, profiles, recipe):
    p, h, y = train
    mode, kind, lam = recipe
    x, keys = _view(p, h, mode)
    f = _model(x, y, profiles, kind, lam)
    return lambda q, v: f(_view(q, v, mode, keys)[0])


def _pick(receiver, train, dev, all_controls=False):
    effects = _effect_space(receiver)
    ids = np.eye(len(effects))
    views = ("last", "mean", "joint")
    methods = dict(ordinary=(ids, views), effects=(effects, views))
    if all_controls:
        methods.update(
            static=(ids, ("static",)),
            text=(ids, ("grams", "char", "position", "words")),
        )
    reports = {}
    models = {}
    for name, (target, modes) in methods.items():
        best, trials = _search(train, dev, target, modes)
        reports[name] = dict(best=best, trials=trials)
        models[name] = _compile(train, target, best["recipe"])
    which = max(("ordinary", "effects"), key=lambda s: reports[s]["best"]["hits"])
    return models, dict(chosen=which, search=reports)


def _gate(verification, protected):
    reasons = []
    stats = {}
    for key, (pred, y) in zip(("verification", "protected"), (verification, protected)):
        n = int((pred == y).sum())
        stats[key] = dict(correct=n, total=len(y))
        if n < (0.80 if key == "verification" else 1.0) * len(y):
            reasons.append(key)
    return dict(accepted=not reasons, reasons=reasons, **stats)


def _targets(receiver, phrases, probe):
    tests = receiver.distinctions()
    patterns = list(zip(*(r["outcomes"] for r in tests)))
    y = []
    for p in phrases:
        fingerprint = tuple(
            _label(probe(tuple(t["before"]), p, tuple(t["after"]))) for t in tests
        )
        if fingerprint not in patterns:
            raise ValueError("Phrase response outside the known operator profiles")
        y.append(patterns.index(fingerprint))
    if set(y) != set(range(len(patterns))):
        raise ValueError("Each panel must cover the whole command alphabet")
    return np.array(y), len(phrases) * len(tests)


class CommandReader:
    """A session-bound extension. On rejection only canonical commands work."""

    def __init__(self, e, receiver, model, report):
        self._e = e
        self._receiver = receiver
        self._model = model if report["decision"]["accepted"] else None
        self._report = deepcopy(report)
        self._stamp = _seal(self._report)

    @property
    def accepted(self):
        return self._model is not None

    @property
    def report(self):
        return deepcopy(self._report)

    def verify(self):
        self._e._require("ready")
        self._receiver.verify()
        if (
            _seal(self._report) != self._stamp
            or self._e.profile != self._report["profile"]
        ):
            raise ValueError("Command reader record changed")
        return True

    def translate(self, phrases):
        self.verify()
        if (
            not isinstance(phrases, (tuple, list))
            or len(phrases) > 256
            or not all(map(_name, phrases))
        ):
            raise ValueError("Supply up to 256 distinct or repeated steps")
        names = self._receiver.symbols
        novel = list(dict.fromkeys(p for p in phrases if p not in names))
        work = dict(prompts=0, tokens=0, positions=0, seconds=0.0)
        mapping = {s: s for s in names}
        if novel and self.accepted:
            h, work = _capture(self._e, novel)
            for p, i in zip(novel, self._model(novel, h)):
                mapping[p] = names[i] if i >= 0 else None
        return dict(commands=[mapping.get(p) for p in phrases], work=work)

    def predict(self, phrases, *, trace=False):
        t = self.translate(phrases)
        if None in t["commands"]:
            return dict(**t, answer=None, coordinate=None, states=None)
        return dict(**t, **self._receiver.predict(t["commands"], trace=trace))


def bind(e, receiver, *, train, development, verification, protected, probe):
    e._require("ready")
    if (
        not isinstance(receiver, DynamicsReceiver)
        or not receiver.verify()
        or not receiver.accepted
        or not callable(probe)
    ):
        raise ValueError("Require a verified dynamics receiver and a probe")
    start = perf_counter()
    work = {}
    seen = set()

    def panel(key, p):
        if (
            not isinstance(p, (tuple, list))
            or not 6 <= len(p) <= 256
            or not all(map(_name, p))
            or set(p).intersection(receiver.symbols)
        ):
            raise ValueError("Use 6–256 new expressions in each panel")
        h, w = _capture(e, p, seen)
        y, w["checks"] = _targets(receiver, p, probe)
        work[key] = w
        return p, h, y

    train_set = panel("train", train)
    dev = panel("development", development)
    models, report = _pick(receiver, train_set, dev)
    model = models[report["chosen"]]

    def audit(key, p):
        a, v, y = panel(key, p)
        return model(a, v), y

    report.update(
        decision=_gate(
            audit("verification", verification), audit("protected", protected)
        ),
        work=work,
        profile=e.profile,
        backend=e.backend,
        schema="origami.command_reader/1",
        seconds=perf_counter() - start,
    )
    return CommandReader(e, receiver, model, report)
