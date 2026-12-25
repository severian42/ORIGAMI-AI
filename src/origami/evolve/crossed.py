"""Four-prompt interaction readout for a known two-way exclusive assignment."""

from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .contextual import (
    _channel,
    _classify,
    _normalize,
    _kernel,
    _validate,
    _compile,
    _hash,
    _freeze,
    _seal,
    _name,
    CONTEXT,
    BASE,
    EXTRA,
)
from .context_session import ContextualReceiver
from .context_capture import encode, measure
import math


def check_grid(rows, forms, *, labeled):
    if (
        not isinstance(rows, (tuple, list))
        or not rows
        or len(rows) % 2
        or len(rows) > 512
    ):
        raise ValueError("Supply two question rows per world")
    groups = set()
    for a, b in zip(rows[::2], rows[1::2]):
        if not isinstance(a, dict) or not isinstance(b, dict):
            raise ValueError("Expected two records")
        g = a.get("group")
        if not _name(g) or g != b.get("group") or g in groups:
            raise ValueError("Use two consecutive rows per distinct group")
        groups.add(g)
        if labeled and (a.get("y"), b.get("y")) not in ((0, 1), (1, 0)):
            raise ValueError(
                "Each assignment must have one positive answer per order and question"
            )
        for k in forms:
            for row in (a, b):
                if (
                    not isinstance(row.get(k), (tuple, list))
                    or len(row[k]) != 2
                    or not all(isinstance(v, str) and "\n" in v for v in row[k])
                ):
                    raise ValueError(
                        "Use two orders per question with a final question line"
                    )
                if row[k][0].rsplit("\n", 1)[1] != row[k][1].rsplit("\n", 1)[1]:
                    raise ValueError("Keep the same question for both orders")
            if (
                any(
                    u.rsplit("\n", 1)[0] != v.rsplit("\n", 1)[0]
                    for u, v in zip(a[k], b[k])
                )
                or a[k][0] == b[k][0]
            ):
                raise ValueError("Use the same two stories and two different questions")


def interaction(x, forms=1):
    """Columns are the two orders, rows are questions. Forms are adjacent within each row."""
    if forms not in (1, 2) or len(x) % (4 * forms):
        raise ValueError("Incomplete grid")
    z = np.asarray(x, dtype=float).reshape(
        len(x) // (4 * forms), 2, forms, 2, *x.shape[1:]
    )
    y = ((z[:, 0, :, 0] - z[:, 0, :, 1]) - (z[:, 1, :, 0] - z[:, 1, :, 1])) / 4
    return y.reshape(len(x) // 4, *x.shape[1:])


def _target(panel):
    if (
        panel.groups[::2] != panel.groups[1::2]
        or len(set(panel.groups)) * 2 != len(panel.ids)
        or not np.array_equal(panel.y[::2], 1 - panel.y[1::2])
    ):
        raise ValueError("Incorrect group or label crossing")
    return np.repeat(panel.y[::2], len(panel.z) // (2 * len(panel.y)))


def _direct(x, forms):
    z = interaction(x, forms)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    # Equal static averages can have tiny rounding differences. Do not amplify them.
    return np.where(norms > 1.0e-6, z / np.maximum(norms, 1.0e-6), 0.0)


def _odd(k, kind):
    return k if kind == "linear" else k + 0.5 * k**3


def _components(train, test, forms, direct):
    if direct:
        return _direct(train, 2), _direct(test, forms)
    mu = train.mean(0)
    return _normalize(train, mu), _normalize(test, mu)


def _recipes(x, v, y, truth, dev, source, branch, regs):
    direct = branch == "interaction"
    a, b = _components(x, v, 2, direct)
    kernel = _odd if direct else _kernel
    k = a @ a.T
    r = b @ a.T
    response = 2.0 * (truth if direct else y) - 1
    results = []
    for kind in ("linear", "nonlinear"):
        gram = kernel(k, kind)
        cross = kernel(r, kind)
        for lam in regs:
            alpha = np.linalg.solve(gram + lam * np.eye(len(a)), response)
            score = cross @ alpha
            if not direct:
                score = interaction(score, 2)
            correct = _classify(score) == dev
            results.append(
                dict(
                    recipe=(source, branch, kind, lam),
                    hits=int(correct.sum()),
                    both=int(correct.reshape(-1, 2).all(1).sum()),
                    n=len(dev),
                )
            )
    return results


def _rank(r):
    return r["hits"], r["both"]


def _grid(t, d, sources, branch, regs):
    tic = perf_counter()
    rows = []
    for s in sources:
        rows.extend(
            _recipes(
                _channel(t.h, s),
                _channel(d.h, s),
                t.truth,
                _target(t),
                _target(d),
                s,
                branch,
                regs,
            )
        )
    return dict(best=max(rows, key=_rank), trials=rows, seconds=perf_counter() - tic)


@dataclass(frozen=True, eq=False)
class _Assignment:
    recipe: tuple
    ordinary: object = None
    reference: np.ndarray | None = None
    weights: np.ndarray | None = None

    def score(self, z, h, forms=1):
        if self.recipe[0] == "raw":
            return interaction(z[:, 1].astype(float) - z[:, 0], forms)
        if self.ordinary is not None:
            return interaction(self.ordinary.scores(h), forms)
        u = _direct(_channel(h, self.recipe[0]), forms)
        if self.recipe[2] == "linear":
            return u @ self.weights
        return _odd(u @ self.reference.T, self.recipe[2]) @ self.weights

    def predict(self, z, h, forms=1):
        return _classify(self.score(z, h, forms))

    def digest(self):
        if self.ordinary is not None:
            return _seal([self.recipe, self.ordinary.digest()])
        if self.reference is None:
            return _seal(self.recipe)
        return _seal([self.recipe, _hash(self.reference), _hash(self.weights)])

    @property
    def size(self):
        if self.ordinary is not None:
            return self.ordinary.size
        return (
            self.reference.nbytes + self.weights.nbytes
            if self.reference is not None
            else 0
        )


def compile_grid(t, recipe):
    name, branch, kind, lam = recipe
    if branch == "ordinary":
        return _Assignment(tuple(recipe), _compile(t, (name, kind, "ridge", lam)))
    x = _direct(_channel(t.h, name), 2)
    w = np.linalg.solve(
        _odd(x @ x.T, kind) + lam * np.eye(len(x)), 2.0 * _target(t) - 1
    )
    if kind == "linear":
        w = x.T @ w
        x = np.empty((0, 0))
    return _Assignment(tuple(recipe), None, _freeze(x), _freeze(w))


def fit_grid(t, d):
    _validate(t, d)
    raw = _Assignment(("raw",))
    pools = {k: _grid(t, d, CONTEXT, k, BASE) for k in ("ordinary", "interaction")}
    name = max(pools, key=lambda k: _rank(pools[k]["best"]))
    best = pools[name]["best"]
    model = compile_grid(t, best["recipe"])
    if int((model.predict(d.z, d.h, 2) == _target(d)).sum()) != best["hits"]:
        raise ArithmeticError("Compiled grid mismatch")
    return (
        raw,
        model,
        dict(
            incumbent="raw",
            before=int((raw.predict(d.z, d.h, 2) == _target(d)).sum()),
            search=pools,
            selected=name,
            recipe=model.recipe,
            digest=model.digest(),
            bytes=model.size,
        ),
    )


def changes(y, old, new):
    a, b = old == y, new == y
    w = int((b & ~a).sum())
    l = int((a & ~b).sum())
    n = w + l
    return dict(
        n=len(y),
        before=int(a.sum()),
        after=int(b.sum()),
        rescued=w,
        broken=l,
        p=sum(math.comb(n, i) for i in range(w, n + 1)) / (1 << n),
    )


def gate_grid(r, v, p):
    reasons = []
    choice = r["search"][r["selected"]]["best"]
    if r["before"] >= 0.9 * choice["n"]:
        reasons.append("sufficient")
    if choice["hits"] <= r["before"]:
        reasons.append("development")
    if (v["after"] - v["before"]) < 0.02 * v["n"] or v["p"] > 0.05 / 8:
        reasons.append("verification")
    if not p["before"] or p["broken"]:
        reasons.append("protection")
    return dict(accepted=not reasons, verification=v, protected=p, reasons=reasons)


def audit_grid(t, d, v, p, old, model, r):
    _validate(t, d, v, p)
    if model.digest() != r["digest"]:
        raise ValueError("Changed model")

    def measure_panel(x):
        return changes(_target(x), old.predict(x.z, x.h), model.predict(x.z, x.h))

    return gate_grid(r, measure_panel(v), measure_panel(p))


class CrossedReceiver(ContextualReceiver):
    """Resolve one assignment using all four cells. Only valid with the caller's exclusive constraint."""

    def explain(self):
        self.verify()
        d = self._report["decision"]
        v = d["verification"]
        p = d["protected"]
        decision = (
            "Use " + "/".join(self._report["recipe"][:3])
            if d["accepted"]
            else "Keep raw interaction due to " + ", ".join(d["reasons"])
        )
        return f"{decision}. Verification assignments {v['before']} to {v['after']} of {v['n']}. Protected losses {p['broken']}."

    def predict(self, rows):
        self.verify()
        check_grid(rows, ("x",), labeled=False)
        if self._groups.intersection(r["group"] for r in rows):
            raise ValueError("Supply new groups")
        flat = encode(
            self._e, rows, ("x",), set(self._keys), set(self._seen), labeled=False
        )
        z, h, work = measure(self._e, flat, list(self._ids), self._stop)
        start = perf_counter()
        scores = self._reader.score(z, h)
        pred = _classify(scores)
        work["readout_seconds"] = perf_counter() - start
        return dict(
            assignments=[
                dict(
                    group=row["group"],
                    label=None if y < 0 else self._report["labels"][y],
                    diagonal=int(y),
                    margin=float(s),
                )
                for row, y, s in zip(rows[::2], pred, scores)
            ],
            work=work,
        )
