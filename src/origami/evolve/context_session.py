"""A verified in-session reader for single binary questions."""

from copy import deepcopy
from time import perf_counter
import numpy as np
from .contextual import _Data, _fit, _audit
from .context_capture import encode, measure, nuisance, vocabulary
from .discovery import _seal


class ContextualReceiver:
    """Only the accepted classifier or the fallback is kept. No model changes."""

    def __init__(self, e, reader, report, keys, seen, stop, ids, groups):
        self._e = e
        self._reader = reader
        self._report = deepcopy(report)
        self._keys = frozenset(keys)
        self._seen = frozenset(seen)
        self._stop = frozenset(stop)
        self._ids = tuple(ids)
        self._groups = frozenset(groups)
        self._stamp = self._digest()

    def _digest(self):
        return _seal(
            [
                self._e.profile,
                self._reader.digest(),
                self._report,
                self._ids,
                sorted(self._stop),
            ]
        )

    def verify(self):
        """Check that the session is live and the local receiver record is unchanged."""
        self._e._require("ready")
        if self._stamp != self._digest():
            raise ValueError("Contextual receiver changed")
        return True

    @property
    def report(self):
        return deepcopy(self._report)

    @property
    def accepted(self):
        return self._report["decision"]["accepted"]

    def explain(self):
        self.verify()
        r = self._report
        a = r["decision"]
        v, g = a["verification"], a["protected"]
        choice = (
            "Use " + "/".join(r["recipe"][:3])
            if a["accepted"]
            else "Keep " + r["incumbent"] + " due to " + ", ".join(a["reasons"])
        )
        return (
            f"{choice}. Verification pairs {v['before']} to {v['after']} of {v['total']}. "
            f"Protected losses {g['broken']} of {g['held']} correct answers."
        )

    def predict(self, rows):
        """Use a fresh list of id and text records. Never consult another ordering."""
        self.verify()
        if isinstance(rows, (list, tuple)) and any(
            isinstance(r, dict) and r.get("group") in self._groups for r in rows
        ):
            raise ValueError("Supply new groups")
        flat = encode(
            self._e,
            rows,
            ("text",),
            set(self._keys),
            set(self._seen),
            paired=False,
            labeled=False,
        )
        z, h, work = measure(self._e, flat, list(self._ids), self._stop)
        start = perf_counter()
        pred = self._reader.predict(z, h)
        work["readout_seconds"] = perf_counter() - start
        return dict(
            rows=[
                dict(
                    id=r["id"],
                    index=int(y),
                    answer=None if y < 0 else self._report["labels"][y],
                )
                for r, y in zip(rows, pred)
            ],
            work=work,
        )


def synthesize(
    e, *, train, development, verification, protected, labels, crossed=False
):
    from .crossed import CrossedReceiver, fit_grid, audit_grid, check_grid

    e._require("ready")
    if e._seen:
        raise ValueError("Open a fresh Evolve session")
    start = perf_counter()
    ids, _ = vocabulary(e, labels, [1, 0])
    keys = set()
    seen = set()
    work = {}
    groups = set()
    stop = None

    def panel(name, rows, forms):
        nonlocal stop
        cap = 192 if name == "train" else 512
        if not isinstance(rows, (list, tuple)) or not 8 <= len(rows) <= cap:
            raise ValueError(f"Need 8–{cap} {name} pairs")
        if crossed:
            check_grid(rows, forms, labeled=True)
        flat = encode(e, rows, forms, keys, seen)
        g = tuple(r.get("group", r["id"]) for r in rows)
        if (
            not all(isinstance(x, str) and x.strip() for x in g)
            or groups.intersection(g)
            or len(set(g)) < 8
        ):
            raise ValueError("Use eight or more disjoint group IDs per panel")
        groups.update(g)
        if stop is None:
            stop = nuisance(rows)
        z, h, work[name] = measure(e, flat, ids, stop)
        return _Data(
            tuple(r["id"] for r in rows), g, np.asarray([r["y"] for r in rows]), z, h
        )

    t = panel("train", train, ("x", "alt"))
    d = panel("development", development, ("x", "alt"))
    base, new, report = (fit_grid if crossed else _fit)(t, d)
    v = panel("verification", verification, ("x",))
    p = panel("protected", protected, ("x",))
    gate = (audit_grid if crossed else _audit)(t, d, v, p, base, new, report)
    reader = new if gate["accepted"] else base
    report.update(
        schema="origami.crossed/1" if crossed else "origami.contextual/1",
        model=e.profile,
        backend=e.backend,
        labels=list(labels),
        decision=gate,
        retained_bytes=reader.size,
        work=work,
        seconds=perf_counter() - start,
    )
    return (CrossedReceiver if crossed else ContextualReceiver)(
        e, reader, report, keys, seen, stop, ids, groups
    )
