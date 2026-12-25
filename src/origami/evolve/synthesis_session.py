"""Session-bound compilation and routing. Rejected transformations are discarded."""

from copy import deepcopy
from time import perf_counter
from .synthesis import _Panel, _select, _decide
from .synthesis_capture import capture, vocabulary
from .discovery import _seal
import numpy as np


class SynthesizedReceiver:
    """A scoped, frozen classifier. Use predict only on the same paired task."""

    def __init__(self, engine, reader, report, seen, keys, labels, ids):
        self._engine = engine
        self._reader = reader
        self._seen = frozenset(seen)
        self._keys = frozenset(keys)
        self._labels = tuple(labels)
        self._ids = tuple(ids)
        self._report = deepcopy(report)
        self._stamp = _seal([report, reader.fingerprint(), labels, ids, engine.profile])

    @property
    def report(self):
        return deepcopy(self._report)

    @property
    def accepted(self):
        return self._report["decision"]["accepted"]

    def verify(self):
        """Check session and retained weights, not the truth of caller-supplied labels."""
        self._engine._require("ready")
        if self._stamp != _seal(
            [
                self._report,
                self._reader.fingerprint(),
                self._labels,
                self._ids,
                self._engine.profile,
            ]
        ):
            raise ValueError("Synthesis record changed")
        return True

    def explain(self):
        self.verify()
        r = self._report
        name = r["incumbent"]
        gate = r["decision"]
        v = gate["verification"]
        p = gate["protected"]
        conclusion = (
            f"Use {r['selected']} ({r['recipe'][0]}, {r['recipe'][2]})"
            if gate["accepted"]
            else f"Keep {name} due to {', '.join(gate['reasons'])}"
        )
        return (
            f"{conclusion}. Verification recovered {v['rescued']} and broke {v['broken']} "
            f"of {v['items']} answers. Protected losses {p['broken']} of {p['before']} previously correct."
        )

    def predict(self, rows):
        """Return paired label indices for fresh inputs without scoring against answers."""
        self.verify()
        z, h, work = capture(
            self._engine,
            rows,
            ("x",),
            list(self._ids),
            set(self._keys),
            set(self._seen),
            labeled=False,
        )
        t = perf_counter()
        pred = self._reader.predict(z[:, 0], h[:, 0])
        work["readout_seconds"] = perf_counter() - t
        return dict(
            rows=[
                dict(
                    id=r["id"],
                    indices=y.tolist(),
                    answers=[None if k < 0 else self._labels[k] for k in y],
                )
                for r, y in zip(rows, pred)
            ],
            work=work,
        )


def synthesize(
    engine,
    *,
    train,
    development,
    verification,
    protected,
    labels,
    inverse,
    selective=False,
):
    engine._require("ready")
    if engine._seen:
        raise ValueError("Open a fresh Evolve session")
    from .selective_receiver import _selective

    if type(selective) is not bool:
        raise ValueError("Use a boolean selective switch")
    start = perf_counter()
    ids, inv = vocabulary(engine, labels, inverse)
    keys, seen = set(), set()
    work = {}

    def measure(name, rows, forms):
        cap = 256 if name == "train" else 512
        if not isinstance(rows, (tuple, list)) or not 8 <= len(rows) <= cap:
            raise ValueError(f"Supply 8–{cap} independent {name} pairs")
        z, h, work[name] = capture(engine, rows, forms, ids, keys, seen)
        return _Panel(
            tuple(r["id"] for r in rows), np.asarray([r["y"] for r in rows]), z, h
        )

    t = measure("train", train, ("x", "alt"))
    d = measure("development", development, ("x", "alt"))
    base, proposal, report = (_selective if selective else _select)(t, d, inv)
    v = measure("verification", verification, ("x",))
    p = measure("protected", protected, ("x",))
    decision = _decide(t, d, v, p, base, proposal, report)
    reader = proposal if decision["accepted"] else base
    report.update(
        schema="origami.synthesis/1",
        decision=decision,
        selective=selective,
        model=engine.profile,
        backend=engine.backend,
        labels=list(labels),
        inverse=inv.tolist(),
        retained_bytes=reader.size,
        work=work,
        elapsed=perf_counter() - start,
    )
    return SynthesizedReceiver(engine, reader, report, seen, keys, labels, ids)
