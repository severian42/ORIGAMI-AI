"""Training-free binary choice binding. No changes to checkpoint or timeline."""

from time import perf_counter
import numpy as np
from ..receiver import ReceiverEngine
from ..free.readout import batch
from .core import views, graph

# Shared, frozen development choices. No fitting on deployment or evaluation inputs.
CONFIG = {
    "vote": ("inverse", 4.0),
    "pointer": ("inverse", 2.0),
    "bridge": ("distinct", 1.0),
    "exchange": ("inverse", 4.0),
}


def prepare(e, question, documents, choices, method="bridge", limit=384):
    if method not in CONFIG:
        raise ValueError("Unknown binding route")
    if type(limit) != int or limit < 1:
        raise ValueError("Expected a positive token budget")
    probes, a, used = views(e.kind, question, documents, choices, method)
    seq = [e.encode(x) for x, _ in probes]
    if max(map(len, seq)) > limit:
        raise ValueError(
            "Every fact must fit. Shorten the record set or raise the budget."
        )
    g, w = CONFIG[method]
    value = graph(question, documents, choices, g)
    return seq, dict(
        signs=[s for _, s in probes],
        anchors=a,
        used=used,
        method=method,
        graph=g,
        vote=value,
        weight=w,
    )


def combine(logits, info):
    z = np.asarray(logits, dtype=float)
    if z.shape != (4, 2) or not np.isfinite(z).all():
        raise ValueError("Expected four finite two-choice readings")
    d = (z[:, 0] - z[:, 1]) * np.asarray(info["signs"])
    residual = float(d.mean())
    adjustment = info["weight"] * info["vote"]
    margin = residual + adjustment
    return dict(
        index=int(margin < 0),
        margin=margin,
        neural=residual,
        adjustment=adjustment,
        aligned=d.tolist(),
        tie=margin == 0,
        conflict=bool(residual * adjustment < 0),
        views_agree=bool(min(d) > 0 or max(d) < 0),
    )


class AutonomousBinder(ReceiverEngine):
    """Explicit bind() keeps every candidate in each view. ask() stays the legacy reader."""

    def bind(
        self,
        question,
        choices,
        *,
        method="bridge",
        at=None,
        history=False,
        token_budget=None,
        explain=False,
        abstain=False
    ):
        t = perf_counter()
        with self._lock:
            records = self.memory.view(at, history=history)
            docs = [r.text for r in records.values()]
            limit = self._context if token_budget is None else token_budget
            if type(limit) != int or limit < 1 or limit > self._context:
                raise ValueError("Invalid budget")
            e = self._load()
            if e.adapter is not None:
                raise ValueError("Requires a frozen base reader")
            seq, info = prepare(e, question, docs, choices, method, limit)
            width = max(map(len, seq))
            batches = max(1, min(4, 4096 // width))
            z = np.vstack(
                [
                    batch(e, seq[i : i + batches], width)[0][:, :2]
                    for i in range(0, 4, batches)
                ]
            )
            decision = combine(z, info)
            skip = abstain and (decision["tie"] or decision["conflict"])
            out = dict(
                answer=None if skip else choices[decision["index"]],
                method=method,
                used=info["used"],
                sources=list(records),
                views=4,
                model_batches=(4 + batches - 1) // batches,
                generated=0,
                tokens=sum(map(len, seq)),
                padded=4 * width,
                seconds=perf_counter() - t,
                abstained=bool(skip),
                conflict=decision["conflict"],
                tie=decision["tie"],
            )
            if explain:
                out.update(trace=info, decision=decision, logits=z.tolist())
            return out
