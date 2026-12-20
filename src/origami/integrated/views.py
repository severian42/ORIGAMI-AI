"""Per-example response curves. Only query text and documents are passed to retrieval."""

import time
import numpy as np
from .memory import Memory
from .data import render, softmax


def observe(engine, examples, method="full", k=3, views=2, store=None):
    if type(views) != int or not 1 <= views <= 8:
        raise ValueError("Use 1–8 views")
    start = time.perf_counter()
    req = []
    meta = []
    for r in examples:
        n = len(r["choices"])
        if not n:
            raise ValueError("Choice measurements require choices")
        mem = Memory(r["documents"]) if r["documents"] else (store or Memory())
        docs = mem.retrieve(r["prompt"], k, method)
        offsets = np.arange(min(n, views)) * n // min(n, views)
        meta.append((docs, offsets, len(req)))
        req.extend(render(r, docs, i) for i in offsets)
    prep = time.perf_counter() - start
    scores, hidden, work = engine.scores(req)
    results = []
    for r, (docs, offsets, i) in zip(examples, meta):
        n = len(r["choices"])
        aligned = np.stack(
            [np.roll(scores[i + j, :n], shift) for j, shift in enumerate(offsets)]
        )
        p = softmax(aligned)
        h = hidden[i : i + len(offsets)].astype(float)
        h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-10)
        results.append(
            dict(
                id=r["id"],
                group=r["group"],
                skill=r["skill"],
                method=method,
                logits=aligned.tolist(),
                evidence=[x["id"] for x in docs],
                paths=[x["path"] for x in docs],
                drift=float(1 - (h @ h.T).mean()),
                variation=float(np.abs(p - p.mean(0)).sum(1).mean() / 2),
                stable=bool(len(set(p.argmax(1))) == 1),
            )
        )
    work.update(retrieval=prep, total=time.perf_counter() - start)
    return results, work


def readout(trace, rule="mean"):
    z = np.array(trace["logits"])
    if rule == "native":
        return softmax(z[0])
    if rule == "mean":
        return softmax(z.mean(0))
    p = softmax(z)
    if rule == "prob":
        return p.mean(0)
    if rule == "robust":
        q = z - z.mean(1, keepdims=True)
        return softmax(q.mean(0) - 0.5 * q.std(0))
    if rule == "shuffled":
        return softmax(
            np.array(
                [row if j == 0 else np.roll(row, 1) for j, row in enumerate(z)]
            ).mean(0)
        )
    raise ValueError("Unknown pooling rule")
