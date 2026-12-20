"""Receiver-specific source selection and separately costed two-view contrasts."""

from time import perf_counter
import numpy as np
from ..free import InferenceEngine
from ..free.context import pieces, render
from ..studio.data import request
from .gate import select, METHODS


def contrast(a, b):
    """Native filtered logits, broad-context logits. Suppress common offset."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    if (
        x.shape != y.shape
        or x.ndim != 1
        or not 2 <= len(x) <= 8
        or not np.isfinite([x, y]).all()
    ):
        raise ValueError("Invalid views")

    def prob(z):
        p = np.exp(z - z.max())
        return p / p.sum()

    px, py = prob(x), prob(y)
    delta = (x - x.mean()) - (y - y.mean())
    tv = np.linalg.norm(px - py, ord=1) * 0.5
    # Prefer broad evidence if removing sources decreases concentration and the
    # views disagree. This is a diagnostic heuristic, not a confidence estimate.
    alpha = (
        0.5
        * np.tanh(3 * (float(px.max()) - float(py.max())))
        * min(1.0, np.linalg.norm(x - x.mean()) / max(np.linalg.norm(delta), 1e-8))
    )
    return dict(
        total_variation=float(tv),
        weight=float(alpha),
        adaptive=(x + alpha * delta).tolist(),
        fixed=(x + 0.5 * delta).tolist(),
        ensemble=((x + y) / 2).tolist(),
        inverse=(x - alpha * delta).tolist(),
    )


class ReceiverEngine(InferenceEngine):
    """No learned profile. Native embedding reads require the frozen MLX reader."""

    def plan(
        self,
        question,
        choices=(),
        *,
        mode="auto",
        at=None,
        history=False,
        budget=None,
        k=None,
        encode=None,
    ):
        with self._lock:
            if mode == "auto":
                mode = "native" if self._id else "text"
            if mode not in METHODS:
                return super().plan(
                    question,
                    choices,
                    mode="auto" if mode == "legacy" else mode,
                    at=at,
                    history=history,
                    budget=budget,
                    k=k,
                    encode=encode,
                )
            request(question, choices)
            k = self._k if k is None else k
            limit = self._context if budget is None else budget
            if type(k) != int or not 1 <= k <= 128 or type(limit) != int or limit < 1:
                raise ValueError("Invalid evidence or prompt budget")
            e = self._load() if self._id else None
            if e:
                encode = e.encode
            units = "bytes" if encode is None else "tokens"
            if encode is None:
                encode = lambda s: s.encode()
            spans = []
            for i, rec in self.memory.view(at, history=history).items():
                for j, part in enumerate(
                    [rec.text] if rec.pinned else pieces(rec.text)
                ):
                    spans.append((i, j, rec.pinned, rec.role, part))

            def fmt(ids):
                parts = [
                    f"[{spans[a][0]} {spans[a][3]}] " + spans[a][4] for a in sorted(ids)
                ]
                return (
                    render(e.kind, question, choices, parts)
                    if e
                    else "\n".join([*parts, question, *choices])
                )

            pinned = [i for i, t in enumerate(spans) if t[2]]
            if len(encode(fmt(pinned))) > limit:
                raise ValueError("Mandatory records or question exceed budget")
            docs = [r[4] for r in spans]
            if mode == "all" and len(encode(fmt(range(len(spans))))) > limit:
                # Full-context reference uses an explicit lexical fallback, never silent truncation.
                p = super().plan(
                    question,
                    choices,
                    mode="bm25",
                    at=at,
                    history=history,
                    budget=budget,
                    k=k,
                    encode=encode,
                )
                p["flags"].append("full_overflow_bm25")
                return p
            result = select(question, docs, k, mode, engine=e)
            ids = pinned.copy()
            flags = list(result.trace.get("flags", []))
            for i in result.ids:
                if i in ids:
                    continue
                if mode != "all" and len(ids) >= k:
                    break
                if len(encode(fmt(ids + [i]))) <= limit:
                    ids.append(i)
                else:
                    flags.append("span_over_budget")
            trace = result.trace
            if not ids and docs:
                flags.append("no_evidence_fits")
            for row in trace.get("candidates", []):
                if (
                    row["index"] in ids
                    and row["bridge"] is not None
                    and row["bridge"] not in ids
                ):
                    flags.append("partial_path")
            prompt = fmt(ids)
            return dict(
                mode=mode,
                prompt=prompt,
                tokens=len(encode(prompt)),
                units=units,
                total_spans=len(spans),
                spans=[list(spans[i][:2]) for i in sorted(ids)],
                sources=sorted(set(spans[i][0] for i in ids)),
                candidates=[list(x[:2]) for x in spans],
                selection=trace,
                flags=sorted(set(flags)),
                question=question,
            )

    def probe(
        self,
        question,
        choices,
        *,
        mode="native",
        reference="all",
        token_budget=None,
        k=None,
    ):
        """Two deliberate reader calls on one immutable snapshot. Never updates the log."""
        if not choices:
            raise ValueError("Provide answer choices")
        start = perf_counter()
        with self._lock:

            def one(route):
                return self.ask(
                    question,
                    choices,
                    mode=route,
                    token_budget=token_budget,
                    k=k,
                    cache="off",
                    explain=True,
                )

            focused = one(mode)
            broad = one(reference)
            comparison = contrast(focused["scores"], broad["scores"])
            return dict(
                focused=focused,
                reference=broad,
                comparison=comparison,
                answer=choices[int(np.argmax(comparison["adaptive"]))],
                changed=focused["answer"] != broad["answer"],
                calls=2,
                prefill=focused["prefill"] + broad["prefill"],
                seconds=perf_counter() - start,
            )
