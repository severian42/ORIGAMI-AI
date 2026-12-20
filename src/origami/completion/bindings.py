"""Optional clause index. Fragments affect routing only. Readers see original passages."""

import re
from .engine import CompletionEngine
from .paths import retrieve
from ..free.context import pieces, render
from ..studio.data import request

_BOUNDARY = re.compile(r"\s*;\s*|\s*,\s*(?:and|while|but|whereas)\s+", re.I)
_NAME = r"[A-Z][\w'-]+"


def fragments(text):
    """Conservative coordination heuristic. Never replace evidence in the reader."""
    if re.search(r"\brespectively\b", text, re.I):
        labels = re.findall(r"\b" + _NAME + r"\b", text)
        if labels and labels[0].lower() in ("the", "both", "in", "for", "at"):
            labels = labels[1:]
        if len(labels) == 4 and len(set(labels)) == 4:
            return [labels[0] + " " + labels[2], labels[1] + " " + labels[3]]
        return [text]
    parts = _BOUNDARY.split(text)
    if 2 <= len(parts) <= 4 and all(
        len(re.findall(r"\b" + _NAME + r"\b", p)) >= 2 for p in parts
    ):
        return parts
    return [text]


class BindingEngine(CompletionEngine):
    """Explicit opt-in. Split multi-relation records for the index only."""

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
        if mode == "auto":
            mode = "bound_inverse"
        if not mode.startswith("bound_"):
            return super().plan(
                question,
                choices,
                mode=mode,
                at=at,
                history=history,
                budget=budget,
                k=k,
                encode=encode,
            )
        route = mode[6:]
        request(question, choices)
        k = self._k if k is None else k
        limit = self._context if budget is None else budget
        if type(k) != int or not 1 <= k <= 128 or type(limit) != int or limit < 1:
            raise ValueError("Invalid plan budget")
        with self._lock:
            view = self.memory.view(at, history=history)
            sources = []
            virtual = []
            orig = []
            for i, record in view.items():
                for j, t in enumerate(
                    [record.text] if record.pinned else pieces(record.text)
                ):
                    for v in fragments(t):
                        virtual.append(v)
                        orig.append(len(sources))
                    sources.append((i, j, record, t))
            e = self._load() if self._id else None
            if e:
                encode = e.encode
            units = "tokens" if encode else "bytes"
            if encode is None:
                encode = lambda x: x.encode()

            def fmt(keep):
                lines = [
                    f"[{sources[i][0]} {sources[i][2].role}] " + sources[i][3]
                    for i in sorted(keep)
                ]
                return (
                    render(e.kind, question, choices, lines)
                    if e
                    else "\n".join([*lines, question, *choices])
                )

            keep = [i for i, x in enumerate(sources) if x[2].pinned]
            if len(encode(fmt(keep))) > limit:
                raise ValueError("Mandatory text exceeds budget")
            ids, trace = retrieve(question, virtual, route, k)
            flags = list(trace["flags"])
            for x in ids:
                i = orig[x]
                if i in keep or len(keep) >= k:
                    continue
                if len(encode(fmt(keep + [i]))) <= limit:
                    keep.append(i)
                else:
                    flags.append("span_over_budget")
            path = [orig[i] for i in trace.get("path", [])]
            if not set(path) <= set(keep):
                flags.append("partial_path")
            if not keep:
                flags.append("no_evidence_fits")
            if trace.get("margin") is not None and trace["margin"] < 1e-8:
                flags.append("tied_paths")
            if len(virtual) > len(sources):
                flags.append("clause_index")
            trace["origin"] = orig
            text = fmt(keep)
            return dict(
                question=question,
                mode=mode,
                prompt=text,
                units=units,
                tokens=len(encode(text)),
                total_spans=len(sources),
                spans=[list(sources[i][:2]) for i in sorted(keep)],
                candidates=[list(x[:2]) for x in sources],
                sources=sorted({sources[i][0] for i in keep}),
                path=[list(sources[i][:2]) for i in path],
                selection=trace,
                flags=sorted(set(flags)),
            )
