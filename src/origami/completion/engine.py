"""Evidence plans for a training-free, bounded, single-reader session."""

from ..receiver import ReceiverEngine
from ..free.context import pieces, render
from ..studio.data import request
from .paths import MODES, retrieve


class CompletionEngine(ReceiverEngine):
    """Preserve original record order and disclose the dependency order separately."""

    def __init__(self, model=None, *, k=3, **kwargs):
        super().__init__(model, k=k, **kwargs)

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
            mode = "inverse"
        if mode not in MODES:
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
        request(question, choices)
        k = self._k if k is None else k
        limit = self._context if budget is None else budget
        if type(k) != int or not 1 <= k <= 128 or type(limit) != int or limit < 1:
            raise ValueError("Invalid plan budget")
        with self._lock:
            e = self._load() if self._id else None
            if e:
                encode = e.encode
            units = "tokens" if encode else "bytes"
            if encode is None:
                encode = lambda text: text.encode()
            chunks = [
                (i, j, r.role, t, r.pinned)
                for i, r in self.memory.view(at, history=history).items()
                for j, t in enumerate([r.text] if r.pinned else pieces(r.text))
            ]

            def prompt(index):
                lines = [
                    f"[{chunks[x][0]} {chunks[x][2]}] " + chunks[x][3]
                    for x in sorted(index)
                ]
                return (
                    render(e.kind, question, choices, lines)
                    if e
                    else "\n".join([*lines, question, *choices])
                )

            keep = [i for i, r in enumerate(chunks) if r[4]]
            if len(encode(prompt(keep))) > limit:
                raise ValueError("Mandatory text exceeds budget")
            ids, trace = retrieve(question, [r[3] for r in chunks], mode, k)
            flags = list(trace["flags"])
            for i in ids:
                if i in keep or len(keep) >= k:
                    continue
                if len(encode(prompt(keep + [i]))) <= limit:
                    keep.append(i)
                else:
                    flags.append("span_over_budget")
            path = trace.get("path", [])
            if not set(path) <= set(keep):
                flags.append("partial_path")
            if not keep:
                flags.append("no_evidence_fits")
            if trace.get("margin") is not None and trace["margin"] < 1e-8:
                flags.append("tied_paths")
            text = prompt(keep)
            return dict(
                question=question,
                mode=mode,
                prompt=text,
                units=units,
                tokens=len(encode(text)),
                total_spans=len(chunks),
                spans=[list(chunks[i][:2]) for i in sorted(keep)],
                candidates=[list(r[:2]) for r in chunks],
                sources=sorted({chunks[i][0] for i in keep}),
                path=[list(chunks[i][:2]) for i in path],
                selection=trace,
                flags=sorted(set(flags)),
            )
