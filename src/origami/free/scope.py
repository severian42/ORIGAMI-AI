"""Opt-in version disambiguation. A hypothesis can be inspected and reversed."""

import re
from collections import defaultdict, Counter
from .context import PAST, CURRENT, NEG, terms, Planner, Timeline
from .engine import InferenceEngine

# Abstain from collapsing repeated frames when a possible exception requires interpretation.
UNCERTAIN = re.compile(
    r"\b(?:maybe|possibly|proposed|hypothetical|rejected|tentative|would|might|unless|if|cancelled|except)\b",
    re.I,
)


def version_focus(view, question):
    """Require a single strongest repeated statement differing at one non-query token."""
    if bool(PAST.search(question)) == bool(CURRENT.search(question)):
        return None
    q = terms(question)
    signatures = defaultdict(list)
    seen = {}
    for i, x in view.items():
        if x.role in ("assistant", "tool"):
            continue
        toks = re.findall(r"[\w'-]+", x.text.casefold())
        if not 4 <= len(toks) <= 32:
            continue
        shared = terms(x.text) & q
        if len(shared) < 2:
            continue
        seen[i] = shared
        if NEG.search(x.text) or UNCERTAIN.search(x.text):
            continue
        for j, w in enumerate(toks):
            if terms(w) & q:
                continue
            key = tuple(toks[:j] + [None] + toks[j + 1 :])
            signatures[key].append((i, w))
    families = []
    for rows in signatures.values():
        if len(set(w for _, w in rows)) < 2:
            continue
        ids = tuple(i for i, w in rows)
        # No missing fact from an equally or more query-specific source is silently dropped.
        overlap = seen[ids[0]]
        if not all(seen[i] == overlap for i in ids):
            continue
        if any(i not in ids and len(v) >= len(overlap) for i, v in seen.items()):
            continue
        families.append(ids)
    if len(set(families)) != 1:
        return None
    ids = families[0]
    return dict(
        alternatives=list(ids), chosen=ids[0] if PAST.search(question) else ids[-1]
    )


class ScopedEngine(InferenceEngine):
    """Optional recency and historical focus for repeated versioned records."""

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
        encode=None
    ):
        with self._lock:
            params = dict(
                mode=mode, at=at, history=history, budget=budget, k=k, encode=encode
            )
            p = super().plan(question, choices, **params)
            if mode != "auto" or history:
                return p
            view = self.memory.view(at)
            scope = version_focus(view, question)
            if not scope:
                return p
            keep = [i for i, n in view.items() if n.pinned or i == scope["chosen"]]
            sub = Timeline()
            for i in keep:
                sub.add(view[i].text, role=view[i].role, pinned=view[i].pinned)
            e = self._reader
            try:
                mini = Planner(sub).plan(
                    question,
                    choices,
                    mode="full",
                    budget=self._context if budget is None else budget,
                    encode=e.encode if e else encode,
                    kind=e.kind if e else None,
                )
            except ValueError:
                return p
            # Renumber the packed positions only. Preserve immutable source IDs separately.
            mini.update(
                mode="scope",
                scope=scope,
                sources=keep,
                flags=["version_hypothesis"],
                total_spans=p["total_spans"],
                spans=[[keep[i], j] for i, j in mini["spans"]],
                display_to_source=keep,
            )
            return mini
