"""Test whether one proposed change is distinguishable to the reader."""

from copy import copy
from time import perf_counter
from ..free import Timeline
from .engine import ReceiverEngine


def audit_change(
    app,
    question,
    index,
    replacement,
    choices=(),
    *,
    mode="auto",
    budget=None,
    k=None,
    history=False
):
    """Two plans on immutable copies. No decoding, no labels, no cache updates."""
    if not isinstance(app, ReceiverEngine):
        raise TypeError("Expected a ReceiverEngine")
    t = perf_counter()
    with app._lock:
        original = tuple(app.memory)
        if type(index) != int or not 0 <= index < len(original):
            raise ValueError("Invalid source index")
        if original[index].text == replacement:
            raise ValueError("Change the source text")
        if app._id:
            app._load()
        # Share the tokenizer and embedding table, never mutate the live log.
        branch = copy(app)
        plans = []
        encoded = []
        for edited in (False, True):
            branch.memory = Timeline()
            for i, r in enumerate(original):
                branch.remember(
                    replacement if edited and i == index else r.text,
                    role=r.role,
                    pinned=r.pinned,
                    replaces=r.replaces,
                )
            plan = branch.plan(
                question, choices, mode=mode, budget=budget, k=k, history=history
            )
            prompt = plan["prompt"]
            encoded.append(
                tuple(branch._reader.encode(prompt)) if app._id else prompt.encode()
            )
            plans.append(
                dict(
                    sources=plan["sources"],
                    spans=plan["spans"],
                    length=plan["tokens"],
                    flags=plan["flags"],
                    lookups=plan.get("selection", {}).get("lookup_tokens", 0),
                )
            )
        return dict(
            indistinguishable=encoded[0] == encoded[1],
            before=plans[0],
            after=plans[1],
            units=plan["units"],
            seconds=perf_counter() - t,
            plans=2,
            reader_calls=0,
        )
