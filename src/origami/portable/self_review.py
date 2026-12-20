"""Show the same checkpoint a compact report from its own activation probe."""

from dataclasses import replace
import time
import numpy as np

from .agent import _label_ids


def _review(session, question, result, *, signal="observed"):
    """Ask the frozen receiver to arbitrate a disagreement in both orders.

    The response is restricted to an existing candidate. The masked and reversed
    versions are research controls. No review is needed on agreements.
    """
    if signal not in ("observed", "masked", "reversed"):
        raise ValueError("Invalid feedback condition")
    if result.action != "revise":
        return result
    start = time.perf_counter()
    initial = session.work
    t = result.trace
    draft = t["candidates"].index(result.draft)
    proposal = t["winner"]
    effect = t["effect"][proposal] - t["effect"][draft]
    ids = _label_ids(session)[:2]
    readings = []
    for swap in (False, True):
        a, b = (result.answer, result.draft) if swap else (result.draft, result.answer)
        sign = effect * (-1 if swap else 1) * (-1 if signal == "reversed" else 1)
        clue = (
            "?"
            if signal == "masked" or abs(sign) < 1.0e-6
            else ("B" if sign > 0 else "A")
        )
        prompt = (
            "Recheck the problem. A temporary hidden-state edit changed your answer scores. "
            "The shift is fallible. Choose the correct option from the facts.\n"
            f"Question: {question}\nA. {a}\nB. {b}\n"
            f"Probe layer {t['layer']}, last layer movement {t['drift'][-1]:.3f}. "
            f"Relative shift favored: {clue}\nAnswer:"
        )
        _, z, _ = session._run(session._ids(prompt))
        margin = float(z[ids[1]]) - float(z[ids[0]])
        readings.append(-margin if swap else margin)
    accept = sum(readings) > 1.0e-7
    extra = {k: v - initial[k] for k, v in session.work.items()}
    work = {**result.work, **{k: result.work[k] + v for k, v in extra.items()}}
    work["seconds"] += time.perf_counter() - start
    review = dict(
        signal=signal,
        proposal=result.answer,
        margins=readings,
        accepted=accept,
        relative_shift=effect,
        work=extra,
    )
    return replace(
        result,
        answer=result.answer if accept else result.draft,
        action="revise" if accept else "preserve",
        trace={**t, "review": review},
        work=work,
    )
