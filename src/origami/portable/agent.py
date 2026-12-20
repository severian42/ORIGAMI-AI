"""Request-local, frozen self-audit. No answer keys, tools or persistent updates."""

from dataclasses import dataclass
import re, time
import numpy as np
from .direction import unit


@dataclass(frozen=True)
class Reflection:
    answer: str
    draft: str
    action: str
    trace: dict
    work: dict


def _contrast(states, empty):
    """Reduce no-question variation with ridge regression in the tangent plane."""
    task, prior = (unit(x) for x in (states, empty))
    d = task[0] - task.mean(0)
    # Tangent at the actual state. Preserve length to first order.
    h = task[0]

    def tangent(x):
        return x - (x * h).sum(-1, keepdims=True) * h

    d = tangent(d)
    nuisance = tangent(prior - prior.mean(0))
    # Small regularized projection, one Gram solve per depth.
    directions = []
    for v, rows in zip(d, nuisance.transpose(1, 0, 2)):
        gram = rows @ rows.T
        ridge = max(1e-9, float(np.trace(gram)) * 0.02)
        directions.append(
            v - rows.T @ np.linalg.solve(gram + ridge * np.eye(len(rows)), rows @ v)
        )
    residual = np.asarray(directions)
    mag = np.linalg.norm(residual, axis=-1)
    retained = mag / np.maximum(np.linalg.norm(d, axis=-1), 1e-8)
    # Prefer later sites when they retain similar independent signal.
    merit = retained * np.minimum(1, mag / 0.025) * np.linspace(0.55, 1, len(d))
    idx = int(np.argmax(merit))
    return idx, unit(residual[idx]), unit(d[idx]), mag, retained


def _prompt(q, opts, alternate=False):
    lines = "\n".join(f"{chr(65+i)}. {x}" for i, x in enumerate(opts))
    if alternate:
        return f"Choices:\n{lines}\nQuestion: {q}\nAnswer:"
    return f"Question: {q}\nChoices:\n{lines}\nAnswer:"


def _label_ids(m):
    # Check the token boundary in situ, including tokenizers with a BOS.
    b = m._backend
    pre = b.encode("Answer:")
    for space in (" ", ""):
        seq = [b.encode("Answer:" + space + c) for c in "ABCD"]
        if all(t[:-1] == pre for t in seq) and len({t[-1] for t in seq}) == 4:
            return [t[-1] for t in seq]
    raise ValueError("Need four distinct single-token labels")


def _propose(m, q):
    answers = []
    for template in (
        "Give a short answer.\nQuestion: {}\nAnswer:",
        "Check the facts and give only the final answer.\nProblem: {}\nFinal answer:",
    ):
        ids = m._ids(template.format(q), 12)
        _, _, tokens = m._run(ids, steps=12)
        text = m._backend.decode(tokens).strip()
        answers.append(text.splitlines()[0].strip() if text else "")
    return answers


def _center(x):
    return x - x.mean(axis=-1, keepdims=True)


def _choice(scores):
    return int(np.argmax(scores))


def _decision(scores, effect):
    # A response to the intervention is a bounded vote, never a correctness oracle.
    delta = np.asarray(effect)
    update = 0.4 * delta / max(1.0, float(np.ptp(delta)))
    final = scores + update
    return final


def _reflect(m, question, choices, *, compare=False):
    if (
        type(compare) != bool
        or not isinstance(question, str)
        or not question.strip()
        or len(question) > 4096
    ):
        raise ValueError(
            "Supply a nonempty question up to 4096 characters and a boolean compare"
        )
    start = time.perf_counter()
    before = m.work

    def finish(answer, draft, action, trace):
        work = {k: v - before[k] for k, v in m.work.items()}
        work["seconds"] = time.perf_counter() - start
        return Reflection(answer, draft, action, trace, work)

    proposed = choices is None
    if proposed:
        choices = _propose(m, question)
        if (
            not all(choices)
            or choices[0].strip(". ").casefold() == choices[1].strip(". ").casefold()
            or any(len(v) > 512 for v in choices)
        ):
            text = choices[0] if all(choices) and max(map(len, choices)) <= 512 else ""
            return finish(
                text,
                choices[0],
                "preserve" if text else "abstain",
                dict(candidates=choices, reason="no_distinct_pair", edited=False),
            )
    if (
        not isinstance(choices, (list, tuple))
        or not 2 <= len(choices) <= 4
        or not all(
            isinstance(v, str)
            and v.strip()
            and len(v) <= 512
            and "\n" not in v
            and "\r" not in v
            for v in choices
        )
        or len({v.strip().casefold() for v in choices}) != len(choices)
    ):
        raise ValueError("Supply 2–4 distinct single-line answers up to 512 characters")
    opts = list(choices)
    k = len(opts)
    ids = _label_ids(m)[:k]
    orders = [np.roll(np.arange(k), -i) for i in range(k)]

    def build(q, order, alt=False):
        return m._ids(_prompt(q, [opts[j] for j in order], alt))

    views = [build(question, r) for r in orders]
    empty = [build("...", r) for r in orders]

    def read(tokens, edit=None):
        h, z, _ = m._run(tokens, edit=edit, measure=True, positions=[-1], receiver=True)
        return (
            np.stack([h[i][0] for i in (*m.layers, m._backend.depth)]).astype(float),
            z[ids].astype(float),
            z,
        )

    def observe(seq):
        captured = [read(v) for v in seq]
        scores = np.stack([np.roll(s, i) for i, (_, s, _) in enumerate(captured)])
        return np.stack([h for h, _, _ in captured]), _center(scores), captured[0][2]

    states, z, original = observe(views)
    controls, null, _ = observe(empty)
    base = _choice(z[0])
    balanced = z.mean(0)
    calibrated = balanced - 0.35 * null.mean(0)
    idx, d, raw, mag, retained = _contrast(states[:, :-1], controls[:, :-1])
    layer = m.layers[idx]
    gain = min(0.16, 1.5 * float(mag[idx]))
    trace = dict(
        candidates=opts,
        proposed=proposed,
        base=base,
        depths=list(m.layers),
        receiver_depth=m._backend.depth,
        layer=layer,
        profile=mag.tolist(),
        retained=retained.tolist(),
        strength=gain,
        scores=z.tolist(),
        null_scores=null.tolist(),
        balanced=balanced.tolist(),
        calibrated=calibrated.tolist(),
    )

    def steer(vec):
        post, s, _ = read(views[0], (layer, (gain * vec).astype(np.float32)))
        return (
            _center(s) - z[0],
            np.linalg.norm(unit(post) - unit(states[0]), axis=1).tolist(),
        )

    if gain > 1.0e-6:
        shift, drift = steer(d)
    else:
        shift, drift = np.zeros(k), [0.0] * (1 + len(m.layers))
    restored = np.array_equal(original, m._run(views[0])[1])
    if not restored:
        raise ArithmeticError(
            "Unedited logits changed on replay. Discard this request."
        )
    post = _decision(calibrated, shift)
    winner = _choice(post)
    trace.update(
        edited=gain > 1.0e-6,
        effect=shift.tolist(),
        drift=drift,
        restored=restored,
        edited_choice=_choice(z[0] + shift),
        final_scores=post.tolist(),
        winner=winner,
    )
    trace["primary_seconds"] = time.perf_counter() - start
    trace["primary_work"] = {k: v - before[k] for k, v in m.work.items()}
    if compare:
        # Independent comparisons excluded from the normal execution path.
        def ablate(v):
            effect, _ = steer(v)
            return dict(
                effect=effect.tolist(), winner=_choice(_decision(calibrated, effect))
            )

        trace["unfiltered"] = ablate(raw)
        trace["shuffled"] = ablate(np.roll(d, len(d) // 3))
        if not np.array_equal(original, m._run(views[0])[1]):
            raise ArithmeticError("Control failed restoration")
        retry = []
        for i in (0, 1):
            seq = build(question, orders[i], True)
            _, s, _ = read(seq)
            retry.append((np.roll(_center(s), i).tolist(), len(seq)))
        trace["retry"] = retry
        trace["original_length"] = len(views[0])
    draft = opts[0] if proposed else opts[base]
    if np.ptp(post) < 1.0e-7 or np.sort(post)[-1] - np.sort(post)[-2] < 1.0e-7:
        return finish("", draft, "abstain", trace)
    return finish(
        opts[winner], draft, "preserve" if opts[winner] == draft else "revise", trace
    )
