"""Measure two signed changes together on a frozen portable receiver."""

from dataclasses import replace
import numpy as np
from .direction import Transform
from .session import Plan, _finite, _key, _score_trial


def choose(
    m, first, second, checks, confirm, protected, layer, step, max_js, min_gain, goal
):
    _finite(step, 1e-5, 0.39)
    _finite(max_js, 0, 1)
    _finite(min_gain, 0, 100)
    if goal not in ("token", "margin"):
        raise ValueError("Choose token or margin")
    layer = m.layers[1] if layer is None else layer
    m._edit(None, 0, layer)
    index = m.layers.index(layer)
    for pairs in (first, second):
        if (
            not isinstance(pairs, (tuple, list))
            or not 1 <= len(pairs) <= 16
            or any(not isinstance(v, (list, tuple)) or len(v) != 2 for v in pairs)
        ):
            raise ValueError("Use 1–16 example pairs per direction")
    probe, seq = m._panel(checks, protected)
    held, post = m._panel(confirm, protected)
    fit = [m._ids(s) for group in (first, second) for pair in group for s in pair]
    fit_keys = {tuple(x) for x in fit}
    panel = seq + post[: len(held)]
    if len(set(map(tuple, panel)) | fit_keys) != len(panel) + len(fit_keys):
        raise ValueError(
            "Keep learning, probe, confirmation and protection prompts disjoint"
        )
    if sum(map(len, fit + panel)) > 16384:
        raise ValueError("Reduce input to at most 16384 tokens")
    before = m.work["prefills"]
    a, b = m.learn(first), m.learn(second)
    va, vb = a.vectors.astype(float), b.vectors.astype(float)
    if abs(va[index] @ vb[index]) > 0.9999:
        raise ValueError(
            "Nearly collinear directions at this layer. Use select instead."
        )

    def combine(i, j):
        if not j:
            return (a if i > 0 else a.reverse()), float(step)
        if not i:
            return (b if j > 0 else b.reverse()), float(step)
        raw = i * va + j * vb
        norm = np.linalg.norm(raw, axis=1)
        if min(norm) < 1e-6:
            raise ValueError("The combination cancels at a measured layer")
        joint = Transform(
            m.profile,
            m.layers,
            m.width,
            (raw / norm[:, None]).astype("<f4").tobytes(),
            a.examples + b.examples,
            0,
            tuple(map(float, norm / 2)),
        )
        return joint, float(step * norm[index])

    signs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    actions = {s: combine(*s) for s in signs}

    def read(edit=None):
        return [m._run(ids, edit)[1] for ids in seq]

    base = read()
    trials = []
    eligible = []
    effects = {}
    for coeff, (relation, strength) in actions.items():
        edit = m._edit(relation, strength, layer)
        t = _score_trial(
            base, read(edit), probe, goal, min_gain, max_js, strength, layer
        )
        trials.append(dict(phase="probe", coefficients=list(coeff), **t))
        effects[coeff] = np.array(t["gains"])
        if t["safe"] and t["useful"]:
            eligible.append((strength, -min(t["gains"]), coeff))
    # Signed factorial contrast in target margins. No local quadratic assumption.
    mixed = (effects[1, 1] - effects[1, -1] - effects[-1, 1] + effects[-1, -1]) / 4
    trials.append(
        dict(phase="interaction", mixed_margin=mixed.tolist(), step=float(step))
    )
    restored = read()
    if not all(np.array_equal(x, y) for x, y in zip(base, restored)):
        m.close()
        raise RuntimeError("Restore check failed, session closed")
    if not eligible:
        blocked = tuple(_key(ids) for ids in seq[len(probe) :])
        return Plan(
            m.profile,
            blocked,
            "preserve",
            None,
            0.0,
            layer,
            "no_accepted_edit",
            tuple(trials),
            m.work["prefills"] - before,
        )
    # No retries, sign changes or strength search on confirmation data.
    _, _, chosen = min(eligible)
    rel, strength = actions[chosen]
    result = m.select(
        rel,
        confirm,
        protected=protected,
        strengths=[strength],
        layer=layer,
        goal=goal,
        min_gain=min_gain,
        max_js=max_js,
    )
    trials.extend(
        dict(phase="confirm", coefficients=list(chosen), **t) for t in result.trials
    )
    return replace(
        result,
        trials=tuple(trials),
        reads=m.work["prefills"] - before,
        reason="confirmed" if result.action == "intervene" else "confirmation_failed",
    )
