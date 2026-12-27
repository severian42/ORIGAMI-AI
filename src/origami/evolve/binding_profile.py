"""Descriptive contrasts for full binding events. No estimator or model access."""

import numpy as np
from .binding import score_bindings


def binding_profile(events, answers):
    """Split answer patterns over layout, assignment and question (each binary).

    Assumes layout two reverses the mention order in layout one. Code the first
    answer as +1, the opposite answer as -1 and everything else as zero.
    The interaction assignment_question is the desired sign. layout_assignment
    corresponds to a first-mentioned preference when the first row names the
    correct actor first. Squared coefficients discard the sign. Inspect both.
    """
    score = score_bindings(events, answers)
    l, a, q = np.indices((2, 2, 2)).reshape(3, 8) * -2 + 1
    basis = dict(
        constant=np.ones(8),
        layout=l,
        assignment=a,
        question=q,
        layout_assignment=l * a,
        layout_question=l * q,
        assignment_question=a * q,
        layout_assignment_question=l * a * q,
    )
    template = np.stack(list(basis.values()))
    values = []
    for i, g in enumerate(events):
        left, right = [r["answer"] for r in g["rows"][:2]]
        values.append(
            [
                1 if x == left else -1 if x == right else 0
                for x in answers[8 * i : 8 * i + 8]
            ]
        )
    v = np.array(values, dtype=float)
    h = v @ template.T / 8
    energy = (h * h).mean(0)
    avg = h.mean(0)
    valid = float((v * v).mean())
    if not np.isclose(energy.sum(), valid) or not np.isclose(
        (valid + avg[6]) / 2, score["exact"] / score["n"]
    ):
        raise ArithmeticError("Binding decomposition mismatch")
    return dict(
        valid=valid,
        energy=dict(zip(basis, energy.tolist())),
        mean=dict(zip(basis, avg.tolist())),
        coefficients=[dict(zip(basis, v)) for v in h.tolist()],
    )
