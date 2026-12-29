"""Active learning on alternative expressions of the same verified incident.

The truth is shared. Which endpoint is useful can change with the wording.
"""

from __future__ import annotations
import numpy as np
from .discovery import anchors, coefficients, design, project
from .isolation import Isolation, _dual

# Fixed on the archived development panel before any incoming application review.
PENALTY = 8.0
CLEARANCE = 0.05


class ViewGeometry:
    """Project away old decisions and charge variation of the added response.

    The geometry of unlabeled views is independent of which labels are queried.
    The active fit uses only strict disagreements. Same-side endpoints cannot
    change the sign and one-sided ties offer no opposing answer.
    """

    def __init__(
        self, bank, groups, prior, protected, *, penalty=PENALTY, shuffle=False
    ):
        x, b, d = bank
        if not np.isfinite(penalty) or penalty < 0:
            raise ValueError("Invalid penalty")
        if sum(map(len, groups)) != len(x):
            raise ValueError("Inconsistent groups")
        self.rows = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
        self.prior = prior
        self.initial = coefficients(prior, x.shape[1])
        self.ids = np.flatnonzero(
            (b != 0) & (b + d != 0) & (np.sign(b) != np.sign(b + d))
        )
        self.group = self.rows[self.ids]
        self.units = {
            int(k): np.flatnonzero(self.group == k) for k in np.unique(self.group)
        }
        self.cut = -b[self.ids] / d[self.ids]
        self.orientation = np.sign(d[self.ids])
        self.start = design(x[self.ids]) @ self.initial - self.cut
        self.width = len(self.initial)
        z = project(design(x), protected)
        self.residual = z[self.ids]
        self.dual = self.residual.copy()
        if len(self.ids) and penalty:
            # Regularize *added* changes, with the sign of the actual logit motion.
            # The metric is measured on all support views, never the test panel.
            effects = z * (d / np.hypot(d, 0.5))[:, None]
            indices = self.rows.copy()
            if shuffle:
                positions = np.concatenate([np.arange(len(g)) for g in groups])
                for k in np.unique(positions):
                    mask = positions == k
                    indices[mask] = np.roll(indices[mask], int(k))
            sums = np.zeros((len(groups), z.shape[1]))
            np.add.at(sums, indices, effects)
            c = effects - (sums / np.bincount(indices)[:, None])[indices]
            # Woodbury keeps the solve at support size instead of model width.
            w = c @ c.T
            w.flat[:: len(w) + 1] += 1.0 / penalty
            self.dual -= np.linalg.solve(w, c @ self.residual.T).T @ c
        gram = self.residual @ self.dual.T
        self.gram = 0.5 * (gram + gram.T)

    def solution(self, labels, clearance=CLEARANCE, *, single=False):
        """Return the minimum-movement joint fit for verified outcomes."""
        if not labels:
            return self.prior, dict(constraints=0, energy=0.0, active=0)
        if not 0 < clearance <= 1:
            raise ValueError("Invalid clearance")
        ids = []
        signs = []
        for key, answer in labels.items():
            if answer not in ("yes", "no"):
                raise ValueError("Invalid label")
            positions = self.units[key]
            if single:
                positions = positions[:1]
            ids.extend(positions)
            signs.extend([1.0 if answer == "yes" else -1.0] * len(positions))
        sign = np.asarray(signs) * self.orientation[ids]
        bound = clearance - sign * self.start[ids]
        gram = self.gram[np.ix_(ids, ids)] * np.outer(sign, sign)
        solved = _dual(gram, bound)
        if solved is None:
            return None, dict(reason="unresolved_constraints")
        a, detail = solved
        movement = self.dual[ids].T @ (sign * a)
        theta = self.initial + movement
        slack = sign * (self.start[ids] + self.residual[ids] @ movement) - clearance
        if np.min(slack) < -1e-7 or not np.isfinite(theta).all():
            return None, dict(reason="numerical_conflict")
        if not np.any(a):
            return self.prior, dict(**detail, constraints=len(ids), energy=0.0)
        try:
            policy = Isolation("conditional", float(theta[0]), tuple(theta[1:]))
        except ValueError:
            return None, dict(reason="unstable_update")
        return policy, dict(**detail, constraints=len(ids), energy=float(bound @ a))


class Inquiry:
    """Rank incidents using both hypothetical outcomes without an answer key."""

    def __init__(self, geometry, *, clearance=CLEARANCE):
        self.g = geometry
        self.clearance = clearance
        self.kernel = geometry.gram.copy()
        self.margin = geometry.start.copy()
        self.used = set()
        self.labels = {}
        self.trace = []

    def options(self, mode="transfer"):
        g = self.g
        eligible = np.array([int(k) not in self.used for k in g.group], dtype=bool)
        counts = np.bincount(g.group)
        values = {}
        for k, ids in g.units.items():
            if k in self.used:
                continue
            block = self.kernel[np.ix_(ids, ids)]
            if np.max(np.diag(block)) <= 1e-9:
                continue
            if mode == "random":
                values[k] = 1.0
                continue
            if mode == "uncertainty":
                values[k] = -float(np.min(np.abs(self.margin[ids])))
                continue
            other = eligible & (g.group != k)
            influence = self.kernel[:, ids]
            # Conditional equality fit for query valuation only. A small fixed
            # ridge handles nearly duplicate views. Final fitting uses inequalities.
            operator = np.linalg.solve(block + 1e-6 * np.eye(len(ids)), influence.T).T
            reduction = float(np.sum(operator[eligible] * influence[eligible]))
            if mode == "variance":
                values[k] = reduction
                continue
            if mode != "transfer":
                raise ValueError("Unknown selection rule")
            middle = self.margin - operator @ self.margin[ids]
            swing = (operator @ g.orientation[ids]) * self.clearance

            # How much would the two verdicts separate other *answers*?
            def ramp(m):
                return np.clip(0.5 + g.orientation * m / 0.24, 0.0, 1.0)

            difference = (ramp(middle + swing) - ramp(middle - swing)) * other
            # Average before squaring. Opposing effects on rephrases cancel.
            coherent = np.bincount(g.group, weights=difference) / np.maximum(counts, 1)
            values[k] = float(coherent @ coherent + 0.01 * reduction)
        return values

    def choose(self, mode="transfer", *, rng=None):
        values = self.options(mode)
        if not values:
            return None
        if mode == "random":
            return int(rng.choice(sorted(values)))
        return max(values, key=values.get)

    def observe(self, k, answer):
        if k in self.used or k not in self.g.units:
            raise ValueError("Invalid review index")
        if answer not in ("yes", "no", None):
            raise ValueError("Expected yes, no or None")
        self.used.add(k)
        g = self.g
        ids = g.units[k]
        item = dict(index=k, outcome=answer, disputed=len(ids))
        self.trace.append(item)
        if answer is None:
            return
        self.labels[k] = answer
        signs = g.orientation[ids] * (1.0 if answer == "yes" else -1.0)
        item.update(apply=int((signs > 0).sum()), preserve=int((signs < 0).sum()))
        block = self.kernel[np.ix_(ids, ids)]
        effect = self.kernel[:, ids]
        gain = np.linalg.solve(block + 1e-6 * np.eye(len(ids)), effect.T).T
        self.margin += gain @ (self.clearance * signs - self.margin[ids])
        self.kernel -= gain @ effect.T
        self.kernel = 0.5 * (self.kernel + self.kernel.T)


def geometry(records, w, bank, groups, prior, **kwargs):
    return ViewGeometry(bank, groups, prior, anchors(records, w), **kwargs)


def contact(bank, g, labels, policy):
    """Independently count errors at switchable and unreachable observations."""
    x, b, d = bank
    scores = b + d * policy.strength(x)
    disagreements = unreachable = correct = 0
    for k, a in labels.items():
        mask = g.rows == k
        y = 1 if a == "yes" else -1
        ok = scores * y > 0
        possible = (b * y > 0) | ((b + d) * y > 0)
        disagreements += int(np.sum(mask & ~ok & possible))
        unreachable += int(np.sum(mask & ~possible))
        correct += int(np.sum(mask & ok))
    return dict(
        correct=correct, avoidable_losses=disagreements, unreachable=unreachable
    )
