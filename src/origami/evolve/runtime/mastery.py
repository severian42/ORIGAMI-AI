"""Operational checks on opposing decisions. A panel is supplied by the task owner."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from fractions import Fraction
import numpy as np

from ...learning.trainer import normalize
from ..verification import equivalent
from ..job import _key

# A suite consists of six ordered pairs. The final two pairs form a 2 x 2
# intervention: exchange the contents, then change which record is authoritative.
VIEWS = ("anchor", "wording", "irrelevant", "obsolete", "select_left", "select_right")


def _fraction(x):
    if type(x) not in (int, float) or not 0 < x <= 1:
        raise ValueError("Invalid mastery threshold")


def _check(rows, kind):
    if (
        not isinstance(rows, (list, tuple))
        or not rows
        or len(rows) > 8192
        or len(rows) % 12
    ):
        raise ValueError("Mastery needs six opposing pairs per family")
    if any(
        not isinstance(r, dict)
        or not all(
            isinstance(r.get(k), str) and 0 < len(r[k].strip()) <= 32768
            for k in ("prompt", "answer", "group")
        )
        for r in rows
    ):
        raise ValueError("Each view needs a nonempty group, prompt and answer")
    for start in range(0, len(rows), 12):
        family = rows[start : start + 12]
        first, second = family[0]["answer"], family[1]["answer"]
        if equivalent(kind, first, second):
            raise ValueError("Expected two distinct answers")
        for j, r in enumerate(family):
            expected = (first, second)[(j % 2) ^ int(j >= 10)]
            if not equivalent(kind, expected, r["answer"]):
                raise ValueError(
                    f"Group {r['group'][:80]!r}: Keep answer orientation for five pairs and invert the final selector"
                )
        if any(family[i]["group"] != family[i + 1]["group"] for i in range(0, 12, 2)):
            raise ValueError("Expected adjacent paired groups")
    if len({normalize(r["group"]) for r in rows}) != len(rows) // 2 or len(
        {normalize(r["prompt"]) for r in rows}
    ) != len(rows):
        raise ValueError("Reuse across mastery views")


@dataclass(frozen=True)
class RelationalMasteryGate:
    """Freeze a minimum fraction of whole families before learning.

    The contract concerns exact binary decisions, not free-form generation.
    Each dependent skill must name an earlier skill in its course. Its
    composition panel is scored on standalone prompts without teacher answers.
    The foundation has no prior dependency and cannot establish transfer.
    """

    minimum: float = 1.0

    def __post_init__(self):
        _fraction(self.minimum)

    def contract(self):
        return {"schema": "origami.mastery/2", "minimum": self.minimum}

    @staticmethod
    def family(
        group,
        *,
        answers,
        anchor,
        wording,
        irrelevant,
        obsolete,
        select_left,
        select_right,
    ):
        """Build twelve test rows from two labels and six pairs of prompts.

        Supply the same content order for both selectors. Only the source of
        authority changes. The final two reference labels are reversed here.
        """
        pairs = (anchor, wording, irrelevant, obsolete, select_left, select_right)
        if (
            not isinstance(group, str)
            or not group.strip()
            or any(
                not isinstance(x, (list, tuple)) or len(x) != 2
                for x in (answers, *pairs)
            )
        ):
            raise ValueError("Use one ID, two labels and six paired prompts")
        rows = [
            dict(
                group=f"{group}-{name}", prompt=prompt, answer=answers[j ^ int(i == 5)]
            )
            for i, (name, pair) in enumerate(zip(VIEWS, pairs, strict=True))
            for j, prompt in enumerate(pair)
        ]
        _check(rows, "exact")
        return rows

    def validate(self, course, *, adaptive=False):
        prior = set()
        for skill in course.spec["skills"]:
            if skill["verifier"] != "exact":
                raise ValueError("Use exact binary output labels for mastery")
            parents = skill.get("depends", [])
            if prior and (len(parents) != 1 or parents[0] not in prior):
                raise ValueError(
                    "Name a single earlier skill for the composition check"
                )
            if not prior and parents:
                raise ValueError("Foundation cannot depend on a later skill")
            for role in ("test", "dev") if adaptive else ("test",):
                try:
                    _check(skill[role], skill["verifier"])
                except ValueError as exc:
                    raise ValueError(f"{skill['name']} {role}: {exc}") from exc
            if adaptive:
                if len(skill["teach"]) % 12:
                    raise ValueError(
                        f"{skill['name']} teach: Adaptive rehearsal expects six teach pairs per family"
                    )
                for i in range(0, len(skill["teach"]), 12):
                    block = skill["teach"][i : i + 12]
                    labels = {r["answer"].strip() for r in block}
                    if len(labels) != 2 or any(
                        {a["answer"].strip(), b["answer"].strip()} != labels
                        or a["group"] != b["group"]
                        for a, b in zip(block[::2], block[1::2], strict=True)
                    ):
                        raise ValueError(
                            f"{skill['name']} teach group {block[0]['group'][:80]!r}: Supply six adjacent, opposing teach pairs in view order"
                        )
            prior.add(skill["name"])

    def evaluate(self, rows, outputs):
        """Require semantic correctness in both directions, not just a change."""
        _check(rows, "exact")
        if (
            not isinstance(outputs, (list, tuple))
            or len(rows) != len(outputs)
            or any(y is not None and not isinstance(y, str) for y in outputs)
        ):
            raise ValueError("One decision per prompt is required")
        groups = []
        for i in range(0, len(rows), 12):
            batch = rows[i : i + 12]
            y = outputs[i : i + 12]
            correct = [
                equivalent("exact", q["answer"], z)
                for q, z in zip(batch, y, strict=True)
            ]
            paired = [all(correct[j : j + 2]) for j in range(0, 12, 2)]
            # Measure reversal independently of simple view-level accuracy.
            changes = [
                all(z is not None for z in y[j : j + 2])
                and not equivalent("exact", y[j], y[j + 1])
                for j in range(0, 12, 2)
            ]
            groups.append(
                dict(
                    group=batch[0]["group"],
                    wording=paired[0] and paired[1],
                    reversal=paired[0] and changes[0],
                    irrelevant=paired[0]
                    and paired[2]
                    and paired[3]
                    and paired[4]
                    and paired[5],
                    composition=paired[4] and paired[5],
                    collapsed=sum(not a for a in changes),
                    view_pairs=paired,
                    complete=all(paired),
                )
            )
        summary = {
            k: sum(g[k] for g in groups)
            for k in ("wording", "reversal", "irrelevant", "composition", "complete")
        }
        needed = ceil(Fraction(str(self.minimum)) * len(groups))
        return dict(
            families=groups,
            counts=summary,
            required=needed,
            passed=summary["complete"] >= needed,
        )


def gate_reasons(gate, skill, candidate, missing, *, legacy=False):
    report = gate.evaluate(skill["test"], candidate["outputs"])
    if legacy:
        # Historical decisions remain auditable under the original float contract.
        report["required"] = ceil(gate.minimum * len(report["families"]))
        report["passed"] = report["counts"]["complete"] >= report["required"]
    report["parent"] = next(iter(skill.get("depends", [])), None)
    report["prerequisite_available"] = not missing
    reasons = []
    if not report["passed"]:
        reasons.append("incomplete mastery families")
    return report, reasons


def replay_guard(root, net, active, entries, course):
    """Require exact replay of previously served qualification answers."""
    from . import ledger

    current = {s["name"]: s for s in course.spec["skills"]}
    checks = {}
    for name, key in active.items():
        event = entries[key]
        skill = current.get(name)
        if skill is None or event["run"] != _key([course.fingerprint, course.versions]):
            raise ValueError("Mastery requires one fixed course per directory")
        prompts = [r["prompt"] for r in skill["test"]]
        now = ledger.predict(root, net, event, prompts)
        if now != event["candidate"]["outputs"]:
            raise RuntimeError("Earlier skill changed during mastery replay: " + name)
        checks[name] = dict(revision=key, outputs=_key(now), count=len(now))
    return checks


def choose_rehearsal(past):
    """Select one extra transformation to emphasize using only past development errors.

    Aggregate per-family misses with equal task weight. Preserve uniformly
    represented controls at a cold start or when all views are tied.
    """
    if not past:
        return None
    scores = []
    for event in past:
        flags = event["training"]["dev"]["flags"]
        scores.append(
            1 - np.asarray(flags, dtype=float).reshape(-1, 6, 2).mean(axis=(0, 2))
        )
    rates = np.mean(scores, axis=0)
    if np.ptp(rates) < 1e-12:
        return None
    return int(np.argmax(rates))


def rehearsal_weights(training, view):
    """Increase one view's sampling mass at the same number of updates."""
    if view is None:
        return None
    return [3 if i % 6 == view else 1 for i in range(len(training["teach"]) // 2)]


def verify_replay(e, earlier, course, run):
    expected = {}
    for key, event in earlier.items():
        if event["run"] != run or not event["approved"]:
            continue
        expected[event["skill"]] = dict(
            revision=key,
            outputs=_key(event["candidate"]["outputs"]),
            count=event["candidate"]["n"],
        )
    if e.get("replay") != expected:
        raise ValueError("Invalid mastery replay")
    parents = next(
        s.get("depends", []) for s in course.spec["skills"] if s["name"] == e["skill"]
    )
    if e.get("depends") != {
        key: expected[key]["revision"] for key in parents if key in expected
    }:
        raise ValueError("Invalid prerequisite revision")
