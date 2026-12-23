"""Bounded binary intervention search with an independent confirmation panel."""

from dataclasses import dataclass, field
import numpy as np
from .session import _key, _divergence, _finite
from .direction import Transform


def _choices(choices):
    if (
        not isinstance(choices, (list, tuple))
        or len(choices) != 2
        or not all(isinstance(s, str) and s.strip() for s in choices)
        or choices[0] == choices[1]
    ):
        raise ValueError(
            "Supply two different single-token completions, including any leading space"
        )
    return tuple(choices)


def _encode(m, prompt, choices):
    ids = m._ids(prompt, 1)
    indices = []
    for word in choices:
        full = m._ids(prompt + word)
        if full[:-1] != ids:
            raise ValueError(
                f"{word!r} must add exactly one token without changing the prompt. Try a leading space or use ' A' and ' B'."
            )
        indices.append(full[-1])
    if len(set(indices)) != len(indices):
        raise ValueError("Multiple choices encode to the same token")
    return ids, indices


def _scores(m, z, indices, choices):
    z = np.asarray(z, dtype=float)
    top = int(z.argmax())
    p = np.exp(z - z[top])
    p /= p.sum()
    logits = z[indices]
    order = np.argsort(-logits, kind="stable")
    margin = (
        float(logits[0] - logits[1])
        if len(indices) == 2
        else float(logits[order[0]] - logits[order[1]])
    )
    conditional = np.exp(logits - logits.max())
    conditional /= conditional.sum()
    return dict(
        top=m._backend.decode([top]),
        top_id=top,
        top_probability=float(p[top]),
        margin=margin,
        choice=None if margin == 0 else choices[order[0]],
        candidates=[
            dict(
                token=s,
                id=i,
                logit=float(z[i]),
                probability=float(p[i]),
                conditional=float(v),
            )
            for s, i, v in zip(choices, indices, conditional)
        ],
    )


def score_choices(m, prompt, choices):
    if (
        not isinstance(choices, (tuple, list))
        or not 2 <= len(choices) <= 8
        or not all(isinstance(c, str) and c.strip() for c in choices)
        or len(set(choices)) != len(choices)
    ):
        raise ValueError("Supply 2–8 different single-token completions")
    choices = tuple(choices)
    ids, indices = _encode(m, prompt, choices)
    return _scores(m, m._run(ids)[1], indices, choices)


def _verify(m, a, b, kind):
    if not all(np.array_equal(x, y) for x, y in zip(a, b)):
        m.close()
        raise RuntimeError(f"{kind} check failed, session closed")


def _serve(scores, min_margin, min_mass):
    if scores["choice"] is None or abs(scores["margin"]) < min_margin:
        return None, "low_margin"
    if sum(c["probability"] for c in scores["candidates"]) < min_mass:
        return None, "low_mass"
    return scores["choice"], None


def _counts(rows, key):
    correct = sum(r[key] == r["expected"] for r in rows)
    review = sum(r[key] is None for r in rows)
    return dict(
        correct=correct,
        wrong=len(rows) - review - correct,
        review=review,
        total=len(rows),
        coverage=1 - review / len(rows),
    )


def _comparison(rows):
    return dict(
        original=_counts(rows, "original"),
        guided=_counts(rows, "guided"),
        gained=sum(r["original"] != r["expected"] == r["guided"] for r in rows),
        lost=sum(r["original"] == r["expected"] != r["guided"] for r in rows),
        lost_to_review=sum(
            r["original"] == r["expected"] and r["guided"] is None for r in rows
        ),
        new_errors=sum(
            r["original"] in (None, r["expected"])
            and r["guided"] not in (None, r["expected"])
            for r in rows
        ),
    )


def _batch(m, rows, choices, excluded):
    if not isinstance(rows, (tuple, list)) or not 1 <= len(rows) <= 64:
        raise ValueError("Use 1–64 labeled evaluation cases")
    seen = set(excluded)
    tokens = 0
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 2 or row[1] not in choices:
            raise ValueError("Each evaluation case needs a prompt and one exact choice")
        ids, _ = _encode(m, row[0], choices)
        key = _key(ids)
        if key in seen:
            raise ValueError(
                "Use fresh, distinct evaluation prompts after tokenization"
            )
        seen.add(key)
        tokens += len(ids)
    if tokens > 16384:
        raise ValueError("Use at most 16384 evaluation prompt tokens")


@dataclass(frozen=True)
class Calibration:
    """Session-bound binary decision. A report alone cannot authorize an edit."""

    action: str
    reason: str
    choices: tuple[str, str]
    layer: int | None
    strength: float
    report: dict = field(repr=False)
    _model: object = field(repr=False)
    _relation: Transform | None = field(repr=False)
    _blocked: frozenset = field(repr=False)

    min_margin: float
    min_mass: float
    _cutoff: float = field(repr=False)
    _seen: frozenset = field(repr=False)

    def evaluate(self, cases, *, allow_edit=False):
        """Compare a fresh labeled batch to the original and a frozen forced cutoff.

        Each case is a (prompt, expected choice) pair. Only opt in for a batch
        entirely within scope. Labels never enter model inputs or the search.
        """
        m = self._model
        with m._lock:
            if m._backend is None:
                raise RuntimeError("Session is closed")
            _batch(m, cases, self.choices, self._seen)
            before = m.work
            rows = []
            for text, expected in cases:
                d = self.predict(text, allow_edit=allow_edit)
                base = d["baseline"]
                original, reason = _serve(base, self.min_margin, self.min_mass)
                rows.append(
                    dict(
                        expected=expected,
                        original=original,
                        original_review=reason,
                        guided=d["answer"],
                        threshold=self.choices[
                            0 if base["margin"] > self._cutoff else 1
                        ],
                        decision=d,
                    )
                )
            policies = ("original", "threshold", "guided")
            by_label = []
            for label in self.choices:
                group = [r for r in rows if r["expected"] == label]
                if group:
                    by_label.append(
                        dict(expected=label, **{k: _counts(group, k) for k in policies})
                    )
            return dict(
                by_label=by_label,
                constant={
                    k: len(rows) > 1 and len({r[k] for r in rows}) == 1
                    for k in policies
                },
                **_comparison(rows),
                threshold=_counts(rows, "threshold"),
                cutoff=self._cutoff,
                rows=rows,
                work={k: v - before[k] for k, v in m.work.items()},
            )

    def predict(self, prompt, *, allow_edit=False, min_margin=None, min_mass=None):
        """Only opt in on an in-scope prompt. Thresholds return review, never a forced guess."""
        min_margin = self.min_margin if min_margin is None else min_margin
        min_mass = self.min_mass if min_mass is None else min_mass
        _finite(min_margin, 0, 1e6)
        _finite(min_mass, 0, 1)
        if type(allow_edit) is not bool:
            raise ValueError("Use a Boolean allow_edit")
        m = self._model
        with m._lock:
            if m._backend is None:
                raise RuntimeError("Session is closed")
            ids, indices = _encode(m, prompt, self.choices)
            blocked = _key(ids) in self._blocked
            use = allow_edit and not blocked and self.action == "intervene"
            before = m._run(ids)[1]
            base = _scores(m, before, indices, self.choices)
            current = base
            action = "preserve"
            reason = (
                "protected"
                if blocked
                else ("outside_scope" if not allow_edit else self.reason)
            )
            if use:
                edit = m._edit(self._relation, self.strength, self.layer)
                try:
                    z = m._run(ids, edit)[1]
                    repeat = m._run(ids, edit)[1]
                    after = m._run(ids)[1]
                    _verify(m, [before], [after], "Restore")
                    _verify(m, [z], [repeat], "Repeat")
                except Exception:
                    m.close()
                    raise
                current = _scores(m, z, indices, self.choices)
                action = "intervene"
            answer, review = _serve(current, min_margin, min_mass)
            if review:
                action, reason = "review", review
            return dict(
                action=action,
                reason=reason,
                answer=answer,
                baseline=base,
                scores=current,
                edited=use,
                reads=4 if use else 1,
                restored=True if use else None,
                repeatable=True if use else None,
            )


def _panel(m, rows, choices, name):
    if not isinstance(rows, (list, tuple)) or not 2 <= len(rows) <= 8:
        raise ValueError(f"Use 2–8 labeled prompts for {name}")
    result = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 2 or row[1] not in choices:
            raise ValueError(
                f"Each {name} row needs a prompt and one exact choice, including leading spaces"
            )
        result.append((*_encode(m, row[0], choices), row[1]))
    if len({y for _, _, y in result}) < 2:
        raise ValueError(f"Include both expected answers in {name}")
    return result


def _stats(m, panel, choices, base, edited, max_js, min_margin, min_mass):
    rows = []
    for (ids, indices, gold), a, b in zip(panel, base, edited):
        before = _scores(m, a, indices, choices)
        after = _scores(m, b, indices, choices)
        a1, why1 = _serve(before, min_margin, min_mass)
        a2, why2 = _serve(after, min_margin, min_mass)
        rows.append(
            dict(
                original=a1,
                guided=a2,
                original_review=why1,
                guided_review=why2,
                expected=gold,
                baseline=before,
                edited=after,
                fixed=before["choice"] != gold and after["choice"] == gold,
                broken=before["choice"] == gold and after["choice"] != gold,
            )
        )
    guards = [
        dict(
            before=m._backend.decode([int(a.argmax())]),
            after=m._backend.decode([int(b.argmax())]),
            flipped=bool(a.argmax() != b.argmax()),
            js_bits=_divergence(a, b),
        )
        for a, b in zip(base[len(panel) :], edited[len(panel) :])
    ]
    fixed = sum(r["fixed"] for r in rows)
    broken = sum(r["broken"] for r in rows)
    safe = all(not g["flipped"] and g["js_bits"] <= max_js for g in guards)
    serving = _comparison(rows)
    ties = sum(r["fixed"] and r["baseline"]["choice"] is None for r in rows)
    if not safe:
        reason = "protected_drift"
    elif broken:
        reason = "lost_correct_answer"
    elif serving["lost"]:
        reason = "lost_served_answer"
    elif serving["new_errors"]:
        reason = "new_served_error"
    elif not fixed:
        reason = "no_fix"
    elif not serving["gained"]:
        reason = "no_served_gain"
    else:
        reason = "passed"
    return dict(
        reason=reason,
        serving=serving,
        ties_resolved=ties,
        mistakes_corrected=fixed - ties,
        fixed=fixed,
        broken=broken,
        protected=guards,
        correct=sum(r["edited"]["choice"] == r["expected"] for r in rows),
        baseline=sum(r["baseline"]["choice"] == r["expected"] for r in rows),
        rows=rows,
    )


def _diagnostics(trials, confirmation, choices):
    """Compare to a scalar cutoff. This diagnostic never authorizes an edit."""
    rows = trials[0]["rows"]
    margins = sorted({r["baseline"]["margin"] for r in rows})

    def hits(data, cutoff):
        return sum(
            (r["baseline"]["margin"] > cutoff) == (r["expected"] == choices[0])
            for r in data
        )

    # Both constant rules, zero, and each distinct interior boundary.
    cutoffs = [0.0, float(np.nextafter(margins[0], -np.inf)), margins[-1]]
    cutoffs += [(a + b) * 0.5 for a, b in zip(margins, margins[1:])]
    cutoff = min(cutoffs, key=lambda c: (-hits(rows, c), abs(c), c))

    def summarize(data):
        predictions = {r["baseline"]["choice"] for r in data}
        return dict(
            total=len(data),
            correct=sum(r["expected"] == r["baseline"]["choice"] for r in data),
            constant=len(predictions) == 1,
            cutoff_correct=hits(data, cutoff),
        )

    return dict(
        cutoff=cutoff,
        practice=summarize(rows),
        confirmation=summarize(confirmation["rows"]) if confirmation else None,
    )


def calibrate(
    m,
    pairs,
    checks,
    confirm,
    protected,
    choices,
    strengths,
    max_js,
    min_margin,
    min_mass,
):
    _finite(min_margin, 0, 1e6)
    _finite(min_mass, 0, 1)
    choices = _choices(choices)
    _finite(max_js, 0, 1)
    if not isinstance(strengths, (list, tuple)) or not 1 <= len(strengths) <= 4:
        raise ValueError("Supply one to four positive strengths")
    for x in strengths:
        _finite(x, 1e-6, 0.8)
    if (
        not isinstance(pairs, (list, tuple))
        or not 1 <= len(pairs) <= 16
        or any(not isinstance(r, (list, tuple)) or len(r) != 2 for r in pairs)
    ):
        raise ValueError("Supply 1–16 before and after pairs")
    if not isinstance(protected, (list, tuple)) or not 1 <= len(protected) <= 8:
        raise ValueError("Supply 1–8 protected prompts")
    dev = _panel(m, checks, choices, "checks")
    hold = _panel(m, confirm, choices, "confirmation")
    guard = [m._ids(s) for s in protected]
    prompts = (
        [m._ids(s) for row in pairs for s in row] + [x[0] for x in dev + hold] + guard
    )
    if len(set(map(tuple, prompts))) != len(prompts):
        raise ValueError(
            "Use distinct prompts across pairs, checks, confirmation and protection after tokenization"
        )
    if sum(map(len, prompts)) > 16384:
        raise ValueError("Use at most 16384 prompt tokens in total")
    before = m.work
    relation = m.learn(pairs)

    def read(panel, op):
        return [m._run(ids, op)[1] for ids in [x[0] for x in panel] + guard]

    trials = []
    winner = None
    confirmation = None
    base = read(dev, None)
    try:
        # Freeze the best admissible setting before reading any confirmation logits.
        for size in sorted(set(strengths)):
            for layer in m.layers:
                for s in (size, -size):
                    z = read(dev, m._edit(relation, s, layer))
                    trial = dict(
                        layer=layer,
                        strength=s,
                        **_stats(
                            m, dev, choices, base, z, max_js, min_margin, min_mass
                        ),
                    )
                    trials.append(trial)
                    if trial["reason"] == "passed" and (
                        winner is None
                        or trial["serving"]["gained"] > winner["serving"]["gained"]
                    ):
                        winner = trial
                        best = z
        if winner:
            op = m._edit(relation, winner["strength"], winner["layer"])
            _verify(m, best, read(dev, op), "Repeat")
        _verify(m, base, read(dev, None), "Restore")
        if winner:
            clean = read(hold, None)
            changed = read(hold, op)
            _verify(m, changed, read(hold, op), "Repeat")
            _verify(m, clean, read(hold, None), "Restore")
            confirmation = _stats(
                m, hold, choices, clean, changed, max_js, min_margin, min_mass
            )
    except Exception:
        m.close()
        raise
    accepted = confirmation is not None and confirmation["reason"] == "passed"
    reason = (
        "no_eligible_trial"
        if not winner
        else "confirmed" if accepted else "confirmation_" + confirmation["reason"]
    )
    action = "intervene" if accepted else "preserve"
    layer = winner["layer"] if accepted else None
    strength = winner["strength"] if accepted else 0.0
    report = dict(
        min_margin=min_margin,
        min_mass=min_mass,
        action=action,
        reason=reason,
        choices=list(choices),
        layer=layer,
        strength=strength,
        selected=trials.index(winner) if winner else None,
        trials=trials,
        diagnostics=_diagnostics(trials, confirmation, choices),
        confirmation=confirmation,
        max_js=max_js,
        restored=True,
        repeatable=True if winner else None,
        work={k: v - before[k] for k, v in m.work.items()},
    )
    return Calibration(
        action,
        reason,
        choices,
        layer,
        strength,
        report,
        m,
        relation if accepted else None,
        frozenset(map(_key, guard)),
        min_margin,
        min_mass,
        report["diagnostics"]["cutoff"],
        frozenset(map(_key, prompts)),
    )
