"""Two receivers over the same evidence. Role answers persist, ordinal answers reverse."""

from __future__ import annotations
import random
import numpy as np
from .binding import BindingConfig, BindingLearner, _flatten, score_bindings
from .binding_profile import binding_profile
from .consolidation import _check_rows

MODES = ("ce", "point", "output", "fixed", "selective", "blind")


def order_event(
    key,
    participants,
    statements,
    questions,
    *,
    ordinal=("Who is first?", "Who is last?"),
    prefix="",
    suffix="\nAnswer:",
):
    """Make a factorial event from two facts containing one {name} slot each."""
    from string import Formatter

    for pair in (participants, statements, questions, ordinal):
        if (
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or any(not isinstance(t, str) or not t.strip() for t in pair)
        ):
            raise ValueError("Each field requires two nonempty strings")
    if not all(isinstance(t, str) for t in (key, prefix, suffix)):
        raise ValueError("Expected text")
    if any(
        [x[1:] for x in Formatter().parse(s) if x[1] is not None]
        != [("name", "", None)]
        for s in statements
    ):
        raise ValueError("Include exactly one {name} slot in each fact")
    first, second = participants
    table = []
    for kind, queries in enumerate((questions, ordinal)):
        rows = []
        for rev in (False, True):
            for names in ((first, second), (second, first)):
                parts = [s.format(name=k) for s, k in zip(statements, names)]
                if rev:
                    parts.reverse()
                for q in (0, 1):
                    prompt = prefix + "\n".join(parts) + "\n" + queries[q] + suffix
                    rows.append(
                        dict(prompt=prompt, answer=names[q ^ int(kind and rev)])
                    )
        table.append(rows)
    event = dict(key=key, role=table[0], order=table[1])
    _pack([event])
    return event


def _relabel(rows):
    # The legacy binding contract expects ABBA twice. Reverse the question
    # enumeration on the second order layout. This permutation is self-inverse.
    return [rows[j] for j in (0, 1, 2, 3, 5, 4, 7, 6)]


def _pack(events):
    if not isinstance(events, list) or not 1 <= len(events) <= 64:
        raise ValueError("Use 1–64 paired events")
    groups = []
    for g in events:
        if (
            not isinstance(g, dict)
            or not isinstance(g.get("key"), str)
            or not g["key"].strip()
            or any(
                not isinstance(g.get(k), list) or len(g[k]) != 8
                for k in ("role", "order")
            )
        ):
            raise ValueError(
                "Each event needs a key, eight role and eight order prompts"
            )
        groups.extend(
            [
                dict(key=g["key"] + "/role", rows=g["role"]),
                dict(key=g["key"] + "/order", rows=_relabel(g["order"])),
            ]
        )
    _flatten(groups)
    _check_groups(groups)
    return groups


def _check_groups(groups):
    if not isinstance(groups, list) or not groups or len(groups) % 2:
        raise ValueError("Use complete role and order tables")
    for role, order in zip(groups[::2], groups[1::2]):
        if (
            not role["key"].endswith("/role")
            or role["key"][:-5] + "/order" != order["key"]
            or [x["answer"] for x in role["rows"]]
            != [x["answer"] for x in order["rows"]]
        ):
            raise ValueError("Mismatched role and order groups")
        swaps = []
        for table in (role["rows"], _relabel(order["rows"])):
            for left, right in zip(table[:4], table[4:]):
                x, y = (r["prompt"].split("\n") for r in (left, right))
                diff = [i for i, (a, b) in enumerate(zip(x, y)) if a != b]
                if (
                    len(x) != len(y)
                    or len(diff) != 2
                    or diff[1] != diff[0] + 1
                    or x[diff[0] : diff[1] + 1] != y[diff[0] : diff[1] + 1][::-1]
                ):
                    raise ValueError(
                        "Order intervention must only swap two adjacent complete lines"
                    )
                swaps.append(tuple(x[diff[0] : diff[1] + 1]))
        if (
            swaps[0] != swaps[1]
            or swaps[2] != swaps[3]
            or swaps[:4] != swaps[4:]
            or swaps[0] == swaps[2]
        ):
            raise ValueError(
                "Use the same two facts and both role assignments across receivers"
            )


def _order_schedule(cfg, teach, pairs):
    _check_groups(teach)
    rng = random.Random(cfg.seed)
    result = []
    pending = []
    for _ in range(cfg.steps):
        if not pending:
            pending = list(range(len(teach) // 2))
            rng.shuffle(pending)
        i = pending.pop()
        result.append(
            list(range(i * 8, i * 8 + 8))
            + rng.sample(range(len(teach) * 4, len(teach) * 4 + pairs), 2)
        )
    return result


def _split(events, answers):
    groups = _pack(events)
    score_bindings(groups, answers)
    roles = sum((answers[i : i + 8] for i in range(0, len(answers), 16)), [])
    positions = sum(
        (_relabel(answers[i + 8 : i + 16]) for i in range(0, len(answers), 16)), []
    )
    return roles, positions


def order_profile(events, role_answers, order_answers):
    """Audit same-query behavior with both layouts in their natural order."""
    groups = _pack(events)
    if any(
        not isinstance(x, list) or len(x) != 8 * len(events)
        for x in (role_answers, order_answers)
    ):
        raise ValueError("Missing answers")
    role = score_bindings(groups[::2], role_answers)
    other = score_bindings(
        groups[1::2],
        sum(
            (
                _relabel(order_answers[i : i + 8])
                for i in range(0, len(order_answers), 8)
            ),
            [],
        ),
    )
    profile = binding_profile(groups[::2], role_answers)
    role_ok = np.asarray(role["hits"]).reshape(-1, 2, 4)
    order_ok = np.array(
        [
            r["answer"] == a
            for r, a in zip((row for g in events for row in g["order"]), order_answers)
        ]
    ).reshape(-1, 2, 4)
    responses = np.array(role_answers, dtype=object).reshape(-1, 2, 4)
    left, right = responses[:, 0], responses[:, 1]
    valid = np.array(
        [
            [
                a in (g["role"][0]["answer"], g["role"][1]["answer"])
                for a in row.flatten()
            ]
            for row, g in zip(responses, events)
        ]
    ).reshape(-1, 2, 4)
    flip = (left != right) & valid.all(1)
    return dict(
        n=len(events),
        role=role["exact"],
        order=other["exact"],
        complete=role["complete"],
        order_complete=other["complete"],
        joint=int((role_ok & order_ok).all((1, 2)).sum()),
        role_both=int(role_ok.all(1).sum()),
        order_both=int(order_ok.all(1).sum()),
        invalid=int((~valid).sum()),
        flips=int(flip.sum()),
        strict_position=sum(
            abs(v["layout_assignment"]) == 1 for v in profile["coefficients"]
        ),
        strict_identity=sum(abs(v["constant"]) == 1 for v in profile["coefficients"]),
        pattern=profile,
        by_event=dict(
            complete=role["passed"],
            order_complete=other["passed"],
            role=role_ok.sum((1, 2)).tolist(),
            order=order_ok.sum((1, 2)).tolist(),
            flips=flip.sum(1).tolist(),
            invalid=(~valid).sum((1, 2)).tolist(),
            joint=(role_ok & order_ok).all((1, 2)).tolist(),
        ),
    )


class OrderLearner:
    """Research-only, local, reversible LoRA for paired role and order questions."""

    def __init__(self, model, *, method="selective", **settings):
        self.engine = BindingLearner(model, config=self.config(method, **settings))

    @staticmethod
    def config(method, **settings):
        if method not in MODES:
            raise ValueError("Unknown method")
        return BindingConfig(mode="order_" + method, **settings)

    def __enter__(self):
        self.engine.__enter__()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.engine.close()

    def fit(self, teach, dev, *, rehearsal, folder, seconds=1800):
        return self.engine.fit(
            _pack(teach),
            _pack(dev),
            rehearsal=rehearsal,
            folder=folder,
            seconds=seconds,
        )

    def load_candidate(self, folder):
        self.engine.load_candidate(folder)
        return self

    def reset(self):
        self.engine.reset()
        return self

    def generate(self, prompts, *, tokens=6):
        return self.engine.generate(prompts, tokens=tokens)

    def _natural(self, events):
        self.engine._audit_rows(_pack(events))
        return [r for g in events for kind in ("role", "order") for r in g[kind]]

    def audit(self, events):
        """Independent free generation for both tasks in natural row order."""
        answers = self.generate([r["prompt"] for r in self._natural(events)])
        a = sum((answers[i : i + 8] for i in range(0, len(answers), 16)), [])
        b = sum((answers[i + 8 : i + 16] for i in range(0, len(answers), 16)), [])
        return dict(
            role_answers=a, order_answers=b, profile=order_profile(events, a, b)
        )

    def intervene(self, events):
        """Privileged prompt-only diagnostic. Never used by ordinary generation."""
        from .binding_mlx import live_diagnose

        rows = self._natural(events)
        if sum(len(self.engine.n.encode(r["prompt"])) for r in rows) > 100000:
            raise ValueError("Use at most 100,000 diagnostic prompt tokens per call")
        return live_diagnose(
            self.engine.n, rows, self.engine.config.tap, factorial=True
        )

    def screen(self, folder, events, *, guards):
        """Check an isolated panel once. Even a passing screen restores the base."""
        self.reset()
        try:
            self.load_candidate(folder)
            seen = tuple(part.copy() for part in self.engine._seen)
            _flatten(_pack(events), seen)
            _check_rows(guards, seen[1])

            def evaluate():
                ds = self.audit(events)
                preds = self.generate([r["prompt"] for r in guards], tokens=12)
                decisions = ds["role_answers"] + ds["order_answers"] + preds
                targets = [
                    r["answer"] for k in ("role", "order") for g in events for r in g[k]
                ] + [r["answer"] for r in guards]
                return dict(
                    profile=ds["profile"],
                    answers=decisions,
                    hits=[x == y for x, y in zip(decisions, targets, strict=True)],
                )

            after = evaluate()
            self.reset()
            before = evaluate()
            lost = [
                i
                for i, (x, y) in enumerate(zip(before["hits"], after["hits"]))
                if x and not y
            ]
            a, b = before["profile"], after["profile"]
            passed = (
                not lost
                and any(before["hits"][-len(guards) :])
                and b["complete"] > a["complete"]
                and b["flips"] <= a["flips"]
                and b["invalid"] <= a["invalid"]
            )
            return dict(
                passed=passed,
                losses=lost,
                before=before,
                after=after,
                research_only=True,
            )
        finally:
            self.reset()


def order_contrasts(states):
    """Return [position, role, ordinal] contrasts of [...,8,width] prompt residuals."""
    h = np.asarray(states)
    if (
        h.ndim < 2
        or not h.size
        or h.shape[-2] != 8
        or h.dtype.kind not in "iuf"
        or not np.isfinite(h).all()
    ):
        raise ValueError("Expected complete finite real residuals")
    layout, assignment, question = 1 - 2 * np.indices((2, 2, 2)).reshape(3, 8)
    basis = np.stack(
        [layout * assignment, assignment * question, layout * assignment * question]
    )
    return np.einsum("ki,...id->...kd", basis / 8, h)


def _patches(raw):
    x = raw.reshape(-1, 8, raw.shape[1])
    if x.shape[2] % 2:
        raise ValueError("Expected even hidden width")
    axes = order_contrasts(x).astype(np.float32)
    l, a, q = 1 - 2 * np.indices((2, 2, 2)).reshape(3, 8)

    def component(k, s):
        return (axes[:, k, None, :] * s.astype(np.float32)[None, :, None]).reshape(
            raw.shape
        )

    position = component(0, l * a)
    role = component(1, a * q)
    ordinal = component(2, l * a * q)
    exchange = x[:, [4, 5, 6, 7, 0, 1, 2, 3]].reshape(raw.shape) - raw

    def rotate(v):
        lo, hi = np.split(v, 2, axis=1)
        return np.concatenate([hi, -lo], axis=1)

    return axes, dict(
        erase=-position,
        position_control=rotate(position),
        reverse=exchange,
        rotate=rotate(exchange),
        role=-2 * role,
        ordinal=-2 * ordinal,
    )
