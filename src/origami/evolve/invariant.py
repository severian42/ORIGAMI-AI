"""Supervised two-choice training under meaning-preserving layout changes."""

from dataclasses import dataclass
import math
from collections import defaultdict

OBJECTIVES = ("off", "random", "augment", "consistency", "worst", "relational")


@dataclass(frozen=True)
class FormatCase:
    """One verified binary decision. Correct is a zero-based index into choices."""

    key: str
    text: str
    question: str
    choices: tuple
    correct: int

    def __post_init__(self):
        if (
            not isinstance(self.key, str)
            or not self.key.strip()
            or len(self.key) > 75
            or "~" in self.key
            or not isinstance(self.choices, (tuple, list))
            or len(self.choices) != 2
            or not all(
                isinstance(x, str) and x.strip()
                for x in (self.text, self.question, *self.choices)
            )
            or self.choices[0].strip().casefold() == self.choices[1].strip().casefold()
            or type(self.correct) is not int
            or self.correct not in (0, 1)
        ):
            raise ValueError(
                "Expected a named case, two different choices and a verified index"
            )
        object.__setattr__(self, "choices", tuple(self.choices))


def layouts(text, question, choices, view):
    """Render without exposing the correct index to the template."""
    a, b = choices
    if view == "lines":
        return f"{text}\n{question}\nA. {a}\nB. {b}\nAnswer: "
    if view == "inline":
        return f"{question} | {text} | A: {a} | B: {b} | Choice: "
    if view == "list":
        return f"Options:\n(A) {a}\n(B) {b}\n{text}\n{question}\nLetter: "
    if view == "short":
        return f"{text}\n{question} [A] {a} [B] {b}\nSelect: "
    raise ValueError("Unknown layout")


TRAIN_VIEWS = ("lines", "inline", "list", "short")


def format_rows(cases, views=TRAIN_VIEWS, *, render=None):
    """Cross contexts with both answer orders. Keep these linked rows in one split."""
    if render is None:
        render = layouts
    if (
        not isinstance(views, (tuple, list))
        or not 1 <= len(views) <= 16
        or any(
            not isinstance(v, str) or not v.strip() or "~" in v or len(v) > 24
            for v in views
        )
        or len(set(views)) != len(views)
    ):
        raise ValueError("Use 1–16 distinct layout names")
    rows = []
    seen = set()
    prompts = set()
    for x in cases:
        if not isinstance(x, FormatCase) or x.key in seen:
            raise ValueError("Need unique FormatCase IDs")
        seen.add(x.key)
        for v in views:
            for flip in (0, 1):
                q = render(
                    x.text, x.question, x.choices[::-1] if flip else x.choices, v
                )
                if not isinstance(q, str) or not q.strip():
                    raise ValueError("Invalid prompt")
                normalized = " ".join(q.casefold().split())
                if normalized in prompts:
                    raise ValueError("Duplicate rendered prompt")
                prompts.add(normalized)
                rows.append(
                    dict(prompt=q, pair=f"{x.key}~{v}", answer="AB"[x.correct ^ flip])
                )
    if not rows:
        raise ValueError("Need cases")
    return rows


class FormatBatches:
    """Draw each case once per sweep with two different layouts. Match batch order across losses."""

    def __init__(self, lessons, cfg, rng):
        self.rng = rng
        self.cfg = cfg
        self.groups = defaultdict(dict)
        self.flat = []
        for p in lessons:
            if len(p) != 2 or not isinstance(p[0][3], str) or p[0][3].count("~") != 1:
                raise ValueError("Prepare the lessons with format_rows")
            k, v = p[0][3].split("~")
            if (
                not k
                or not v
                or v in self.groups[k]
                or p[1][3] != p[0][3]
                or {r[2] for r in p} != {"A", "B"}
                or any(old[0][2] != p[0][2] for old in self.groups[k].values())
            ):
                raise ValueError("Check paired labels, layouts and orientation")
            self.groups[k][v] = p
            self.flat.append(p)
        self.keys = list(self.groups)
        if not self.keys:
            raise ValueError("Need formatted cases")
        self.views = list(self.groups[self.keys[0]])
        if not 2 <= len(self.views) <= 16 or any(
            set(g) != set(self.views) for g in self.groups.values()
        ):
            raise ValueError("Use the same 2–16 views per case")
        self.queue = []
        self.schedules = defaultdict(list)
        self.seen = set()

    def draw(self):
        random = self.cfg.format_objective == "random"
        result = []
        while len(result) < self.cfg.batch:
            if not self.queue:
                self.queue = list(range(len(self.flat))) if random else self.keys.copy()
                self.rng.shuffle(self.queue)
            key = self.queue.pop()
            if random:
                p = self.flat[key]
                self.seen.add(p[0][3])
                result.extend(p)
                continue
            deck = self.schedules[key]
            while len(deck) < 2:
                cycle = self.views.copy()
                self.rng.shuffle(cycle)
                if deck and deck[0] == cycle[0]:
                    cycle[0], cycle[1] = cycle[1], cycle[0]
                deck.extend(cycle)
            for _ in range(2):
                p = self.groups[key][deck.pop(0)]
                self.seen.add(p[0][3])
                result.extend(p)
        return result, len(result) // 2


def components(a, b, objective, backend):
    """Gold-minus-foil margins by orientation, two adjacent layouts of the same case."""
    if backend == "mlx":
        import mlx.core as xp
        from mlx.nn import softplus

        detach = xp.stop_gradient
        sigmoid = xp.sigmoid
    elif backend == "hf":
        import torch as xp
        from torch.nn.functional import softplus

        detach = lambda x: x.detach()
        sigmoid = xp.sigmoid
    else:
        raise ValueError("Unknown tensor backend")
    if a.ndim != 1 or a.shape != b.shape or not a.shape[0] or a.shape[0] % 2:
        raise ValueError("Need two complete pairs per group")
    s = (a + b) * 0.5
    left, right = s[0::2], s[1::2]
    if objective == "relational":
        # Ask how much order-correct evidence the better presentation already supports.
        # Stop gradients at the reference. Reinforce all four real, signed decisions.
        target = detach(1 + 2 * xp.tanh(xp.clip(xp.maximum(left, right), 0, 100) / 2))
        penalty = (
            sum(softplus(target - m) for m in (a[::2], b[::2], a[1::2], b[1::2])) * 0.25
        )
    elif objective == "worst":
        # Smooth the maximum error across the four endpoints.
        penalty = softplus(
            1 - xp.minimum(xp.minimum(a[::2], b[::2]), xp.minimum(a[1::2], b[1::2]))
        )
    elif objective == "consistency":

        def sym(x):
            u, v = x[::2], x[1::2]
            return (sigmoid(u) - sigmoid(v)) * (u - v)

        penalty = 0.25 * (sym(a) + sym(b))
    elif objective in ("augment", "random"):
        penalty = left * 0
    else:
        raise ValueError("Unknown format loss")
    return (
        penalty.mean(),
        s.mean(),
        (xp.abs(a - b) * 0.5).mean(),
        xp.abs(left - right).mean(),
        xp.minimum(a, b).mean(),
    )


def summarize(stats, plan):
    import numpy as np

    p, s, o, d, w = np.mean(stats, axis=0)[4:]
    return dict(
        cases=len(plan.keys),
        views=len(plan.views),
        distinct=len(plan.seen),
        regularizer=float(p),
        signal=float(s),
        position=float(o),
        layout=float(d),
        weaker=float(w),
    )


def check_receipt(train, cfg, check, finite):
    enabled = cfg.format_objective != "off"
    check(("formats" in train) == enabled)
    if not enabled:
        return
    t = train["formats"]
    check(all(type(t[k]) is int for k in ("cases", "views", "distinct")))
    check(
        2 <= t["views"] <= 16
        and 0
        < t["distinct"]
        <= min(t["cases"] * t["views"], cfg.steps * cfg.batch // 2)
    )
    check(
        all(
            finite(t[k])
            for k in ("regularizer", "signal", "position", "layout", "weaker")
        )
    )
    check(min(t["position"], t["layout"], t["regularizer"]) >= -1e-6)
    check(
        math.isclose(
            t["weaker"], t["signal"] - t["position"], abs_tol=1e-4, rel_tol=1e-5
        )
    )
    if cfg.format_objective in ("augment", "random"):
        check(t["regularizer"] == 0)


def joint_audit(records, transfer, *, preserve_format=False):
    """A case succeeds only if both answer orders work in every required layout."""
    groups = {None: defaultdict(list), **{k: defaultdict(list) for k in transfer}}
    invalidated = 0
    for r in records:
        if r["panel"] not in ("target", "transfer"):
            continue
        primary = r["panel"] == "target"
        if (
            preserve_format
            and r["original"] in ("A", "B")
            and r["deployed" if primary else "candidate"] not in ("A", "B")
        ):
            invalidated += 1
        name = None if primary else r["layout"]
        y = r["expected"]
        groups[name][r["pair"]].append(
            (y, r["original"] == y, r["deployed" if primary else "candidate"] == y)
        )
    keys = set(groups[None])
    if (
        not keys
        or None in keys
        or len(groups) < 2
        or any(set(v) != keys for v in groups.values())
    ):
        raise ValueError("Require identical pair IDs on every audit layout")
    before = after = lost = gained = 0
    for key in keys:
        gold = [r[0] for r in groups[None][key]]
        if sorted(gold) != ["A", "B"] or any(
            [r[0] for r in v[key]] != gold for v in groups.values()
        ):
            raise ValueError("Expected the same two ordered labels in every view")
        a, b = (all(r[i] for v in groups.values() for r in v[key]) for i in (1, 2))
        before += a
        after += b
        lost += a and not b
        gained += b and not a
    return dict(
        pairs=len(keys),
        views=len(groups),
        **({"invalidated": invalidated} if preserve_format else {}),
        initial=before,
        correct=after,
        lost=lost,
        gained=gained,
    )


def check_joint_audit(d, cfg, check, count):
    use = cfg.format_objective != "off"
    check(("format_audit" in d) == use)
    if not use:
        return
    x = d["format_audit"]
    check(cfg.transfer_guard == "stopped" and d.get("transfer") and "guidance" not in d)
    check(
        all(
            count(x[k])
            for k in ("pairs", "views", "initial", "correct", "lost", "gained")
        )
    )
    check(
        x["pairs"] == d["audit"]["target"]["pairs"] > 0
        and x["views"] == len(d["transfer"]) + 1
    )
    check(
        x["initial"] - x["lost"] == x["correct"] - x["gained"] >= 0
        and x["initial"] + x["gained"] <= x["pairs"]
    )
    check(("invalidated" in x) == cfg.preserve_format)
    if cfg.preserve_format:
        check(
            count(x["invalidated"])
            and x["invalidated"] <= 2 * x["views"] * (x["pairs"] - x["correct"])
        )
    for panel in d["transfer"].values():
        check(panel["pairs"] == x["pairs"])
    for side, base in (("initial", "initial_pairs"), ("correct", "both")):
        hits = [d["audit"]["target"][base]] + [
            p["exact"]["stopped"]["pairs"][side] for p in d["transfer"].values()
        ]
        check(sum(hits) - x["pairs"] * (len(hits) - 1) <= x[side] <= min(hits))
    for r in d["rounds"]:
        f = r["training"]["formats"]
        check(f["cases"] * f["views"] == d["lesson_pairs"])


def order_readout(margins):
    """Return evidence for the original first choice and letter bias, without labels.

    The last axis must be [original, reversed] with logit(A)-logit(B) in
    each presentation. Positive evidence favors the first original choice.
    """
    import numpy as np

    x = np.asarray(margins)
    if x.dtype.kind not in "iuf" or x.ndim < 1 or x.shape[-1] != 2 or not x.size:
        raise ValueError("Supply a nonempty array of two real margins per layout")
    x = x.astype(float)
    if not np.isfinite(x).all():
        raise ValueError("Invalid margin")
    a, b = x[..., 0] / 2, x[..., 1] / 2
    return a - b, a + b


def format_diagnostics(margins, correct, greedy):
    """Partition failures on [case, layout, order] outputs. Encode A/B/other as 0/1/2."""
    import numpy as np

    evidence, bias = order_readout(margins)
    y, g = np.asarray(correct), np.asarray(greedy)
    if (
        evidence.ndim != 2
        or y.shape != (len(evidence),)
        or g.shape != (*evidence.shape, 2)
        or y.dtype.kind not in "iu"
        or g.dtype.kind not in "iu"
        or not np.isin(y, [0, 1]).all()
        or not np.isin(g, [0, 1, 2]).all()
    ):
        raise ValueError("Need a binary gold index per case and A/B/other per query")
    signed = evidence * np.where(y[:, None] == 0, 1, -1)
    robust = (g == (y[:, None, None] ^ np.arange(2))).all(axis=(1, 2))
    signal = (signed > 0).all(1)
    survives = (signed > np.abs(bias)).all(1)
    return dict(
        cases=len(y),
        robust=int(robust.sum()),
        weak_or_wrong=int((~robust & ~signal).sum()),
        position_or_tie=int((~robust & signal & ~survives).sum()),
        other_token=int((~robust & survives).sum()),
        two_read=int(signal.sum()),
    )
