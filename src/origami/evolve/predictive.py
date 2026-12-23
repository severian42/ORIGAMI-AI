"""Pre-update transfer estimates for verified complementary decisions."""

from dataclasses import dataclass, field
from time import perf_counter
from types import MappingProxyType
import random
import numpy as np

from ..learning.generative import encode_rows, group_examples
from .guide import DecisionGuide, POLICIES, PLANNED


@dataclass(frozen=True)
class CorrectionForecast:
    pair: str = field(repr=False)
    uncertainty: float
    gain: float
    downside: float
    alignment: float
    wrong: int

    @property
    def score(self):
        return self.gain - self.downside


@dataclass(frozen=True)
class LearningPlan:
    """Read-only local forecast. The prompts and scores stay out of public reports."""

    forecasts: tuple[CorrectionForecast, ...] = field(repr=False)
    references: int
    seconds: float
    _orders: tuple = field(repr=False)
    _pool: tuple = field(repr=False)
    _choices: tuple = field(repr=False)
    _effects: tuple = field(repr=False)
    _identifier: str = field(repr=False)
    _review: object = field(repr=False)
    _budget: int = field(repr=False)

    def selected(self, strategy="relational"):
        if strategy not in POLICIES:
            raise ValueError("Unknown planning strategy")
        return self._orders[POLICIES.index(strategy)]

    def estimate(self, strategy="relational"):
        """Mean gain, mean downside and number of predicted regressions on references.

        This simulates a first step on the selected set, ignoring subsequent
        training effects, optimizer history, replay, guards and routing.
        """
        self.selected(strategy)
        effects = np.array(self._effects[POLICIES.index(strategy)])
        return dict(
            gain=float(effects.mean()),
            downside=float(np.maximum(-effects, 0).mean()),
            at_risk=int((effects < 0).sum()),
            references=self.references,
            score=_utility(effects),
        )

    def stability(self, strategy="relational"):
        """Delete one reference pair at a time. Sensitivity of the fixed plan, not a probability."""
        estimate = self.estimate(strategy)
        values = np.asarray(self._effects[POLICIES.index(strategy)])
        utilities = values - np.maximum(-values, 0)
        remaining = (utilities.sum() - utilities) / (len(values) - 1)
        low, high = float(remaining.min()), float(remaining.max())
        return dict(
            **estimate,
            minimum_without_one=low,
            maximum_without_one=high,
            supported=bool(
                low > 0 and estimate["at_risk"] == 0 and estimate["score"] > 0
            ),
        )

    def job(self, strategy="relational", *, require_positive=False):
        """Return the practice arguments to fit/preflight. Keep other panels disjoint."""
        order = self.selected(strategy)
        if type(require_positive) is not bool:
            raise ValueError("Use a boolean require_positive flag")
        if require_positive and self.estimate(strategy)["score"] <= 0:
            raise ValueError(
                "No predicted net benefit. Keep the current model or review manually."
            )
        labels = {k: a for k, _, a in self._pool}
        priorities = {k: 0.0 for k in labels}
        priorities.update({k: 1 - i / len(order) for i, k in enumerate(order)})
        return dict(
            questions=[q for _, qs, _ in self._pool for q in qs],
            discovery_pairs=[k for k, _, _ in self._pool for _ in range(2)],
            guide=DecisionGuide(
                self._review,
                self._budget,
                priorities,
                "planned_" + strategy,
                self._choices,
            ),
        )

    def _check(self, questions, pairs, guide):
        if not isinstance(guide, DecisionGuide) or guide.strategy not in PLANNED:
            raise ValueError("Use the current learning plan's job()")
        strategy = guide.strategy.removeprefix("planned_")
        job = self.job(strategy)
        if (
            list(questions) == job["questions"]
            and list(pairs or ()) == job["discovery_pairs"]
            and guide.review is self._review
            and (guide.choices, guide.scores, guide.budget)
            == (self._choices, job["guide"].scores, self._budget)
        ):
            return strategy
        raise ValueError("Schedule does not match this session")


def _probe(engine, pair, objective):
    """One reverse pass through the actual adapter. No optimizer or weight writes."""
    a, b = pair[0][1][0], pair[1][1][0]
    params = engine.fold.params
    if engine.backend == "mlx":
        import mlx.core as mx
        import mlx.nn as nn
        from .apple import _ce

        def loss(values):
            engine.fold.assign(values)
            z, y = engine._forward(pair)
            gap = z[:, 0, a] - z[:, 0, b]
            margins = mx.stack([gap[0], -gap[1]])
            if objective == "train":
                value = _ce(z, y) + engine.config.counterfactual * nn.softplus(
                    1 - margins.mean()
                )
                if engine.config.interference:
                    from .signal import components

                    value = (
                        value
                        + engine.config.interference
                        * components(gap[0], -gap[1], engine.backend)[1]
                    )
            elif objective == "pair":
                value = mx.logsumexp(mx.concatenate([mx.zeros((1,)), -margins]))
            else:
                value = nn.softplus(-margins).mean()
            return value, margins

        try:
            (value, m), g = mx.value_and_grad(loss)(params)
            mx.eval(value, m, g)
            grad = np.concatenate([np.asarray(g[k]).ravel() for k in params])
            margins = np.array(m)
        finally:
            engine.fold.assign(params)
    else:
        import torch
        from torch.nn import functional as F

        with torch.enable_grad():
            z, y = engine._forward(pair)
            gap = z[:, 0, a] - z[:, 0, b]
            m = torch.stack([gap[0], -gap[1]])
            if objective == "train":
                value = F.cross_entropy(
                    z.flatten(0, 1), y.flatten()
                ) + engine.config.counterfactual * F.softplus(1 - m.mean())
                if engine.config.interference:
                    from .signal import components

                    value = (
                        value
                        + engine.config.interference
                        * components(gap[0], -gap[1], engine.backend)[1]
                    )
            elif objective == "pair":
                value = torch.logsumexp(torch.cat([m.new_zeros(1), -m]), 0)
            else:
                value = F.softplus(-m).mean()
            g = torch.autograd.grad(value, tuple(params.values()))
            grad = torch.cat([v.flatten() for v in g]).float().detach().cpu().numpy()
            margins = m.detach().float().cpu().numpy()
    if not (
        np.isfinite(value.item())
        and np.isfinite(grad).all()
        and np.isfinite(margins).all()
    ):
        raise FloatingPointError("Nonfinite correction gradient")
    return grad, margins.astype(float)


def _direction(g):
    # AdamW at step one, unit global norm clip, empty moments. Initialization
    # has zero B and zero A gradients, so decay contributes no linear effect.
    eps = 1e-8 * max(1.0, float(np.linalg.norm(g)) + 1e-6)
    return g / (np.abs(g) + eps)


def _utility(response):
    return float(response.mean() - np.maximum(-response, 0).mean())


def _rank(keys, gradients, margins, refs, mean, size, lr, seed):
    ids = list(range(len(keys)))
    random.Random(seed).shuffle(ids)
    forecast = []
    for k, g, m in zip(keys, gradients, margins):
        p = 1 / (1 + np.exp(-np.clip(m, -60, 60)))
        direction = _direction(g)
        effect = lr * (refs @ direction)
        forecast.append(
            CorrectionForecast(
                k,
                float(1 - abs(p.sum() - 1)),
                float(effect.mean()),
                float(np.maximum(-effect, 0).mean()),
                float(lr * (mean @ direction)),
                int((m <= 0).sum()),
            )
        )
    if not np.isfinite(
        [[r.gain, r.downside, r.alignment, r.uncertainty] for r in forecast]
    ).all():
        raise FloatingPointError("Nonfinite transfer forecast")
    # Adam normalization is nonlinear. Re-score the whole proposed group.
    orders = []
    for strategy in ("relational", "alignment"):
        remaining = ids.copy()
        chosen = []
        total = np.zeros_like(mean)
        for n in range(size):

            def value(j):
                if not n:
                    return (
                        forecast[j].score
                        if strategy == "relational"
                        else forecast[j].alignment
                    )
                step = _direction((total + gradients[j]) / (n + 1))
                return (
                    _utility(refs @ step)
                    if strategy == "relational"
                    else float(mean @ step)
                )

            j = max(remaining, key=value)
            remaining.remove(j)
            chosen.append(keys[j])
            total += gradients[j]
        orders.append(tuple(chosen))
    orders.extend(
        [
            tuple(
                keys[i]
                for i in sorted(ids, key=lambda j: -forecast[j].uncertainty)[:size]
            ),
            tuple(keys[i] for i in ids[:size]),
        ]
    )
    return tuple(forecast), tuple(orders)


def plan_corrections(
    engine, corrections, references, *, verify, budget, choices=("A", "B")
):
    start = perf_counter()
    engine._require("ready")
    if getattr(engine, "_plan", None) is not None:
        raise RuntimeError("Open a new session to replan")
    if type(budget) is not int or budget < 1 or not callable(verify):
        raise ValueError("Supply a positive pair budget and a verifier")
    cfg = engine.config
    size = budget * cfg.rounds
    if size > 32:
        raise ValueError("Select at most 32 pairs across rounds")
    guide = DecisionGuide(verify, budget, strategy="uncertainty", choices=choices)
    # Copy each record before invoking user callbacks.
    if not all(
        isinstance(rows, (list, tuple))
        and 1 <= len(rows) <= limit
        and all(isinstance(r, dict) for r in rows)
        for rows, limit in ((references, 128), (corrections, 256))
    ):
        raise ValueError("Use bounded lists of paired records")
    corrections = tuple(dict(r) for r in corrections)
    references = tuple(dict(r) for r in references)
    reserved = set()
    refs = encode_rows(engine.tok, references, reserved, engine.cfg, 128)
    pool = encode_rows(engine.tok, corrections, reserved.copy(), engine.cfg, 256)
    guide._start(engine, [r[3] for r in pool], "")

    def grouped(rows):
        groups = group_examples(rows, True)
        pairs = [[rows[i] for i in g] for g in groups]
        for p in pairs:
            if {x[2] for x in p} != set(choices) or any(
                x[1][0] != engine.tok.encode(x[2], add_special_tokens=False)[0]
                for x in p
            ):
                raise ValueError(
                    "Each pair must have the two exact complementary choices"
                )
        return pairs

    ref = grouped(refs)
    candidates = grouped(pool)
    keys = [p[0][3] for p in candidates]
    if len(ref) < 2 or len(candidates) < size or set(keys) & {p[0][3] for p in ref}:
        raise ValueError(
            "Need two reference pairs, enough candidates and disjoint pair IDs"
        )
    width = engine.fold.count
    if (len(ref) + len(candidates) + 8) * width * 4 > 512_000_000:
        raise ValueError(
            "Reduce gradient storage below 512 MB by reducing depth, rank or pairs"
        )
    for r, encoded in zip([*references, *corrections], [*refs, *pool]):
        if r["answer"] != encoded[2] or verify(r["prompt"], r["answer"]) is not True:
            raise ValueError("Independent verification failed before planning")
    questions = {r["pair"]: [] for r in corrections}
    for r in corrections:
        questions[r["pair"]].append(r["prompt"])
    records = tuple((k, tuple(questions[k]), p[0][2]) for k, p in zip(keys, candidates))
    # Bound storage. Keep only one auxiliary gradient for the simple baseline.
    gs = np.empty((len(keys), width), np.float32)
    rs = np.empty((len(ref), width), np.float32)
    mean = np.zeros(width, np.float32)
    margins = []
    initial = engine.fold.identifier()
    for i, pair in enumerate(candidates):
        gs[i], m = _probe(engine, pair, "train")
        margins.append(m)
    for i, pair in enumerate(ref):
        rs[i], _ = _probe(engine, pair, "pair")
        mean += _probe(engine, pair, "mean")[0] / len(ref)
    if engine.fold.identifier() != initial:
        engine._phase = "failed"
        raise RuntimeError("Planning changed the adapter")
    forecast, orders = _rank(keys, gs, margins, rs, mean, size, cfg.lr, cfg.seed)
    effects = []
    indices = {k: i for i, k in enumerate(keys)}
    for order in orders:
        combined = np.zeros_like(mean)
        for key in order:
            combined += gs[indices[key]]
        effect = cfg.lr * (rs @ _direction(combined / size))
        if not np.isfinite(effect).all():
            raise FloatingPointError("Nonfinite group forecast")
        effects.append(tuple(effect.tolist()))
    plan = LearningPlan(
        forecast,
        len(ref),
        perf_counter() - start,
        orders,
        records,
        choices,
        tuple(effects),
        initial,
        MappingProxyType({k: a for k, _, a in records}).__getitem__,
        budget,
    )
    engine._seen.update(reserved)
    engine._plan = plan
    return plan


def transfer_rows(engine, transfer, seen):
    """Additional protected binary panels. Encode before reading any logits."""
    if transfer is None:
        return {}
    if (
        engine.config.selective
        or not isinstance(transfer, dict)
        or not 1 <= len(transfer) <= 8
    ):
        raise ValueError("Use 1–8 named transfer panels without selective routing")
    result = {}
    for name, rows in transfer.items():
        if not isinstance(name, str) or not name.strip() or len(name) > 80:
            raise ValueError("Name each transfer panel")
        encoded = encode_rows(
            engine.tok, rows, seen, engine.cfg, 256, panel="transfer." + name
        )
        groups = group_examples(encoded, True)
        labels = {r[2] for r in encoded}
        if len(labels) != 2:
            raise ValueError("Require two complementary labels per transfer panel")
        tokens = set()
        for item, (_, target, answer, _) in zip(rows, encoded):
            ids = engine.tok.encode(answer, add_special_tokens=False)
            if (
                item["answer"] != answer
                or len(ids) != 1
                or ids[0] != target[0]
                or engine.tok.decode(ids) != answer
            ):
                raise ValueError(
                    "Transfer answers must be single round-tripping tokens"
                )
            tokens.add(ids[0])
        if len(tokens) != 2:
            raise ValueError("Transfer answers must have distinct tokens")
        result[name] = [encoded[i] for group in groups for i in group]
    return result


def _margins(engine, rows):
    result = []
    predicted = []
    # Only score the first answer token. Grouping and padding match across paths.
    for i in range(0, len(rows), engine.config.batch):
        batch = [(q, y[:1], s, k) for q, y, s, k in rows[i : i + engine.config.batch]]
        with engine._route(batch):
            if engine.backend == "mlx":
                z, _ = engine._forward(batch)
                a, b = rows[0][1][0], rows[1][1][0]
                import mlx.core as mx

                predicted.extend(mx.argmax(z[:, 0], axis=-1).tolist())
                delta = np.asarray(z[:, 0, a] - z[:, 0, b])
            else:
                import torch

                with torch.no_grad():
                    z, _ = engine._forward(batch)
                    a, b = rows[0][1][0], rows[1][1][0]
                    predicted.extend(z[:, 0].argmax(-1).tolist())
                    delta = (z[:, 0, a] - z[:, 0, b]).detach().cpu().numpy()
        result.extend(
            float(v) if row[1][0] == a else -float(v)
            for v, row in zip(delta, batch, strict=True)
        )
    m = np.asarray(result).reshape(-1, 2)
    if not np.isfinite(m).all():
        raise FloatingPointError("Nonfinite transfer margin")
    return m, np.asarray(predicted).reshape(-1, 2)


def _readout(target, margins, predicted):
    """Count full-vocabulary first tokens against both answer orders."""
    hit = (predicted == target).all(axis=1)
    outside = (predicted != target) & (predicted != target[:, ::-1])
    eligible = (margins > 0).all(axis=1)
    return hit, dict(
        both=int(hit.sum()),
        outside=int(outside.sum()),
        missed=int((eligible & ~hit).sum()),
    )


def _choice_profile(margins):
    """Each row holds the gold-vs-foil margins in the two orientations."""
    a, b = margins.T
    shared = (a + b) * 0.5
    offset = (a - b) * 0.5
    return dict(
        correct_signal=int((shared > 0).sum()),
        same_choice=int((((a > 0) & (b < 0)) | ((a < 0) & (b > 0))).sum()),
        wrong_both=int(((a < 0) & (b < 0)).sum()),
        tied_pairs=int(((a == 0) | (b == 0)).sum()),
        mean_signal=float(shared.mean()),
        mean_abs_offset=float(np.abs(offset).mean()),
    )


def transfer_check(engine, panels, *, records=None):
    """Compare conditional choice margins with actual deployment routing."""
    summaries = {}
    for name, rows in panels.items():
        with engine._original():
            before, first = _margins(engine, rows)
        after, last = _margins(engine, rows)
        target = np.asarray([r[1][0] for r in rows]).reshape(-1, 2)
        was, start = _readout(target, before, first)
        now, end = _readout(target, after, last)
        initial = (before > 0).all(1)
        current = (after > 0).all(1)
        from .layouts import observe

        summaries[name] = dict(
            exact=observe(
                engine, name, rows, target, before, after, first, last, records
            ),
            pairs=len(initial),
            initial=int(initial.sum()),
            both=int(current.sum()),
            lost=int((initial & ~current).sum()),
            gained=int((~initial & current).sum()),
            ties=int((after == 0).sum()),
            initial_ties=int((before == 0).sum()),
            before=_choice_profile(before),
            after=_choice_profile(after),
            readout=dict(
                before=start,
                after=end,
                gained=int((now & ~was).sum()),
                lost=int((was & ~now).sum()),
            ),
        )
    return summaries


def validate_transfer(report, cfg, check, count):
    check(("transfer" in report) == ("transfer_pairs" in report["work"]))
    if "transfer" not in report:
        check(cfg.transfer_guard == "margin")
        return
    panels = report["transfer"]
    check(not cfg.selective and isinstance(panels, dict) and 1 <= len(panels) <= 8)
    for name, r in panels.items():
        check(isinstance(name, str) and 0 < len(name.strip()) and len(name) <= 80)
        check(
            set(r) - {"readout", "exact"}
            == {
                "pairs",
                "initial",
                "both",
                "lost",
                "gained",
                "ties",
                "initial_ties",
                "before",
                "after",
            }
        )
        check(
            all(
                count(v)
                for k, v in r.items()
                if k not in ("before", "after", "readout", "exact")
            )
        )
        # Historical transfer panels reported conditional margins alone.
        if "readout" in r:
            q = r["readout"]
            check(set(q) == {"before", "after", "gained", "lost"})
            for stage, key in (("before", "initial"), ("after", "both")):
                v = q[stage]
                check(
                    set(v) == {"both", "outside", "missed"}
                    and all(count(x) for x in v.values())
                )
                check(v["missed"] <= r[key])
                check(
                    r[key] - v["missed"]
                    <= v["both"]
                    <= r[key] - v["missed"] + r[stage]["tied_pairs"]
                )
                check(v["missed"] <= v["outside"] <= 2 * (r["pairs"] - v["both"]))
            a, b = q["before"]["both"], q["after"]["both"]
            check(count(q["lost"]) and count(q["gained"]))
            check(q["lost"] <= a and q["gained"] <= r["pairs"] - a)
            check(b == a + q["gained"] - q["lost"])
            # Any conditional-vs-exact set change needs a miss or a tie.
            miss0, miss1 = q["before"]["missed"], q["after"]["missed"]
            extra0, extra1 = a - r["initial"] + miss0, b - r["both"] + miss1
            check(r["lost"] - miss0 - extra1 <= q["lost"] <= r["lost"] + extra0 + miss1)
            check(
                r["gained"] - miss1 - extra0
                <= q["gained"]
                <= r["gained"] + extra1 + miss0
            )
        if "transfer_guard" in report["settings"] or "exact" in r:
            from .layouts import check_joint

            check_joint(r, cfg, check, count)
        for stage, correct, ties in (
            ("before", r["initial"], r["initial_ties"]),
            ("after", r["both"], r["ties"]),
        ):
            v = r[stage]
            check(
                set(v)
                == {
                    "correct_signal",
                    "same_choice",
                    "wrong_both",
                    "tied_pairs",
                    "mean_signal",
                    "mean_abs_offset",
                }
            )
            check(
                all(
                    count(v[k])
                    for k in (
                        "correct_signal",
                        "same_choice",
                        "wrong_both",
                        "tied_pairs",
                    )
                )
            )
            check(
                all(
                    type(v[k]) in (int, float) and np.isfinite(v[k])
                    for k in ("mean_signal", "mean_abs_offset")
                )
            )
            check(v["mean_abs_offset"] >= 0)
            if v["mean_abs_offset"] == 0:
                check(v["same_choice"] == 0 and ties == 2 * v["tied_pairs"])
                check(v["correct_signal"] == correct)
            check(
                correct + v["same_choice"] + v["wrong_both"] + v["tied_pairs"]
                == r["pairs"]
            )
            check(correct <= v["correct_signal"] <= r["pairs"] - v["wrong_both"])
            check(v["tied_pairs"] <= ties <= 2 * v["tied_pairs"])
        check(1 <= r["pairs"] <= 128 and r["initial"] <= r["pairs"])
        check(r["lost"] <= r["initial"] and r["gained"] <= r["pairs"] - r["initial"])
        check(r["both"] == r["initial"] + r["gained"] - r["lost"])
        check(
            r["ties"] <= 2 * (r["pairs"] - r["both"])
            and r["initial_ties"] <= 2 * (r["pairs"] - r["initial"])
        )

    check(
        count(report["work"]["transfer_pairs"])
        and sum(r["pairs"] for r in panels.values()) == report["work"]["transfer_pairs"]
    )
