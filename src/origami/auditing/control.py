"""Finite, local controllability of a specified answer margin. No parameter updates."""

from dataclasses import dataclass, asdict
import numpy as np
from ..portable.agent import _prompt, _label_ids, _contrast
from .verify import require


@dataclass(frozen=True)
class Receiver:
    """A candidate to favor, minimum improvement and allowable protected interference in logits."""

    target: str
    min_gain: float = 0.05
    max_interference: float = 0.10

    def __post_init__(self):
        require(isinstance(self.target, str) and self.target.strip(), "receiver target")
        for x in (self.min_gain, self.max_interference):
            require(
                type(x) in (int, float) and np.isfinite(x) and x >= 0,
                "nonnegative finite tolerance",
            )


def margin(scores, index):
    return float(scores[index] - np.max(np.delete(scores, index)))


def check_receiver(result, receiver):
    require(isinstance(receiver, Receiver), "expected Receiver")
    t = result.trace
    if "scores" not in t or not t["edited"]:
        return dict(status="unmeasured")
    i = t["candidates"].index(receiver.target)
    original = np.asarray(t["scores"][0])
    changed = original + np.asarray(t["effect"])
    before = margin(original, i)
    after = margin(changed, i)
    report = dict(
        target=receiver.target,
        before=before,
        after=after,
        gain=after - before,
        reached=after > 0 and after - before >= receiver.min_gain,
        status="reported",
    )
    if result._evidence:
        m, a, _ = result._evidence
        ids = m["labels"]

        def read(tag):
            return margin(a[tag + "_logits"][ids].astype(float), i)

        opposite = read("reverse")
        report.update(
            status="measured" if not result._legacy else "legacy_unchecked_reverse",
            opposite=opposite,
            odd_response=(after - opposite) / 2,
            even_response=(after + opposite) / 2 - before,
            beats_opposite=after > opposite,
        )
    return report


@dataclass(frozen=True)
class ControlReport:
    action: str
    reason: str
    receiver: Receiver
    profile: str
    sites: tuple
    trials: tuple
    selected: dict | None
    checks: tuple
    work: dict

    def inspect(self):
        return asdict(self)

    def visualize(self, path=None):
        from .view import control_view

        return control_view(self, path)


def control(s, question, choices, receiver, verify_on, protect, strengths):
    """Select on one prompt only. Test a single frozen intervention on unseen views."""
    import time

    start = time.perf_counter()
    initial = s.work
    require(isinstance(receiver, Receiver), "expected Receiver")
    require(
        isinstance(choices, (list, tuple))
        and 2 <= len(choices) <= 4
        and all(
            isinstance(x, str)
            and x.strip()
            and len(x) <= 512
            and "\n" not in x
            and "\r" not in x
            for x in choices
        )
        and len(set(x.strip().casefold() for x in choices)) == len(choices),
        "give 2 to 4 distinct choices",
    )
    target = choices.index(receiver.target)
    require(
        isinstance(protect, (list, tuple)) and len(protect) <= 4,
        "at most four protected questions",
    )
    prompts = [question, verify_on, *protect]
    require(
        all(isinstance(q, str) and q.strip() and len(q) <= 4096 for q in prompts)
        and len({" ".join(q.casefold().split()) for q in prompts}) == len(prompts),
        "supply distinct prompts",
    )
    require(
        isinstance(strengths, (tuple, list))
        and 1 <= len(strengths) <= 4
        and all(type(x) in (int, float) and 0 < x <= 0.16 for x in strengths),
        "one to four strengths in (0, .16]",
    )
    k = len(choices)
    ids = _label_ids(s)[:k]

    def tokens(q, i=0):
        return s._ids(_prompt(q, list(choices[i:]) + list(choices[:i])))

    views = [tokens(question, i) for i in range(k)]
    null = [tokens("...", i) for i in range(k)]
    tests = [("transfer", tokens(verify_on, i), i) for i in range(k)]
    tests.extend(("protected", tokens(q), 0) for q in protect)

    def observe(rows):
        h = []
        for x in rows:
            states, _, _ = s._run(x, measure=True, positions=[-1])
            h.append(np.stack([states[j][0] for j in s.layers]))
        return np.array(h, float)

    task, empty = observe(views), observe(null)

    def read(x, op=None):
        return s._run(x, edit=op)[1]

    def scores(z, rot=0):
        return np.roll(z[ids].astype(float), rot)

    def replay(x, z):
        if not np.array_equal(z, read(x)):
            raise ArithmeticError("Control failed clean replay")

    clean = read(views[0])
    base = margin(scores(clean), target)
    sites = []
    trials = []
    feasible = []
    checks = []

    def finish(action, reason, selected=None):
        work = {n: v - initial[n] for n, v in s.work.items()}
        work["seconds"] = time.perf_counter() - start
        return ControlReport(
            action,
            reason,
            receiver,
            s.profile,
            tuple(sites),
            tuple(trials),
            selected,
            tuple(checks),
            work,
        )

    try:
        for i, layer in enumerate(s.layers):
            _, d, _, mag, ret = _contrast(task[:, i : i + 1], empty[:, i : i + 1])
            sites.append(
                dict(block=layer, contrast=float(mag[0]), retained=float(ret[0]))
            )
            if mag[0] < 1e-6:
                continue
            for strength in sorted(set(strengths)):
                pair = []
                for g in (-strength, strength):
                    op = (layer, (d * g).astype(np.float32))
                    changed = read(views[0], op)
                    value = margin(scores(changed), target)
                    pair.append(
                        (
                            op,
                            dict(
                                block=layer,
                                strength=g,
                                before=base,
                                after=value,
                                gain=value - base,
                            ),
                        )
                    )
                for j, (op, t) in enumerate(pair):
                    t["opposite"] = pair[1 - j][1]["after"]
                    t["slope"] = (t["after"] - t["opposite"]) / (2 * t["strength"])
                    t["feasible"] = (
                        t["after"] > max(0.0, t["opposite"], base)
                        and t["gain"] >= receiver.min_gain
                    )
                    trials.append(t)
                    if t["feasible"]:
                        feasible.append((op, t))
    finally:
        replay(views[0], clean)
    if not feasible:
        return finish("preserve", "no_measured_solution")
    # Never optimize on the validation prompt or protections. No second attempt.
    op, best = min(
        feasible, key=lambda p: (abs(p[1]["strength"]), -p[1]["gain"], p[0][0])
    )
    for kind, x, rot in tests:
        baseline = read(x)
        try:
            z = scores(baseline, rot)
            after = scores(read(x, op), rot)
            opposite = scores(read(x, (op[0], -op[1])), rot)
            a = margin(z, target)
            b = margin(after, target)
            rev = margin(opposite, target)
            disturbance = float(np.ptp(after - z))
            if kind == "transfer":
                passed = b > max(0.0, a, rev) and b - a >= receiver.min_gain
            else:
                passed = (
                    np.argmax(z) == np.argmax(after)
                    and disturbance <= receiver.max_interference
                )
            checks.append(
                dict(
                    kind=kind,
                    rotation=rot,
                    before=a,
                    after=b,
                    opposite=rev,
                    interference=disturbance,
                    passed=bool(passed),
                )
            )
        finally:
            replay(x, baseline)
    if not all(t["passed"] for t in checks):
        return finish("preserve", "transfer_or_protection_failed", best)
    return finish("verified", "passed_declared_checks", best)
