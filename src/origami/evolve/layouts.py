"""Per-layout evidence. The public joint histogram has no texts, IDs or token values."""

from collections import Counter

import numpy as np


def _transition(a, b):
    return dict(
        initial=int(a.sum()),
        correct=int(b.sum()),
        lost=int((a & ~b).sum()),
        gained=int((~a & b).sum()),
    )


def _paired(a, b):
    return dict(**_transition(a, b), pairs=_transition(a.all(1), b.all(1)))


def summarize(histogram, pairs, stopped):
    # One bit per orientation for positive margin, first-token hit, stopped hit.
    # Keep cross-stage outcomes joint so aggregate churn can be independently checked.
    width = 12 if stopped else 8
    if not isinstance(histogram, dict) or not 1 <= len(histogram) <= pairs <= 128:
        raise ValueError("Invalid transfer histogram")
    values = []
    for key, n in histogram.items():
        if (
            not isinstance(key, str)
            or len(key) != width
            or set(key) - set("01")
            or type(n) != int
            or not 1 <= n <= pairs - len(values)
        ):
            raise ValueError("Invalid transfer pattern")
        values.extend([[v == "1" for v in key]] * n)
    if len(values) != pairs:
        raise ValueError("Incomplete transfer histogram")
    a, b = np.asarray(values).reshape(pairs, 2, -1, 2).transpose(1, 0, 2, 3)
    out = dict(first=_paired(a[:, 1], b[:, 1]))
    if stopped:
        out["stopped"] = _paired(a[:, 2], b[:, 2])
    before = a[:, 0].all(1)
    after = b[:, 0].all(1)
    return (
        out,
        _transition(before, after),
        [int((x[:, 0].all(1) & ~x[:, 1].all(1)).sum()) for x in (a, b)],
    )


class Paths(list):
    """Capture actual decode batch shapes and argmax precision beside the paths."""

    def __init__(self):
        super().__init__()
        self.batches = {}

    def batch(self, indices, width, dtype):
        for i in indices:
            self.batches[i] = [len(indices), width, str(dtype)]

    def attach(self, row, side, i):
        row[side + "_emitted_token"] = int(self[i][0])
        row[side + "_decode"] = self.batches[i]
        row[side + "_stopped"] = row[side] is not None


def emissions(rows):
    # Count mismatches between separate forwards, never infer text from an argmax.
    hits = []
    mismatches = near_ties = 0
    stops = {}
    for side in ("original", "candidate"):
        hits.append(
            np.array([v[side + "_emitted_token"] == v["expected_token"] for v in rows])
        )
        stops[side] = sum(v[side + "_stopped"] for v in rows)
        mismatches += sum(
            v[side + "_scored_token"] != v[side + "_emitted_token"] for v in rows
        )
        near_ties += sum(abs(v[side + "_margin"]) <= 0.1 for v in rows)
    return dict(
        **_transition(*hits), mismatches=mismatches, near_ties=near_ties, stops=stops
    )


def observe(engine, name, rows, target, before, after, first, last, records):
    stopped = engine.config.transfer_guard == "stopped"

    def views(m, p, t):
        v = [m > 0, p == target]
        if stopped:
            v.append(
                np.array([r[2] == s for r, s in zip(rows, t, strict=True)]).reshape(
                    -1, 2
                )
            )
        return v

    old = new = None
    trace = engine.config.transfer_guard != "margin"
    start = Paths()
    end = Paths()
    if trace:
        with engine._original():
            old = engine._decode(rows, paths=start)
        new = engine._decode(rows, paths=end)
    signals = views(before, first, old) + views(after, last, new)
    h = dict(
        Counter(
            "".join(str(int(i)) for i in bits)
            for bits in np.concatenate(signals, axis=1)
        )
    )
    summary, _, _ = summarize(h, len(target), stopped)
    local = []
    if records is not None or trace:
        flags = (
            engine._switches(rows).tolist()
            if engine.config.scoped
            else [True] * len(rows)
        )
        for i, (prompt, y, answer, pair) in enumerate(rows):
            j, k = divmod(i, 2)
            rec = dict(
                panel="transfer",
                layout=name,
                pair=pair,
                order=k,
                routed=bool(flags[i]),
                expected=answer,
                expected_token=y[0],
                original_margin=float(before[j, k]),
                candidate_margin=float(after[j, k]),
                original_scored_token=int(first[j, k]),
                candidate_scored_token=int(last[j, k]),
            )
            batch = engine.config.batch
            group = rows[i // batch * batch : i // batch * batch + batch]
            rec["score_batch"] = [
                len(group),
                max(
                    17 if engine.backend == "mlx" else 0, max(len(r[0]) for r in group)
                ),
                "float32",
            ]
            if trace:
                rec.update(original=old[i], candidate=new[i])
                start.attach(rec, "original", i)
                end.attach(rec, "candidate", i)
            local.append(rec)
    if records is not None:
        records.extend(local)
    return dict(
        exact=dict(patterns=h, **summary),
        **(dict(emission=emissions(local)) if trace else {}),
    )


def check_joint(panel, cfg, check, count):
    if "emission" in panel:
        em = panel["emission"]
        n = 2 * panel["pairs"]
        check(cfg.transfer_guard != "margin")
        check(
            set(em)
            == {
                "initial",
                "correct",
                "lost",
                "gained",
                "mismatches",
                "near_ties",
                "stops",
            }
        )
        check(set(em["stops"]) == {"original", "candidate"})
        check(all(count(v) and v <= n for v in em["stops"].values()))
        for k, v in em.items():
            if k != "stops":
                check(
                    count(v) and v <= (2 * n if k in ("mismatches", "near_ties") else n)
                )
        check(
            em["lost"] <= em["initial"]
            and em["gained"] <= n - em["initial"]
            and em["initial"] - em["lost"] + em["gained"] == em["correct"]
        )
        scored = panel["exact"]["first"]
        check(
            sum(abs(scored[k] - em[k]) for k in ("initial", "correct"))
            <= em["mismatches"]
        )
    exact = panel["exact"]
    stopped = cfg.transfer_guard == "stopped"
    value, conditional, missed = summarize(exact["patterns"], panel["pairs"], stopped)

    def equal(a, b):
        if isinstance(b, dict):
            return (
                isinstance(a, dict)
                and a.keys() == b.keys()
                and all(equal(a[k], v) for k, v in b.items())
            )
        return count(a) and a == b

    check(equal({k: x for k, x in exact.items() if k != "patterns"}, value))

    def matches(dd, start, end, lost, gained):
        check(dd == dict(initial=start, correct=end, lost=lost, gained=gained))

    matches(
        conditional, panel["initial"], panel["both"], panel["lost"], panel["gained"]
    )
    q = panel["readout"]
    matches(
        value["first"]["pairs"],
        q["before"]["both"],
        q["after"]["both"],
        q["lost"],
        q["gained"],
    )
    check(missed == [q["before"]["missed"], q["after"]["missed"]])
    for side, key in (("before", "initial"), ("after", "correct")):
        check(q[side]["outside"] <= 2 * panel["pairs"] - value["first"][key])
        # A first-token win without a positive margin needs an A/B tie.
        # A strict positive margin with a first-token miss needs an outside token.
        off = 0 if side == "before" else (6 if stopped else 4)
        partial = ties_needed = outside_needed = 0
        for pattern, weight in exact["patterns"].items():
            c = pattern[off : off + 2]
            h = pattern[off + 2 : off + 4]
            partial += weight * (c.count("1") == 1)
            ties_needed += weight * sum(x == "0" and y == "1" for x, y in zip(c, h))
            outside_needed += weight * sum(x == "1" and y == "0" for x, y in zip(c, h))
        profile = panel[side]
        check(
            profile["same_choice"]
            <= partial
            <= profile["same_choice"] + profile["tied_pairs"]
        )
        check(ties_needed <= panel["initial_ties" if side == "before" else "ties"])
        check(outside_needed <= q[side]["outside"])


def compare_development(engine, panels, baseline):
    """Hold out alternate wording during fit. Never inspect final transfer rows here."""
    response = engine._measure(panels)
    out = {}
    for name, rows in panels.items():

        def hits(pred):
            return np.asarray(
                [s == row[2] for s, row in zip(pred[name], rows, strict=True)]
            ).reshape(-1, 2)

        out[name] = dict(n=len(rows), **_paired(hits(baseline), hits(response)))
    return out, response


def validate_development(report, check, count):
    previous = {}
    for i, round_ in enumerate(report["rounds"]):
        rows = round_.get("development", {})
        check(
            isinstance(rows, dict)
            and len(rows) <= 8
            and (not i or previous.keys() == rows.keys())
        )
        for name, stats in rows.items():
            check(
                isinstance(name, str)
                and 0 < len(name) <= 80
                and count(stats["n"])
                and 2 <= stats["n"] <= 256
                and stats["n"] % 2 == 0
            )
            n = stats["n"]
            for s, total in [(stats, n), (stats["pairs"], n // 2)]:
                check(
                    all(count(s[k]) for k in ("initial", "correct", "lost", "gained"))
                )
                check(
                    s["lost"] <= s["initial"] <= total
                    and s["gained"] <= total - s["initial"]
                )
                check(s["correct"] == s["initial"] - s["lost"] + s["gained"])
            for k in ("initial", "correct"):
                check(2 * stats["pairs"][k] <= stats[k] <= n // 2 + stats["pairs"][k])
            check(
                stats["pairs"]["lost"] <= stats["lost"]
                and stats["pairs"]["gained"] <= stats["gained"]
            )
            if i:
                check(
                    (n, stats["initial"], stats["pairs"]["initial"]) == previous[name]
                )
            if round_["promoted"]:
                check(stats["lost"] == 0)
            key = "correct" if round_["promoted"] else "initial"
            previous[name] = (n, stats[key], stats["pairs"][key])
