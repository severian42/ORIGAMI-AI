"""Portable, bounded score checks and private per-prompt evidence."""

import hashlib
import json
import math


def digest_report(report):
    raw = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def class_scores(rows, pred, flags):
    # Anonymous class numbers in first-occurrence order, never raw answers.
    counts = {}
    for row, answer, on in zip(rows, pred, flags, strict=True):
        item = counts.setdefault(row[2], dict(n=0, correct=0, on=0))
        item["n"] += 1
        item["correct"] += int(answer == row[2])
        item["on"] += int(on)
    return list(counts.values())


def records_for(tests, base, final, forced, flags):
    out = []
    classes = {}
    for name, rows in tests.items():
        for q, b, a, f, on in zip(
            rows, base[name], final[name], forced[name], flags[name], strict=True
        ):
            y = q["answer"].strip()
            out.append(
                dict(
                    panel=name,
                    prompt=q["prompt"],
                    expected=y,
                    pair=q.get("pair"),
                    class_id=classes.setdefault(y, len(classes) + 1)
                    if name == "target"
                    else None,
                    original=b,
                    deployed=a,
                    forced=f,
                    routed=on,
                    lost=b == y != a,
                    gained=b != y == a,
                    action=("review" if not a else "answer" if on else "base"),
                )
            )
    return out


def extra_reasons(report, cfg):
    reasons = []
    if cfg.selective:
        outside = report["unsupported"]
        if outside["activated"] > outside["n"] * cfg.max_false_activation:
            reasons.append("unsupported activation budget")
    if cfg.min_class_recall and any(
        c["correct"] < c["n"] * cfg.min_class_recall for c in report["classes"]
    ):
        reasons.append("class recall floor")
    return reasons


def validate_report(data):
    """Check structural and numerical consistency. Does not authenticate origin."""
    try:
        return _validate(data)
    except (
        KeyError,
        AttributeError,
        TypeError,
        IndexError,
        ValueError,
        OverflowError,
    ) as exc:
        raise ValueError("Inconsistent Evolve audit") from exc


def _validate(d):
    from .engine import EvolveConfig, release_reasons

    def check(ok):
        if not ok:
            raise ValueError("Invalid evidence")

    def count(x):
        return type(x) is int and 0 <= x < 2**53

    def numbers(row, *keys):
        check(all(count(row[k]) for k in keys))

    def finite(x):
        return type(x) in (int, float) and math.isfinite(x)

    check(d["schema"] == "origami.evolve.v1")
    cfg = EvolveConfig(**d["settings"])
    if "predictions_sha256" in d:
        import re

        check(re.fullmatch("[0-9a-f]{64}", d["predictions_sha256"]))
    names = d["baseline"].keys()
    check(
        "target" in names
        and 2 <= len(names) <= 16
        and all(0 < len(k.strip()) and len(k) <= 80 for k in names)
    )
    numbers(d, "parameters", "questions")
    check(
        d["parameters"]
        and 1 <= d["questions"] <= 1024
        and finite(d["fit_seconds"])
        and d["fit_seconds"] >= 0
    )
    numbers(d["work"], "updates", "candidates")

    def scores(panel, ref=None):
        check(panel.keys() == names)
        for key, x in panel.items():
            numbers(
                x,
                "correct",
                "n",
                "initial",
                "lost",
                "gained",
                "changed",
                "pairs",
                "both",
            )
            n, b, a = x["n"], x["initial"], x["correct"]
            check(0 < n <= 1024 and b <= n and x["lost"] <= b and x["gained"] <= n - b)
            check(b - x["lost"] + x["gained"] == a <= n)
            check(x["lost"] + x["gained"] <= x["changed"] <= n - b + x["lost"])
            p = x["pairs"]
            check(
                2 * p <= n
                and x["both"] <= p
                and 2 * x["both"] <= a
                and a - x["both"] <= n - p
            )
            if "initial_pairs" in x or "lost_pairs" in x:
                numbers(x, "initial_pairs", "lost_pairs")
                i, l = x["initial_pairs"], x["lost_pairs"]
                check(
                    l <= min(x["lost"], i)
                    and i <= p
                    and 2 * i <= b
                    and b - i <= n - p
                    and i - l <= x["both"] <= i - l + x["gained"]
                )
            if ref is not None:
                check(
                    all(
                        x.get(k) == ref[key].get(k)
                        for k in ("initial", "n", "pairs", "initial_pairs")
                    )
                )

    scores(d["baseline"])
    check(all(x["changed"] == 0 for x in d["baseline"].values()))
    check(isinstance(d["rounds"], list) and len(d["rounds"]) == cfg.rounds)
    previous = d["baseline"]
    total = 0
    for i, r in enumerate(d["rounds"], 1):
        check(
            type(r["round"]) is int and r["round"] == i and type(r["promoted"]) is bool
        )
        check(
            isinstance(r["reasons"], list)
            and all(isinstance(s, str) and len(s) < 256 for s in r["reasons"])
            and r["promoted"] == (not r["reasons"])
        )
        s = r["search"]
        numbers(s, "archive", "frontier")
        c = s["counts"]
        check(
            s["frontier"] <= s["archive"] <= d["questions"]
            and all(count(v) for v in c.values())
        )
        check(
            (d["questions"] if cfg.candidates else 0)
            <= c["generated"]
            <= d["questions"] * cfg.candidates
        )
        check(c.get("recovered", 0) + c.get("greedy_correct", 0) <= d["questions"])
        total += c["generated"]
        scores(r["candidate"], d["baseline"])
        scores(r["retained"], d["baseline"])
        if r["promoted"]:
            check(r["candidate"]["target"]["correct"] > previous["target"]["correct"])
            check(r["candidate"]["target"]["both"] >= previous["target"]["both"])
            check(
                all(k == "target" or not x["lost"] for k, x in r["candidate"].items())
            )
            previous = r["candidate"]
        check(previous == r["retained"])
    check(
        total == d["work"]["candidates"]
        and d["work"]["updates"] <= cfg.rounds * cfg.steps
    )
    audit = d["audit"]
    scores(audit)
    check(
        type(d["accepted"]) is bool
        and d["identifier"] == d["rounds"][-1]["identifier"]
        and isinstance(d["identifier"], str)
        and len(d["identifier"]) == 64
    )
    check(("forced" in d) == cfg.scoped == ("routed" in d))
    if cfg.scoped:
        scores(d["forced"], audit)
        check(d["routed"].keys() == names)
        for k, n in d["routed"].items():
            check(count(n) and n <= audit[k]["n"])
    t = audit["target"]
    if "selective" in d["settings"] or "classes" in d:
        cs = d["classes"]
        check(isinstance(cs, list) and 1 <= len(cs) <= t["n"])
        for c in cs:
            numbers(c, "n", "correct", "on")
            check(
                c["n"] > 0
                and max(c["correct"], c["on"]) <= c["n"]
                and (not cfg.selective or c["correct"] <= c["on"])
            )
        check(all(sum(c[k] for c in cs) == t[k] for k in ("n", "correct")))
        check(
            sum(c["on"] for c in cs)
            == (d["routed"]["target"] if cfg.scoped else t["n"])
        )
    check(("unsupported" in d) == cfg.selective == ("boundary" in d))
    if cfg.selective:
        b, u = d["boundary"], d["unsupported"]
        numbers(b, "positive", "negative", "calibration", "calibration_on")
        check(
            finite(b["threshold"])
            and 1 <= b["positive"] <= 512
            and 1 <= b["negative"] <= 256
            and 1 <= b["calibration"] <= 256
            and b["calibration_on"] <= b["calibration"] * cfg.max_false_activation
        )
        numbers(u, "n", "activated", "answered", "forced_answers")
        check(
            0 < u["n"] <= 1024
            and u["answered"] <= u["activated"] <= u["n"]
            and u["answered"] <= u["forced_answers"] <= u["n"]
        )
    reasons = release_reasons(audit, cfg) + extra_reasons(d, cfg)
    if not any(r["promoted"] for r in d["rounds"]):
        reasons.append("no promoted branch")
    check(d["reasons"] == reasons and d["accepted"] == (not reasons))
    return cfg
