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
                    class_id=(
                        classes.setdefault(y, len(classes) + 1)
                        if name == "target"
                        else None
                    ),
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
    if cfg.format_objective != "off":
        f = report["format_audit"]
        if cfg.preserve_format and f["invalidated"]:
            reasons.append("lost valid answer format")
        if f["correct"] < f["pairs"] * cfg.min_pairs:
            reasons.append("all-format pair floor")
        if f["lost"]:
            reasons.append("lost all-format pairs")
    if cfg.selective:
        outside = report["unsupported"]
        if outside["activated"] > outside["n"] * cfg.max_false_activation:
            reasons.append("unsupported activation budget")
    if cfg.min_class_recall and any(
        c["correct"] < c["n"] * cfg.min_class_recall for c in report["classes"]
    ):
        reasons.append("class recall floor")
    for name, panel in report.get("transfer", {}).items():
        if not panel["initial"]:
            reasons.append("no transfer baseline for " + name)
        if panel["lost"]:
            reasons.append("lost transfer pairs on " + name)
        if "emission" in panel and cfg.transfer_guard != "margin":
            if panel["emission"]["lost"]:
                reasons.append("lost emitted first answers on " + name)
            if not panel["emission"]["initial"]:
                reasons.append("no emitted first baseline for " + name)
        for key in {"margin": (), "first": ("first",), "stopped": ("first", "stopped")}[
            cfg.transfer_guard
        ]:
            metric = panel["exact"][key]
            if metric["lost"]:
                reasons.append("lost " + key + " answers on " + name)
            if not metric["initial"]:
                reasons.append("no " + key + " baseline for " + name)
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
        train = r.get("training", {})
        from .signal import check_training

        check_training(train, cfg, check, finite)
        check(
            ("mastery" in r) == ("receiver_loss" in train) == bool(cfg.receiver_weight)
        )
        if cfg.receiver_weight:
            from .mastery import receiver_action

            q = r["mastery"]["teaching"]
            numbers(q, "pairs", "both", "correct")
            numbers(d, "lesson_pairs")
            check(r["mastery"]["next"] == (r["mastery"]["action"] if r["promoted"] else "preserve"))
            check(
                1 <= q["pairs"] == d["lesson_pairs"] <= 2048
                and 2 * q["both"] <= q["correct"] <= q["pairs"] + q["both"]
            )
            check(finite(train["receiver_loss"]) and train["receiver_loss"] >= 0)
            check(
                r["mastery"]["action"] == receiver_action(q, r["candidate"]["target"])
            )
        from .invariant import check_receipt

        check_receipt(train, cfg, check, finite)
        check(("curriculum" in train) == (cfg.curriculum != "off"))
        if cfg.curriculum != "off":
            g = train["curriculum"]
            numbers(g, "distinct", "stages", "dimension", "pairs")
            check(
                1 <= g["dimension"] <= 16
                and 1 <= g["stages"] <= min(100, g["pairs"])
                and 1 <= g["pairs"] <= 2048
            )
            check(g["distinct"] == min(g["pairs"], cfg.steps * cfg.batch // 2))
            check(g["target"] in ("sum", "answer"))
            check(
                all(
                    finite(g[k]) and -1e-5 <= g[k] <= 1.00001
                    for k in ("alignment", "loss")
                )
            )
            if cfg.curriculum == "intrinsic":
                check(math.isclose(g["alignment"] + g["loss"], 1.0, abs_tol=1e-5))
            elif cfg.curriculum in ("shuffle", "staged"):
                check(g["loss"] == 0.0)
        if "practice" in train:
            practice = train["practice"]
            numbers(practice, "draws", "distinct")
            check(
                practice["distinct"] <= min(s["archive"], practice["draws"])
                and practice["draws"] <= cfg.steps * cfg.batch
            )
            check(bool(practice["distinct"]) == bool(practice["draws"]))
            if cfg.rehearsal != "legacy":
                a = train["rehearsal"]
                check(
                    practice
                    == dict(draws=a["archive_rows"], distinct=a["distinct_rows"])
                )
        check(("rehearsal" in train) == (cfg.rehearsal != "legacy"))
        if cfg.rehearsal != "legacy":
            a = train["rehearsal"]
            numbers(
                a,
                "eligible_pairs",
                "lesson_rows",
                "archive_rows",
                "distinct_rows",
                "peak_reuse",
                "retry_rows",
                "returned_pairs",
                "weak_pairs",
                "observed_pairs",
            )
            n, unique, peak = a["archive_rows"], a["distinct_rows"], a["peak_reuse"]
            check(
                a["pairing"] in ("declared", "inferred")
                and 2 * a["eligible_pairs"] <= s["archive"]
            )
            check(
                n + a["lesson_rows"] == cfg.batch * cfg.steps
                and n % 2 == 0
                and n <= 2 * (cfg.batch // 4) * cfg.steps
            )
            check(a["retry_rows"] <= min(n, s["frontier"] * peak))
            check(
                unique <= min(n, s["archive"])
                and peak <= min(n, cfg.steps)
                and n <= unique * peak
            )
            check(not n or peak + unique - 1 <= n)
            limit = min(a["eligible_pairs"], cfg.batch // 4) * cfg.steps
            if cfg.rehearsal == "uniform":
                check(
                    n == 2 * min(s["archive"] // 2, cfg.batch // 4) * cfg.steps
                    and not a["returned_pairs"]
                )
            else:
                check(
                    unique % 2 == 0
                    and unique <= 2 * a["eligible_pairs"]
                    and n // 2 + a["returned_pairs"] == limit
                )
                check(cfg.rehearsal == "adaptive" or a["returned_pairs"] == 0)
            check(
                a["weak_pairs"]
                <= a["observed_pairs"]
                == (cfg.steps * (cfg.batch // 2) if cfg.rehearsal == "adaptive" else 0)
            )
        if cfg.step_projection and "training" in r:
            p = train["projection"]
            numbers(p, "contractions")
            check(
                p["contractions"] <= cfg.steps and finite(p["peak"]) and p["peak"] >= 0
            )
            check((p["peak"] > cfg.max_relative) == bool(p["contractions"]))
            check(
                finite(r["relative"])
                and 0 <= r["relative"] <= min(cfg.max_relative, p["peak"])
            )
        else:
            check("projection" not in train)
        if cfg.project and "training" in r:
            raw = r["proposed_relative"]
            check(
                finite(raw)
                and raw >= 0
                and finite(r["relative"])
                and r["relative"] >= 0
            )
            expected = 0.99 * cfg.max_relative if raw > cfg.max_relative else raw
            check(math.isclose(expected, r["relative"], rel_tol=1e-4))
        else:
            check("proposed_relative" not in r)
        if r["promoted"] and "relative" in r:
            check(finite(r["relative"]) and 0 <= r["relative"] <= cfg.max_relative)
        scores(r["candidate"], d["baseline"])
        scores(r["retained"], d["baseline"])
        if r["promoted"]:
            check(r["candidate"]["target"]["correct"] > previous["target"]["correct"])
            check(r["candidate"]["target"]["both"] >= previous["target"]["both"])
            check(
                all(k == "target" or not x["lost"] for k, x in r["candidate"].items())
            )
            check(not cfg.preserve_target or not r["candidate"]["target"]["lost"])
            previous = r["candidate"]
        check(previous == r["retained"])
    check(
        total == d["work"]["candidates"]
        and d["work"]["updates"] <= cfg.rounds * cfg.steps
    )
    if cfg.rehearsal != "legacy":
        check(d["work"]["updates"] == cfg.rounds * cfg.steps)
    from .guide import validate_guidance

    validate_guidance(d, cfg, check, count)
    from .predictive import validate_transfer

    validate_transfer(d, cfg, check, count)
    from .layouts import validate_development

    validate_development(d, check, count)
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
    from .invariant import check_joint_audit

    check_joint_audit(d, cfg, check, count)
    reasons = release_reasons(audit, cfg) + extra_reasons(d, cfg)
    if not any(r["promoted"] for r in d["rounds"]):
        reasons.append("no promoted branch")
    check(d["reasons"] == reasons and d["accepted"] == (not reasons))
    return cfg
