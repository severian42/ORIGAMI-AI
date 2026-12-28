"""Read-only decision, readiness and cost views over the private event ledger."""

from fractions import Fraction
from math import ceil

from ..continual import harm
from ..job import _name

POLICY = "single/1"


def cutoff(n, minimum, legacy=False):
    return ceil(n * (minimum if legacy else Fraction(str(minimum))))


def eligible(report, cfg, legacy=False):
    return all(
        report[k] >= cutoff(n, cfg[setting], legacy)
        for k, n, setting in (
            ("correct", report["n"], "min_accuracy"),
            ("both", report["n"] // 2, "min_pairs"),
        )
    )


def names(required):
    if (
        not isinstance(required, (tuple, list))
        or not required
        or not all(_name(s) for s in required)
        or len(set(required)) != len(required)
    ):
        raise ValueError("Supply a nonempty list of distinct required skill names")
    return list(required)


def coverage(active, entries, required):
    fields = {}
    for name in names(required):
        attempts = [(k, e) for k, e in entries.items() if e["skill"] == name]
        key = active.get(name)
        latest, event = attempts[-1] if attempts else (None, {})
        parents = event.get("qualification", {}).get("dependencies")
        if parents is None and event.get("mastery"):
            parents = [event["mastery"]["parent"]] if event["mastery"]["parent"] else []
        if key:
            status = "active"
        elif not attempts:
            status = "missing"
        elif any(e["approved"] for _, e in attempts):
            status = "disabled"
        else:
            status = "blocked"
        fields[name] = dict(
            status=status,
            revision=key,
            latest=latest,
            latest_reasons=event.get("reasons", []),
            blocked_at_attempt=(
                None
                if parents is None
                else [p for p in parents if p not in event["depends"]]
            ),
            unavailable_dependencies=(
                None if parents is None else [p for p in parents if p not in active]
            ),
        )
    count = sum(k in active for k in fields)
    return dict(
        ready=count == len(fields), available=count, required=len(fields), fields=fields
    )


def enforce(active, entries, required):
    if required is None:
        return
    report = coverage(active, entries, required)
    missing = [
        f"{k} ({d['status']})" for k, d in report["fields"].items() if not d["revision"]
    ]
    if missing:
        raise ValueError("Required skills unavailable: " + ", ".join(missing))


def outcome(score, i):
    if score["flags"][i]:
        return "correct"
    return "withheld" if score["outputs"][i] is None else "wrong"


def transitions(before, after):
    matrix = {
        a: {b: 0 for b in ("correct", "wrong", "withheld")}
        for a in ("correct", "wrong", "withheld")
    }
    rows = []
    for i in range(after["n"]):
        a, b = outcome(before, i), outcome(after, i)
        matrix[a][b] += 1
        rows.append(
            dict(
                pair=i // 2 + 1,
                row=i + 1,
                before=a,
                after=b,
                changed=before["outputs"][i] != after["outputs"][i],
            )
        )
    return dict(
        matrix=matrix,
        rows=rows,
        fixed=after["correct"] - matrix["correct"]["correct"],
        lost=before["correct"] - matrix["correct"]["correct"],
        new_wrong=matrix["withheld"]["wrong"] + matrix["correct"]["wrong"],
        wrong=sum(d["wrong"] for d in matrix.values()),
        withheld=after["unavailable"],
        changed=sum(r["changed"] for r in rows),
    )


def paired(entries):
    for key, e in entries.items():
        for source in ("baseline", "incumbent"):
            if e.get(source):
                for r in transitions(e[source], e["candidate"])["rows"]:
                    i = r["row"] - 1
                    yield dict(
                        revision=key,
                        skill=e["skill"],
                        approved=e["approved"],
                        reference=source,
                        previous_output=e[source]["outputs"][i],
                        candidate_output=e["candidate"]["outputs"][i],
                        **r,
                    )


def gates(event, cfg):
    """Describe the same comparisons made by the decision code, including legacy runs."""
    c = event["candidate"]
    training = event["training"]
    dev = event["reader_dev"] if event["method"] == "receiver" else training["dev"]
    q = event.get("qualification", {})
    checks = {}

    def check(name, actual, total, op, limit, **more):
        passed = None
        if limit is not None and actual is not None:
            passed = {
                ">": actual > limit,
                ">=": actual >= limit,
                "<=": actual <= limit,
            }[op]
        checks[name] = dict(
            actual=actual, total=total, operator=op, limit=limit, passed=passed, **more
        )

    for label, score in [("development", dev), ("qualification", c)]:
        for field, den, threshold in [
            ("correct", score["n"], "min_accuracy"),
            ("both", score["n"] // 2, "min_pairs"),
        ]:
            check(
                f"{label}_{field}",
                score[field],
                den,
                ">=",
                cutoff(den, cfg[threshold], not q),
                fraction=cfg[threshold],
            )
    for source in ("baseline", "incumbent"):
        base = event.get(source)
        if not base:
            continue
        lost = [
            i // 2 + 1
            for i, (a, b) in enumerate(zip(base["flags"], c["flags"], strict=True))
            if a and not b
        ]
        check(source + "_correct", c["correct"], c["n"], ">", base["correct"])
        check(source + "_pairs", c["both"], c["n"] // 2, ">=", base["both"])
        check(
            source + "_lost",
            len(lost),
            base["correct"],
            "<=",
            cfg["max_lost"],
            pairs=sorted(set(lost)),
        )
    kind = q.get("kind", event["verifier"])
    check("harm", harm({"verifier": kind}, c), c["n"], "<=", cfg["max_harm"], kind=kind)
    correct = q.get("protected_flags")
    total = None if correct is None else sum(correct)
    check("protected_correct", total, len(event["protected"]), ">", 0)
    check(
        "forced_loss",
        event["forced_loss"],
        total,
        "<=",
        cfg["max_forced_loss"],
        pairs=(
            None
            if correct is None
            else sorted(
                {
                    i // 2 + 1
                    for i, ok in enumerate(correct)
                    if ok and event["protected"][i] != event["forced"][i]
                }
            )
        ),
    )
    if event["method"] == "native":
        check("effective_norm", training["effective_norm"], None, ">", 0)
    if event.get("mastery"):
        m = event["mastery"]
        check(
            "complete_families",
            m["counts"]["complete"],
            len(m["families"]),
            ">=",
            m["required"],
        )
    parents = q.get("dependencies")
    if parents is not None:
        check(
            "dependencies",
            len(event["depends"]),
            len(parents),
            ">=",
            len(parents),
            missing=[p for p in parents if p not in event["depends"]],
        )
    return checks


def details(e, cfg):
    c = e["candidate"]
    change = transitions(e["baseline"], c)
    rows = change.pop("rows")
    change["problem_pairs"] = sorted(
        {r["pair"] for r in rows if r["after"] != "correct"}
    )
    t = e["training"]
    start, end = t["initial_dev"], t["dev"]
    progress = transitions(start, end)
    progress.pop("rows")
    if e.get("incumbent"):
        comparison = transitions(e["incumbent"], c)
        comparison.pop("rows")
        change["incumbent"] = comparison
    return dict(
        gates=gates(e, cfg),
        transitions=change,
        learning=dict(
            start="inherited" if e["parent"] else "base",
            initial_dev=start["correct"],
            native_dev=end["correct"],
            receiver_dev=e["reader_dev"]["correct"],
            total=end["n"],
            native_gain=end["correct"] - start["correct"],
            native_changes=progress,
            retained_rounds=[r["round"] for r in t["rounds"] if r["promoted"]],
            native_retained=e["approved"] and e["method"] == "native",
        ),
    )


def costs(entries):
    """Aggregate committed attempts only. Work excludes replay and setup unless added here."""
    lines = []
    for key, e in entries.items():
        rounds = e["training"]["rounds"]
        reviews = [r["review"] for r in rounds if r["review"]]
        setup = e.get("setup", {})
        work = e["work"]
        replay = e.get("replay_work")
        lines.append(
            dict(
                revision=key,
                skill=e["skill"],
                approved=e["approved"],
                work=work,
                replay_work=replay,
                setup_work=setup.get("work"),
                setup_seconds=setup.get("seconds"),
                resume=setup.get("resume"),
                lesson_seconds=e["seconds"],
                replay_seconds=e.get("replay_seconds"),
                fit_seconds=e["training"]["seconds"],
                probe_units=e["acquisition"]["spent"],
                probes=len(e["acquisition"]["trials"]),
                probe_pairs=len(e["acquisition"]["admitted"]) // 2,
                practice_attempts=sum(len(v["first_pass"]) for v in reviews),
                retries=sum(v["retries"] for v in reviews),
                practice_admissions=sum(len(r["new"]) for r in rounds),
                rehearsal_draws=sum(len(d) for r in rounds for d in r["draws"]),
                rounds=len(rounds),
                retained_rounds=sum(r["promoted"] for r in rounds),
                unretained_updates=sum(
                    len(r["draws"]) for r in rounds if not r["promoted"]
                ),
                undeployed_updates=(
                    0 if e["approved"] and e["method"] == "native" else work["updates"]
                ),
            )
        )

    def total(k):
        vals = [r[k] for r in lines]
        if None in vals:
            return None
        if k.endswith("work"):
            return {n: sum(v[n] for v in vals) for n in vals[0]} if vals else {}
        return sum(vals)

    keys = (
        [k for k in lines[0] if k not in ("revision", "skill", "approved")]
        if lines
        else []
    )
    summary = {k: total(k) for k in keys}
    phases = [summary.get(k) for k in ("work", "setup_work", "replay_work")]
    summary.update(
        rejected=sum(not row["approved"] for row in lines),
        rejected_updates=sum(
            row["work"]["updates"] for row in lines if not row["approved"]
        ),
        measured_work=(
            None
            if None in phases
            else {k: sum(v[k] for v in phases) for k in phases[0]}
        ),
        measured_seconds=(
            None
            if summary.get("setup_seconds") is None
            else summary["setup_seconds"] + summary["lesson_seconds"]
        ),
    )
    return dict(
        schema="origami.cost/1",
        scope="committed lessons, including rejections. Lesson time includes replay. Setup excludes launches with no commit.",
        totals=summary,
        attempts=lines,
    )


def headline(report):
    """Short CLI summary. Unknown-input behavior requires a separate evaluation."""
    ready = report.get("readiness") or {}
    common = dict(
        ready=ready.get("ready"),
        available=ready.get("available"),
        required=ready.get("required"),
    )
    if "summary" in report:
        totals = report["summary"]["active"]["totals"]
        return dict(**common, **totals)
    attempts = report["lessons"]
    active = report["active"]
    return dict(
        **common,
        active_routes=len(active),
        attempts=len(attempts),
        inactive_attempts=sum(
            active.get(e["skill"]) != e["revision"] for e in attempts
        ),
        rejected_attempts=sum(not e["approved"] for e in attempts),
        unknown_answered=None,
        unknown=None,
        qualification=[
            dict(
                skill=e["skill"],
                method=e["method"],
                active=active.get(e["skill"]) == e["revision"],
                approved=e["approved"],
                correct=e["after"],
                total=e["total"],
                wrong=e["transitions"]["wrong"],
                withheld=e["transitions"]["withheld"],
                forced_loss=e["forced_loss"],
                protected_correct=e["gates"]["forced_loss"]["total"],
                reasons=e["reasons"],
            )
            for e in attempts
        ],
    )


def protection(event, rows):
    """Count forced losses per protection family, keeping each denominator visible."""
    result = {}
    for row, old, new, flag in zip(
        rows,
        event["protected"],
        event["forced"],
        event["qualification"]["protected_flags"],
        strict=True,
    ):
        group = row["group"]
        if group.startswith("protect-") and group.rpartition("-")[2].isdecimal():
            group = group[8:].rsplit("-", 1)[0]
        counts = result.setdefault(group, dict(total=0, baseline=0, lost=0))
        counts["total"] += 1
        counts["baseline"] += int(flag)
        counts["lost"] += int(flag and old != new)
    if sum(v["lost"] for v in result.values()) != event["forced_loss"]:
        raise ValueError("Inconsistent protection counts")
    return result
