"""Audit the paired courses offline, then compare learning strategies."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path

from audit import external
from course import BASE, TASKS
from study import campaign
from origami import LearningOutcome, RelationalMasteryGate, verify_compounding

PRIMARY = ("mastery", "weights", "foundation")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _require(check, name):
    if not check:
        raise ValueError("Study evidence mismatch: " + name)


def stream(root, family, order, mode):
    key = f"{family}-{order}-{mode}"
    folder = root / "streams" / key
    runtime, job = campaign("offline", folder, "auto", mode, order == "r")
    view = runtime.report()
    verified = runtime.verify(job)
    state = _read(folder / "runtime.json")["binding"]
    log = [
        json.loads(s) for s in (folder.parent / (key + ".log")).read_text().splitlines()
    ]
    _require(
        len(log) == 10
        and log[-1]["skills"] == verified
        and log[-1]["active"] == list(view["active"]),
        key,
    )
    _require(
        state["history"] == mode
        and state["mastery"] == RelationalMasteryGate(0.5).contract(),
        "contract",
    )
    audit = _read(root / "audits" / (key + ".json"))
    _require(
        len(audit["base"]) == 16 and audit["final"] == audit["base"], "base changed"
    )
    _require(set(audit["replay"]) == set(view["active"]), "missing replay")
    _require(set(audit["results"]) == set(verified), "skills")
    baseline = [y == str(i) for i, y in enumerate(audit["base"], 80)]
    _require(all(isinstance(y, str) for y in audit["base"]), "missing base responses")
    _require(any(baseline), "no protected correct answers")
    skills = {task[0]: task for task in [BASE, *TASKS]}
    _require(set(verified) == set(skills), "unmatched tasks")
    all_prompts = {
        r["prompt"]
        for skill in job.spec["skills"]
        for role in ("teach", "dev", "probe", "practice", "test")
        for r in skill[role]
    }
    all_prompts.update(r["prompt"] for r in job.spec["protected"])
    rows = []
    identities = {}
    for stage, (record, summary) in enumerate(
        zip(log[:-1], view["lessons"], strict=True)
    ):
        name = summary["skill"]
        _require(
            record == summary and name == verified[stage],
            "lesson order",
        )
        event = _read(folder / (record["revision"] + ".json"))
        work = event["work"]
        _require(work["updates"] == 96, "optimizer budget")
        inputs = external(skills[name])
        _require(
            not all_prompts.intersection(r["prompt"] for r in inputs),
            "external overlap",
        )
        actual = audit["results"][name]
        approved = summary["approved"]
        _require(approved == (name in view["active"]), "wrong active routes")
        outputs = actual["outputs"]
        if approved:
            _require(
                all(isinstance(y, str) for y in outputs), "missing active responses"
            )
            expected = dict(
                matched=summary["total"],
                correct=summary["after"],
                method=summary["method"],
            )
            _require(audit["replay"][name] == expected, "qualification replay")
            _require(
                view["active"][name] == record["revision"]
                and len(actual["stress"]) == 16,
                "stress replay",
            )
        else:
            _require(
                not any(x is not None for x in outputs) and not actual["stress"],
                "inactive route used",
            )
        profile = RelationalMasteryGate().evaluate(inputs, outputs)
        _require(profile == actual["score"], "external score")
        forced = (
            sum(
                ok and x != y
                for ok, x, y in zip(baseline, audit["base"], actual["stress"])
            )
            if approved
            else 0
        )
        train = event["training"]
        initial, final = train["initial_dev"], train["dev"]
        foundation = view["lessons"][0]["revision"]
        parent = event["parent"]
        outcome = LearningOutcome.measure(
            model=family,
            order=order,
            stage=max(stage, 1),
            skill=name,
            history=mode,
            rows=inputs,
            outputs=outputs,
            dev_before=initial["flags"],
            dev_after=final["flags"],
            budget=dict(
                base=state["base"],
                backend=state["backend"],
                course=job.fingerprint,
                updates=work["updates"],
                settings=state["settings"],
                gate=state["mastery"],
            ),
            inherited=bool(parent and parent != foundation),
            emphasis=event["emphasis"] is not None,
            retained=(
                audit["final"] == audit["base"]
                and all(
                    audit["replay"][x["skill"]]["matched"] == x["total"]
                    for x in view["lessons"]
                    if x["approved"]
                )
            ),
        )
        pairs = [g["view_pairs"] for g in profile["families"]]
        flags = [q["answer"] == y for q, y in zip(inputs, outputs, strict=True)]
        _require(
            sum(flags) == len(outputs) - outcome.wrong - outcome.unanswered,
            "noncanonical response",
        )
        unchanged = bool(parent and event["identifier"] == identities[parent])
        identities[summary["revision"]] = event["identifier"]
        rows.append(
            dict(
                outcome=asdict(outcome),
                prerequisite=not stage,
                qualified=approved,
                method=summary["method"],
                blocked_by_mastery=summary["reasons"]
                == ["incomplete mastery families"],
                reasons=summary["reasons"],
                complete=summary["mastery"]["counts"]["complete"],
                qual_correct=summary["after"],
                correct=sum(flags),
                pairs=sum(sum(v) for v in pairs),
                axes=profile["counts"],
                collapsed=sum(
                    a is not None and a == b
                    for a, b in zip(outputs[::2], outputs[1::2])
                ),
                # Crossed format × unseen vocabulary slices. No family is duplicated.
                known=sum(
                    profile["families"][i]["complete"] for i in (0, 1, 2, 4, 5, 6)
                ),
                novel=sum(profile["families"][i]["complete"] for i in (3, 7)),
                plain=sum(profile["families"][i]["complete"] for i in range(4)),
                altered=sum(profile["families"][i]["complete"] for i in range(4, 8)),
                replayed=sum(v["count"] for v in event["replay"].values()),
                forced_loss=forced,
                forced_count=sum(baseline) if approved else 0,
                before=initial["both"],
                after=final["both"],
                emphasis=event["emphasis"],
                unchanged=unchanged,
                work=work,
                seconds=event["seconds"],
            )
        )
    _require(
        all(math.isfinite(x) and x > 0 for x in [log[-1]["seconds"], audit["seconds"]]),
        "duration",
    )
    return rows, dict(
        training=log[-1]["seconds"],
        assessment=audit["seconds"],
        baseline=sum(baseline),
        retained=sum(x["matched"] for x in audit["replay"].values()),
        retained_correct=sum(x["correct"] for x in audit["replay"].values()),
    )


def totals(rows):
    counts = Counter()
    for row in rows:
        y = row["outcome"]
        counts.update(
            {
                n: y[n]
                for n in (
                    "solved",
                    "families",
                    "acquired",
                    "dev_pairs",
                    "wrong",
                    "unanswered",
                    "inherited",
                    "emphasis",
                )
            }
        )
        counts.update(
            {
                n: row[n]
                for n in (
                    "qualified",
                    "blocked_by_mastery",
                    "correct",
                    "pairs",
                    "collapsed",
                    "forced_loss",
                    "forced_count",
                    "before",
                    "after",
                    "unchanged",
                    "replayed",
                    "known",
                    "novel",
                    "plain",
                    "altered",
                    "qual_correct",
                )
            }
        )
        counts.update(row["work"])
        counts.update(row["axes"])
        if row["qualified"]:
            counts["active_" + row["method"]] += 1
    return dict(counts, attempts=len(rows), prompts=96 * len(rows))


def analyze(root):
    data = []
    costs = {}
    for family in ("qwen", "smol"):
        for order in ("f", "r"):
            for mode in PRIMARY + ("reset",) if order == "f" else PRIMARY:
                segment, cost = stream(root, family, order, mode)
                data.extend(segment)
                costs[f"{family}-{order}-{mode}"] = cost
    main = [r for r in data if not r["prerequisite"]]
    arms = {
        mode: [
            LearningOutcome(**r["outcome"])
            for r in main
            if r["outcome"]["history"] == mode
        ]
        for mode in PRIMARY
    }
    tests = {
        f"{a}-{b}": verify_compounding(
            arms[a], arms[b], require_emphasis=a == "mastery"
        )
        for a, b in [
            ("mastery", "foundation"),
            ("weights", "foundation"),
            ("mastery", "weights"),
        ]
    }

    def table(rows, history=PRIMARY):
        return {
            m: totals([r for r in rows if r["outcome"]["history"] == m])
            for m in history
        }

    later = [r for r in main if r["outcome"]["stage"] > 2]
    return dict(
        compounding=tests["mastery-foundation"]["passed"],
        attribution=tests["mastery-foundation"]["passed"]
        and tests["mastery-weights"]["passed"],
        comparisons=tests,
        primary=table(later),
        models={
            m: table([r for r in later if r["outcome"]["model"] == m])
            for m in ("qwen", "smol")
        },
        forward=table(
            [r for r in main if r["outcome"]["order"] == "f"], PRIMARY + ("reset",)
        ),
        all_skills=table(main),
        overall=totals(data),
        costs=costs,
        rows=data,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report = analyze(args.root)
    text = json.dumps(report, allow_nan=False, indent=2)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "results.json").write_text(text, encoding="utf8")
    for name in PRIMARY:
        records = [
            r["outcome"]
            for r in report["rows"]
            if not r["prerequisite"] and r["outcome"]["history"] == name
        ]
        (args.out / (name + ".json")).write_text(
            json.dumps(records, allow_nan=False, indent=2), encoding="utf8"
        )
    print(json.dumps(report["comparisons"], indent=2))
