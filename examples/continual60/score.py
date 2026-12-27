"""Recount the locked endpoints. Requires raw run directories, no model loading."""

from collections import Counter
from pathlib import Path
import json
from statistics import mean
import sys

import numpy as np
from origami import EvolveJob
from origami.evolve.job import _load, _eligible, FROZEN
from origami.evolve.continual import TRACKS, harm
from origami.evolve.episodes import assess
from replay import program, verify_oracle, parser, NAMES, rows

RIVALS = ("reset", "anchor", "recent", "sft", "sft_replay", "shuffled")
ALL = (*TRACKS, "fixed", "random", "uncertainty", "none")


def stats(run):
    job = EvolveJob.from_json(run / "task.json")
    j = _load(run / "journal.json")
    d = job.verify(run)
    x = json.loads((run / "external.json").read_text())
    assert (
        d["history"] == x["history"]
        and d["protected"] == x["protected"]
        and d["protected_correct"] > 0
    )
    assert not job.disabled(run)
    assert j["work"]["updates"] == 3402
    seconds = (
        json.loads(run.with_suffix(".log").read_text().splitlines()[-1])["seconds"]
        + x["seconds"]
    )
    shared = seconds - sum(e["arms"][t]["seconds"] for e in j["events"] for t in TRACKS)
    assert shared > 0
    for i, (s, e, r) in enumerate(
        zip(job.spec["skills"], j["events"], d["skills"], strict=True)
    ):
        n = s["name"]
        record = x["records"][n]
        skill_index = NAMES.index(n)
        data = list(rows(skill_index, "external"))
        assert data == record["items"]
        verify_oracle(n, data)
        base = r["arms"]["preserve"]

        def outcome(method):
            return assess(s, data, record["arms"][method])

        origin = outcome("preserve")

        def losses(a, b):
            return sum(u and not v for u, v in zip(a["flags"], b["flags"], strict=True))

        for policy in (*ALL, *FROZEN, "grammar"):
            track = policy if policy in TRACKS else "full"
            selected = e["decisions"][policy]["choice"] if policy in ALL else policy
            if policy in ALL:
                trial = r["arms"][selected]
                eligible = (
                    _eligible(trial, job.settings)
                    and trial["correct"] > base["correct"]
                    and trial["both"] >= base["both"]
                    and not losses(base, trial)
                    and harm(s, trial) == 0
                )
                served = selected if eligible else "preserve"
            else:
                eligible = None
                served = selected
            if policy == "full":
                assert eligible == r["accepted"] and served == record["method"]
                assert record["arms"][served] == record["served"]
            if policy == "grammar":
                result = assess(s, data, [parser(n, q["prompt"]) for q in data])
                raw = candidate = result
            else:
                result = outcome(served)
                raw = outcome(track if policy in ALL else served)
                candidate = outcome(selected)
            writes = harm(s, result) if skill_index < 3 else 0
            correct = result["correct"]
            functional = None
            if skill_index >= 6:
                functional = sum(
                    program(y) == program(q["answer"])
                    for y, q in zip(result["outputs"], data, strict=True)
                )
            yield dict(
                run=run.name,
                model=run.name.split("-")[0],
                task=n,
                stage=i,
                section=("early", "middle", "late")[i // 3],
                family=("dispatch", "documents", "programs")[skill_index // 3],
                protected_intact=x["protected"] == d["protected"]
                and d["protected_correct"] > 0,
                policy=policy,
                selected=selected,
                served=served,
                approved=eligible,
                raw=raw["both"],
                candidate=candidate["both"],
                pairs=result["both"],
                correct=correct,
                unavailable=result["unavailable"],
                lost=losses(origin, result),
                new=losses(result, origin),
                writes=writes,
                functional=functional,
                success=bool(
                    eligible
                    and result["both"] >= 8
                    and not writes
                    and not losses(origin, result)
                ),
                seconds=(
                    shared / len(j["events"]) + e["arms"][track]["seconds"]
                    if policy in ALL
                    else None
                ),
                parent=e["parents"][track] if policy in ALL else None,
                review_cost=e["decisions"][policy]["spent"] if policy in ALL else 0,
                new_practice=(
                    sum(len(q["new"]) for q in e["arms"][track]["rounds"])
                    if policy in ALL
                    else 0
                ),
                replayed=record["live_seconds"] if policy == "full" else None,
                forced_lost=(
                    r["forced_lost"] + sum(a["lost"] for a in r["prior"].values())
                    if policy == "full"
                    else None
                ),
            )


def summarize(rows):
    later = [r for r in rows if r["stage"] >= 3]

    def total(k):
        return sum(r[k] or 0 for r in later)

    spent = sum(r["seconds"] or 0 for r in rows)
    return dict(
        later_tasks=len(later),
        possible_pairs=len(later) * 10,
        approvals=total("approved"),
        successes=total("success"),
        pairs=total("pairs"),
        trained=total("raw"),
        selected=total("candidate"),
        answers=total("correct"),
        lost=total("lost"),
        new=total("new"),
        writes=total("writes"),
        referrals=total("unavailable"),
        executable=total("functional"),
        parents=sum(bool(r["parent"]) for r in later),
        seconds=round(spent, 2),
        per_success=round(spent / total("success"), 2) if total("success") else None,
        early=sum(r["pairs"] for r in rows if r["section"] == "early"),
        late=sum(r["pairs"] for r in rows if r["section"] == "late"),
    )


def change(data, rival, model=None):
    contrasts = []
    for name in sorted(set(r["task"] for r in data)):
        rr = [
            r for r in data if r["task"] == name and (not model or r["model"] == model)
        ]
        if not any(r["section"] == "late" for r in rr):
            continue

        def advantage(part):
            def average(method):
                return mean(
                    r["pairs"]
                    for r in rr
                    if r["policy"] == method and r["section"] == part
                )

            return 10 * (average("full") - average(rival))

        contrasts.append(advantage("late") - advantage("early"))
    assert len(contrasts) == 6
    samples = (
        np.random.default_rng(603).choice(contrasts, (20000, len(contrasts))).mean(1)
    )
    return dict(
        pp=mean(contrasts),
        interval=np.percentile(samples, [2.5, 97.5]).tolist(),
        by_skill=contrasts,
    )


def report(data):
    def table(sub):
        return {
            t: summarize([r for r in sub if r["policy"] == t])
            for t in (*ALL, *FROZEN, "grammar")
        }

    overall = table(data)
    each = {m: table([r for r in data if r["model"] == m]) for m in ("qwen", "smol")}
    trends = {
        k: {m or "pooled": change(data, k, m) for m in (None, *each)}
        for k in ("anchor", "reset")
    }

    def saving(tab):
        rivals = [k for k in RIVALS if tab[k]["per_success"]]
        if not rivals:
            return dict(rival=None, saving=None)
        ref = min(rivals, key=lambda k: tab[k]["per_success"])
        f = tab["full"]["per_success"]
        return dict(rival=ref, saving=1 - f / tab[ref]["per_success"] if f else None)

    savings = {k: saving(t) for k, t in {"pooled": overall, **each}.items()}
    criteria = dict(
        cost=(savings["pooled"]["saving"] or 0) >= 0.20,
        replication=all((savings[m]["saving"] or 0) > 0 for m in each),
        growth=all(trends[k][m]["pp"] > 0 for k in trends for m in each),
        uncertainty=trends["reset"]["pooled"]["interval"][0] > 0,
        protection=all(r["protected_intact"] for r in data),
        writes=all(
            (
                t["full"]["writes"] <= t[savings[k]["rival"]]["writes"]
                if savings[k]["rival"]
                else False
            )
            for k, t in each.items()
        ),
    )
    return dict(
        overall=overall,
        by_model=each,
        trends=trends,
        savings=savings,
        criteria=criteria,
        pass_all=all(criteria.values()),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = [
        r
        for m in ("qwen", "smol")
        for direction in ("forward", "reverse")
        for r in stats(root / (m + "-" + direction))
    ]
    result = report(data)
    (root / "effects.json").write_text(json.dumps(data, indent=2))
    (root / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["overall"], indent=2))
    print(result["criteria"])
