"""Recount the locked experiment. Requires no LLM or accelerator."""

import argparse
from itertools import product
import json
import math
from pathlib import Path

from origami.evolve import RecursiveLearner
from origami.evolve.recursive import utility, EXPERTS
from skills import TRANSFER, DEVELOP, make
from study import ARMS


def check(ok):
    if not ok:
        raise ValueError("Inconsistent study evidence")


def load(p):
    return json.loads(p.read_text())


def one(dest, task, space, seed, arm, learner):
    receipt = task.verify_run(dest)
    check(receipt["integrity"] == "bound")
    d = load(dest / "decision.json")
    r = load(dest / "report.json")
    cfg = r["settings"]
    check(
        cfg["seed"] == seed
        and cfg["steps"] == 18
        and cfg["batch"] == 8
        and cfg["rounds"] == 3
    )
    check(
        all(
            cfg[k] == v
            for k, v in task.lesson()["settings"].items()
            if k != "rehearsal"
        )
    )
    check(r["work"]["updates"] == 54 and d["work"] == r["work"])
    check(
        r["guidance"]["budget"] == 2
        and all(x["review"]["confirmed"] == 2 for x in r["rounds"])
    )
    q = r["guidance"].get("inquiry")
    check((arm == "random") == (q is None))
    probes = []
    identified = 0
    if q:
        check(q["frozen"] == (arm == "frozen"))
        recipe = learner.strategy
        expected = (
            {
                "fixed": learner.strongest_fixed,
                "initial": RecursiveLearner(budget=2).strategy,
                "uncertainty": EXPERTS[0],
            }
            .get(arm, recipe)
            .as_dict()
        )
        if arm == "blind":
            expected["weights"] = [0, 0, recipe.weights[2], recipe.weights[3], 0]
        check(q["strategy"] == expected and q["space"] == space.fingerprint())
        ex = space.experiment()
        key_order = list(ex.index)
        first = {}
        for row in task.lesson()["discover"]:
            first.setdefault(row["pair"], row["answer"] == "A")
        for x in r["rounds"]:
            for p in x["review"]["probes"]:
                key = key_order[p["index"]]
                probes.append(key)
                check(math.isclose(p["gain"], ex.values()[key], abs_tol=1e-10))
                ex.observe(key, first[key])
                check(ex.remaining == p["after"] and ex.remaining > 0)
                if ex.remaining == 1 and not identified:
                    identified = len(probes)
    else:
        check(
            r["guidance"]["strategy"] == "random"
            and all(cfg[k] == v for k, v in learner.strategy.settings().items())
        )
    a = r["audit"]["target"]
    released = d["accepted"]
    old = sum(row["lost"] for k, row in r["audit"].items() if k != "target")
    protected = sum(row["initial"] for k, row in r["audit"].items() if k != "target")
    return dict(
        raw=a["both"],
        correct=a["correct"],
        original=a["initial_pairs"],
        released=a["both"] if released else a["initial_pairs"],
        shipped=int(released),
        lost=old if released else 0,
        protected=protected,
        branch_lost=old,
        seconds=d["seconds"],
        curve=utility(r["rounds"]),
        probes=probes,
        identified=identified,
        malformed=sum(x["review"]["malformed"] for x in r["rounds"]),
        promotions=sum(x["promoted"] for x in r["rounds"]),
        **d["work"],
    )


def recount(root):
    root = Path(root)
    source = root / "sources"
    learner = RecursiveLearner.load(source / "recipe.json")
    cost = learner.verify_sources(source)
    history = load(source / "recipe.json")["state"]["history"]
    check(
        [x["task"] for x in history]
        == [make(spec)[0]._fingerprint() for spec in DEVELOP]
    )
    models = set()
    rows = {}
    for i, spec in enumerate(TRANSFER):
        task, space = make(spec)
        for seed in (42, 73):
            for arm in ARMS:
                dest = root / f"{i}-{seed}-{arm}"
                models.add(load(dest / "decision.json")["identity"]["model"])
                rows[i, seed, arm] = one(dest, task, space, seed, arm, learner)
    check(models == {history[0]["model"]})
    arms = {}
    for arm in ARMS:
        data = [v for (_, _, a), v in rows.items() if a == arm]
        stats = {
            k: sum(r[k] for r in data)
            for k in data[0]
            if k not in ("probes", "identified")
        }
        stats["curve"] /= len(data)
        stats["identified_by_two"] = sum(0 < r["identified"] <= 2 for r in data)
        stats["identified_by_six"] = sum(r["identified"] > 0 for r in data)
        stats["same_order"] = sum(
            r["probes"] == rows[i, s, "learned"]["probes"]
            for (i, s, a), r in rows.items()
            if a == arm
        )
        stats["same_set"] = sum(
            set(r["probes"]) == set(rows[i, s, "learned"]["probes"])
            for (i, s, a), r in rows.items()
            if a == arm
        )
        for metric in ("released", "raw", "shipped"):
            stats[metric + "_skills"] = [
                sum(rows[i, s, arm][metric] for s in (42, 73))
                for i in range(len(TRANSFER))
            ]
            stats[metric + "_seeds"] = [
                sum(rows[i, s, arm][metric] for i in range(len(TRANSFER)))
                for s in (42, 73)
            ]
        arms[arm] = stats

    def compare(k):
        diffs = [
            x - y
            for x, y in zip(
                arms["learned"][k + "_skills"], arms["fixed"][k + "_skills"]
            )
        ]
        p = sum(
            abs(sum(a * b for a, b in zip(signs, diffs))) >= abs(sum(diffs))
            for signs in product((-1, 1), repeat=len(diffs))
        ) / 2 ** len(diffs)
        return {
            "difference_per_skill_seed": sum(diffs) / (len(diffs) * 2),
            "two_sided_p": p,
            "paired_differences": diffs,
        }

    primary = compare("released")
    win = (
        primary["difference_per_skill_seed"] >= 2
        and primary["two_sided_p"] < 0.05
        and all(
            a > b
            for a, b in zip(
                arms["learned"]["released_seeds"], arms["fixed"]["released_seeds"]
            )
        )
        and arms["learned"]["lost"] == 0
        and arms["learned"]["released"] > arms["initial"]["released"]
    )
    return dict(
        sources=cost, arms=arms, primary=primary, secondary=compare("raw"), passed=win
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory")
    print(json.dumps(recount(p.parse_args().directory), indent=2))
