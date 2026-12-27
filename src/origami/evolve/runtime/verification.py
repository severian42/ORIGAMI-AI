"""Re-grade immutable decisions, including blockers, without a model or training."""

from __future__ import annotations

from ..continual import groups
from ..credit79 import repair_credit
from ..episodes import assess, value
from ..job import _key
from .reporting import POLICY, eligible
from . import ledger
from .acquisition import ACTIONS, planner, select


def require(condition, stage):
    if not condition:
        raise ValueError("Unreproducible " + stage)


def verify_acquisition(skill, record, checker, cfg, history):
    pool = skill["probe"]
    budget = cfg["review_budget"]
    selected = []
    for indices in groups(pool).values():
        if pool[indices[0]]["cost"] <= budget:
            selected.extend(indices)
            budget -= pool[indices[0]]["cost"]
    trials = record["trials"]
    require(
        selected == [t["index"] for t in trials]
        and record["spent"] == cfg["review_budget"] - budget,
        "acquisition cost",
    )
    rows = [pool[i] for i in selected]
    cols = [[t["answers"][j] for t in trials] for j in range(4)]
    reports = [assess(skill, rows, c, checker)["flags"] for c in cols]
    choices = select(
        rows, cols[0], cols[1:], [t["signals"][0] for t in trials], planner(history)
    )
    profiles = []
    passed = {}
    for i, t in enumerate(trials):
        flags = [col[i] for col in reports]
        row = rows[i]
        require(
            t["flags"] == flags
            and t["credit"] == repair_credit(("examples", "receiver"), flags).status,
            "intervention",
        )
        plan = choices[i]
        require(_key({k: t[k] for k in plan}) == _key(plan), "probe selection")
        chosen = (
            0
            if flags[0]
            else ACTIONS.index(plan["action"]) + 1 if plan["action"] else None
        )
        require(chosen == t["chosen"], "repair")
        if not flags[0]:
            profiles.append(
                dict(
                    context=t["context"],
                    signals=t["signals"],
                    success=flags[1:],
                    group=row["group"],
                )
            )
        if chosen is not None and flags[chosen]:
            passed[i] = dict(
                group=row["group"], prompt=row["prompt"], answer=cols[chosen][i]
            )
    require(record["profiles"] == profiles, "learning history")
    eligible = {}
    for g, indices in groups(rows).items():
        flip = next((i for i in indices if rows[i]["change"] == "flip"), None)
        if flip is not None and all(i in passed for i in indices):
            eligible[g] = [passed[indices[0]], passed[flip]]
    admitted = record["admitted"]
    for i in range(0, len(admitted), 2):
        require(
            eligible.pop(admitted[i]["group"], None) == admitted[i : i + 2],
            "admitted pair",
        )


def verify_training(skill, event, checker, cfg, *, legacy=False):
    record = event["training"]
    prev = record["initial_dev"]
    dev = skill["dev"]

    def grade(d):
        require(d == assess(skill, dev, d["outputs"], checker), "development score")

    grade(prev)
    grade(event["reader_dev"])
    pool = skill["practice"]
    admitted = set()
    require(len(record["rounds"]) == cfg["rounds"], "round count")
    for step in record["rounds"]:
        review = step["review"]
        if pool:
            for column, mask in [("initial", "first_pass"), ("attempts", "final_pass")]:
                require(
                    assess(skill, pool, review[column], checker)["flags"]
                    == review[mask],
                    "practice verification",
                )
            for i, y in step["new"]:
                require(
                    type(i) is int
                    and 0 <= i < len(pool)
                    and i not in admitted
                    and review["final_pass"][i]
                    and y == review["attempts"][i],
                    "practice admission",
                )
                admitted.add(i)
        else:
            require(not step["new"] and not review, "empty practice")
        require(
            len(step["draws"]) == cfg["steps"]
            and all(
                len(ids) == len(set(ids))
                and len(ids) <= cfg["batch"] // 4
                and all(i % 2 == 0 and {i, i + 1} <= admitted for i in ids)
                for ids in step["draws"]
            ),
            "rehearsal",
        )
        proposed = step["proposed"]
        grade(proposed)
        keep = (
            value(proposed) > value(prev)
            and proposed["both"] >= prev["both"]
            and proposed["correct"] >= prev["correct"]
            and step["relative_norm"] <= cfg["max_norm"]
        )
        prev = proposed if keep else prev
        require(step["promoted"] == keep and step["kept"] == prev, "round promotion")
    require(prev == record["dev"], "checkpoint choice")

    def rank(d):
        return eligible(d, cfg, legacy), value(d)

    chosen = "receiver" if rank(event["reader_dev"]) > rank(prev) else "native"
    require(event["method"] == chosen, "reader selection")


def verify(root, course):
    from .engine import _grade

    state, entries = ledger.load(root)
    cfg = course.settings
    require(
        cfg == state["binding"]["settings"]
        and state["binding"]["protected"] == _key(course.spec["protected"]),
        "course settings",
    )
    run = _key([course.fingerprint, course.versions])
    from .mastery import (
        RelationalMasteryGate,
        gate_reasons,
        choose_rehearsal,
        verify_replay,
    )

    binding = state["binding"]
    gate = None
    legacy = "serving" not in binding
    require(legacy or binding["serving"] == POLICY, "serving contract")
    if binding["history"] in ("mastery", "foundation"):
        require("mastery" in binding, "missing mastery contract")
    if "mastery" in binding:
        gate = RelationalMasteryGate(binding["mastery"]["minimum"])
        require(
            binding["mastery"]
            == (
                dict(gate.contract(), schema="origami.mastery/1")
                if legacy
                else gate.contract()
            )
            and binding["curriculum"] == run,
            "mastery binding",
        )
        gate.validate(course, adaptive=binding["history"] == "mastery")
    previous = {}
    history = []
    verified = []
    for key, e in entries.items():
        if gate:
            require(
                e["run"] == run and len(verified) < len(course.spec["skills"]),
                "mastery sequence",
            )
        if e["run"] == run:
            skill = course.spec["skills"][len(verified)]
            name = skill["name"]
            checker = course.verifiers.get(name)
            require(
                name == e["skill"] and e["seen"] == ledger.identifiers(skill), "skill"
            )
            verify_acquisition(skill, e["acquisition"], checker, cfg, history)
            verify_training(skill, e, checker, cfg, legacy=legacy)
            for label in ("candidate", "native", "baseline", "incumbent"):
                r = e[label]
                if r is None and label == "incumbent":
                    continue
                require(
                    r == assess(skill, skill["test"], r["outputs"], checker),
                    "qualification",
                )
            if e["method"] == "native":
                require(e["candidate"] == e["native"], "native outputs")
            protected = course.spec["protected"]
            watch = [
                x == r["answer"].strip()
                for x, r in zip(e["protected"], protected, strict=True)
            ]
            loss = sum(
                ok and x != y
                for ok, x, y in zip(watch, e["protected"], e["forced"], strict=True)
            )
            if not legacy:
                require(
                    e.get("qualification")
                    == dict(
                        kind=skill["verifier"],
                        protected_flags=watch,
                        dependencies=skill.get("depends", []),
                    ),
                    "qualification context",
                )
                require(
                    e["work"]["updates"] == cfg["rounds"] * cfg["steps"], "update count"
                )
                for step in e["training"]["rounds"]:
                    review = step["review"]
                    if review:
                        require(
                            review["retries"] == review["first_pass"].count(False),
                            "practice retry count",
                        )
            require(loss == e["forced_loss"], "forced interference")
            dev = e["reader_dev"] if e["method"] == "receiver" else e["training"]["dev"]

            def qualification(original):
                return _grade(
                    cfg,
                    skill,
                    original,
                    e["candidate"],
                    dev,
                    loss,
                    sum(watch),
                    legacy=legacy,
                )

            reasons = qualification(e["baseline"])
            if e["incumbent"]:
                for reason in qualification(e["incumbent"]):
                    if reason not in reasons:
                        reasons.append("incumbent " + reason)
            if set(e["depends"]) != set(skill.get("depends", [])):
                reasons.append("disabled dependency")
            # A blocked descendant is a conservative refusal. The live registry
            # independently checks all active dependency digests.
            if "active dependents" in e["reasons"]:
                reasons.append("active dependents")
            if e["method"] == "native" and e["training"]["effective_norm"] <= 0:
                reasons.append("empty update")
            if gate:
                missing = [p for p in skill.get("depends", []) if p not in e["depends"]]
                profile, blocked = gate_reasons(
                    gate,
                    skill,
                    e["candidate"],
                    missing,
                    legacy=binding["mastery"]["schema"] == "origami.mastery/1",
                )
                require(profile == e["mastery"], "relational mastery")
                reasons.extend(blocked)
                verify_replay(e, previous, course, run)
                emphasis = (
                    choose_rehearsal(list(previous.values()))
                    if binding["history"] == "mastery"
                    else None
                )
                require(e.get("emphasis") == emphasis, "adaptive rehearsal")
                chain = [
                    key
                    for key, old in previous.items()
                    if old["approved"] and old["method"] == "native"
                ]
                if binding["history"] == "foundation":
                    chain = [key for key in list(previous)[:1] if key in chain]
                if binding["history"] in ("reset", "experience"):
                    chain = []
                require(
                    e["parent"] == (chain[-1] if chain else None), "inherited revision"
                )
            require(
                reasons == e["reasons"] and e["approved"] == (not reasons),
                "qualification gate",
            )
            verified.append(name)
        previous[key] = e
        if state["binding"]["history"] in ("experience", "both"):
            history.append(e["acquisition"])
    require(len(verified) == len(course.spec["skills"]), "complete course")
    return verified
