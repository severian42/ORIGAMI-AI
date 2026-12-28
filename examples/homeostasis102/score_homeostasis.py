"""Open the private outside key only after validating all arms and cold replays."""

from collections import Counter
from pathlib import Path
import argparse
from verify_run import ALL, TESTS, require, records, digest, load, save, compare


def measure(truth, reference, output):
    require(set(output) == set(truth) == set(ALL), "all skills")
    counts = Counter()
    skills = {}
    for k, rows in truth.items():
        require(len(rows) == 32, "complete panel")

        def marks(values):
            return [
                compare(k, row["answer"], answer)
                for row, answer in zip(rows, values[k], strict=True)
            ]

        before, now = marks(reference), marks(output)

        def families(m):
            return [all(m[i : i + 4]) for i in range(0, len(m), 4)]

        old, new = families(before), families(now)

        def lost(a, b):
            return sum(x and not y for x, y in zip(a, b, strict=True))

        skills[k] = dict(
            correct=sum(now),
            families=sum(new),
            lost=lost(before, now),
            gained=lost(now, before),
            dropped=lost(old, new),
            added=lost(new, old),
            familiar=sum(now[::4]) + sum(now[1::4]),
            unseen=sum(now[2::4]) + sum(now[3::4]),
        )
        counts.update(skills[k])
    r = skills["reminder"]
    return dict(
        **counts,
        old_lost=counts["lost"] - r["lost"],
        reminder=r["families"],
        delta=r["added"] - r["dropped"],
        skills=skills,
    )


def diagnostics(r):
    cfg = r.get("homeostasis", {})
    mem = cfg.get("memory")
    choices = Counter()
    confusion = Counter()
    alarms = probes = 0
    blocks = []
    for s in cfg.get("segments", []):
        choices[s["choice"]] += 1
        confusion.update(s.get("confusion", {}))
        alarms += int(s.get("alarm", False))
        probes += sum(name.startswith("restore.") for name in s.get("options", {}))
        blocks.extend(s.get("blocks", {}).values())
    return dict(
        choices=dict(choices),
        forecast=dict(confusion),
        alarms=alarms,
        repairs_tried=probes,
        contractions=sum(b["after"] < b["before"] for b in blocks),
        blocks=len(blocks),
        threshold=mem["threshold"] if mem else None,
        memory_reasons=mem["decision"]["reasons"] if mem else None,
    )


def score(old, root):
    _, prompts, rows = records(old, root)
    cold = load(root / "cold.json")
    require(
        cold["records"]
        == {k: digest(root / k / "record.json") for k in (*TESTS, "auto")},
        "changed records",
    )
    parent = rows["balanced"]["result"]["reference"]
    expected = {
        "parent": parent,
        "auto-memory": rows["full"]["result"]["memory_before"],
    }
    for k, row in rows.items():
        for name, key, attr in [
            (k, "bundle", "observation"),
            (k + "-memory", "memory", "memory_before"),
        ]:
            if row[key]:
                expected[name] = row["result"][attr]
    require(
        expected == {k: v["answers"] for k, v in cold["verified"].items()},
        "cold predictions",
    )
    require(
        digest(root / "outside.json") == load(root / "inputs.lock")["outside.json"],
        "key",
    )
    truth = load(root / "outside.json")
    require(
        prompts == {k: [r["prompt"] for r in v] for k, v in truth.items()},
        "prompt alignment",
    )
    base = measure(truth, parent, parent)
    branches = {}
    for k, row in rows.items():
        r = row["result"]
        proposal = measure(truth, parent, r["observation"])
        retained = proposal if r["passed"] else base
        candidate = dict(
            seconds=row["seconds"],
            peak=row["peak"],
            passed=r["passed"],
            reasons=r["reasons"],
            work=r["total_work"],
            diagnostic=diagnostics(r),
            selected=r["trace"]["selected"],
            proposal=proposal,
            retained=retained,
            success=r["passed"]
            and retained["delta"] >= 1
            and retained["old_lost"] == 0,
            audit_lost=sum(s["lost"] for s in r["scores"].values()),
            control_lost=sum(s["lost"] for s in r["prior_guards"].values()),
        )
        if "memory_before" in r:
            candidate.update(
                memory_passed=bool(row["memory"]),
                fast=measure(truth, parent, r["memory_before"]),
                combined=measure(truth, parent, r["memory_after"]),
            )
        branches[k] = candidate
    f = branches["full"]
    win = f["success"] and all(
        f["retained"]["families"] > v["retained"]["families"]
        and f["retained"]["lost"] <= v["retained"]["lost"]
        for k, v in branches.items()
        if k not in ("full", "recovery")
    )
    save(
        root / "summary.json",
        dict(
            parent=base,
            branches=branches,
            strict_win=win,
            cold_seconds=cold["seconds"],
            reloads=sorted(expected),
        ),
    )
    print("parent", base["correct"], base["families"], base["reminder"])
    for k, v in branches.items():
        p = v["proposal"]
        print(
            k,
            "qualified",
            v["passed"],
            "proposed",
            p["correct"],
            p["families"],
            "new",
            p["reminder"],
            "old lost",
            p["old_lost"],
            "success",
            v["success"],
        )
    print("Strict integration advantage", win)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("old", "root"):
        p.add_argument(name, type=Path)
    score(**vars(p.parse_args()))
