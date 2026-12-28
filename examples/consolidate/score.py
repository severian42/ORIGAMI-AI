"""Match counterfactual families, per-answer losses, and transition history."""

from pathlib import Path
from collections import Counter
import hashlib, json, argparse
import numpy as np
from study import POLICIES, load, compare
from prepare import SKILLS


def outcomes(key, actual, reference):
    stats = {}
    for task, rows in key.items():
        if len(rows) != 40:
            raise ValueError("Expected ten quartets")

        def flags(table):
            return np.asarray(
                [
                    compare(task, r["answer"], y)
                    for r, y in zip(rows, table[task], strict=True)
                ]
            ).reshape(-1, 2, 2)

        old = flags(reference)
        now = flags(actual)
        stats[task] = dict(
            correct=int(now.sum()),
            before=int(old.sum()),
            lost=int((old & ~now).sum()),
            fixed=int((~old & now).sum()),
            gained_families=int((~old.all((1, 2)) & now.all((1, 2))).sum()),
            lost_families=int((old.all((1, 2)) & ~now.all((1, 2))).sum()),
            familiar=int(now[:, 0].all(1).sum()),
            changed=int(now[:, 1].all(1).sum()),
            families=int(now.all((1, 2)).sum()),
        )
    return dict(
        skills=stats, total=dict(sum((Counter(s) for s in stats.values()), Counter()))
    )


def score(root, seed):
    for file, digest in load(root / "panels.lock").items():
        if hashlib.sha256((root / file).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed data")
    arms = {}
    schedules = {}
    for method in POLICIES:
        episodes = []
        for stage in (1, 2):
            path = root / f"{method}-{seed}-{stage}"
            row = load(path / "outcome.json")
            r = row["result"]
            if (
                r["policy"] != method
                or r["seed"] != seed + stage - 1
                or r["work"]["updates"] != 36
                or r["passed"] != bool(row["bundle"])
                or r["passed"] != (not r["reasons"])
            ):
                raise ValueError("Inconsistent episode")
            schedule = [
                step["batch"] for t in r["trace"]["rounds"] for step in t["steps"]
            ]
            if len(schedule) != 36 or schedule != schedules.setdefault(stage, schedule):
                raise ValueError("Matched exposure failed")
            if stage == 2:
                first = episodes[0]
                expected = first["result"]["chosen" if first["bundle"] else "initial"]
                if r["initial"] != expected:
                    raise ValueError("Parent mismatch")
            episodes.append(row)
        arms[method] = episodes

    baseline = load(root / "initial.json")
    key = load(root / "answers.json")
    orig = baseline["main"]
    if set(key) != set(SKILLS) or any(
        [x["prompt"] for x in key[k]] != v
        for k, v in load(root / "wave2.json")["observe"].items()
    ):
        raise ValueError("Wrong prompts")
    results = {}
    for mode, (a, b) in arms.items():
        r = b["result"]
        deployed = r["observation"] if r["passed"] else r["reference"]
        cold = outcomes(key, deployed, orig)
        steps = [v["result"]["passed"] for v in (a, b)]
        results[mode] = dict(
            accepted=steps,
            reasons=[v["result"]["reasons"] for v in (a, b)],
            elapsed=sum(v["seconds"] for v in (a, b)),
            peak=max(v["peak"] or 0 for v in (a, b)),
            positions=[v["result"]["work"] for v in (a, b)],
            deployed=cold,
            proposal=outcomes(key, r["observation"], orig),
            intermediate=outcomes(key, r["reference"], orig),
            transition=outcomes(key, deployed, r["reference"]),
            against_routes=outcomes(
                {k: key[k] for k in baseline["routed"]}, deployed, baseline["routed"]
            ),
            qualifies=all(steps)
            and all(
                cold["skills"][k]["gained_families"]
                > cold["skills"][k]["lost_families"]
                for k in SKILLS[-2:]
            )
            and not any(cold["skills"][k]["lost"] for k in SKILLS[:4]),
        )

    def totals(method):
        return np.array(
            [results[method]["deployed"]["skills"][k]["families"] for k in SKILLS]
        )

    comparisons = {}
    for control in POLICIES:
        if control == "relational":
            continue
        diff = totals("relational") - totals(control)
        g = np.random.default_rng(811).choice(diff, (20000, len(diff))).sum(1)
        comparisons[control] = dict(
            gain=int(diff.sum()), interval=np.quantile(g, [0.025, 0.975]).tolist()
        )
    return dict(
        original=outcomes(key, orig, orig),
        base=outcomes(key, baseline["base"], orig),
        arms=results,
        comparisons=comparisons,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("--seed", type=int, default=811)
    a = p.parse_args()
    print(json.dumps(score(a.study, a.seed), allow_nan=False, indent=1))
