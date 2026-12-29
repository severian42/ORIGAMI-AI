"""Open labels after all branches have committed to their decisions and reloaded."""

import argparse
from pathlib import Path
from statistics import mean
import numpy as np

from study import SEEDS, MODES, ALL, compare, digest, load, save
from audit_study import require, verify_records


def score(old, root):
    rows, matched, obs = verify_records(old, root)
    cold = load(root / "cold.json")
    require(
        cold["records"] == {k: digest(root / k / "record.json") for k in rows}
        and cold["matched"] == matched,
        "changed study after verification",
    )
    base = next(iter(rows.values()))["result"]["reference"]
    expected = {
        "parent": base,
        **{k: r["result"]["observation"] for k, r in rows.items() if r["bundle"]},
    }
    require(
        expected == {k: v["answers"] for k, v in cold["verified"].items()},
        "incomplete replays",
    )
    require(
        digest(root / "outside.json") == load(root / "inputs.lock")["outside.json"],
        "changed key",
    )
    key = load(root / "outside.json")
    require(
        obs == {k: [r["prompt"] for r in v] for k, v in key.items()}, "key alignment"
    )

    def marks(answers):
        require(set(answers) == set(ALL), "answer scope")
        return np.asarray(
            [
                [
                    compare(k, r["answer"], v)
                    for r, v in zip(key[k], answers[k], strict=True)
                ]
                for k in ALL
            ],
            dtype=bool,
        ).reshape(len(ALL), 10, 2, 2)

    prior = marks(base)

    def stats(a):
        return dict(
            correct=int(a.sum()),
            families=int(a.all((2, 3)).sum()),
            reminder=int(a[-1].all((1, 2)).sum()),
            new_correct=int(a[-1].sum()),
            gained=int((a & ~prior).sum()),
            lost=int((prior & ~a).sum()),
            old_lost=int((prior[:-1] & ~a[:-1]).sum()),
            unfamiliar=int(a[:, :, 1].sum()),
            skills={
                k: dict(
                    correct=int(a[j].sum()),
                    lost=int((prior[j] & ~a[j]).sum()),
                    gained=int((a[j] & ~prior[j]).sum()),
                    families=int(a[j].all((1, 2)).sum()),
                )
                for j, k in enumerate(ALL)
            },
        )

    report = {}
    for k, row in rows.items():
        r = row["result"]
        trace = r["trace"]
        selection = trace["rounds"][trace["selected"] - 1]
        proposed = marks(r["observation"])
        retained = proposed if row["bundle"] else prior
        report[k] = dict(
            passed=r["passed"],
            reasons=r["reasons"],
            selected=selection["window"]["step"],
            candidates=[e["window"]["step"] for e in trace["rounds"]],
            rationale=[e["window"]["reason"] for e in trace["rounds"]],
            seconds=row["seconds"],
            peak=row.get("peak"),
            probe_positions=34 * selection["window"]["reference"]["fit_positions"],
            probe_rows=34 * selection["window"]["reference"]["vocab_rows"],
            receiver_positions=sum(
                s["decode_positions"]
                for e in trace["rounds"]
                for s in e["window"]["samples"]
            ),
            transfer=r["transfer"]["scores"],
            development=sum(s["after"] for s in selection["dev"].values()),
            work=r["total_work"],
            audit=sum(s["after"] for s in r["scores"].values()),
            proposal=stats(proposed),
            retained=stats(retained),
        )
    branches = {m: [report[f"{seed}-{m}"] for seed in SEEDS] for m in MODES}
    aggregate = {}
    for mode, seq in branches.items():
        aggregate[mode] = dict(
            passed=sum(s["passed"] for s in seq),
            seconds=mean(s["seconds"] for s in seq),
            **{
                k: mean(r["retained"][k] for r in seq)
                for k in ("correct", "families", "old_lost", "reminder", "new_correct")
            },
        )

    def versus(mode):
        a, b = branches["receiver"], branches[mode]
        diffs = np.array(
            [
                [
                    x["retained"]["skills"][k]["families"]
                    - y["retained"]["skills"][k]["families"]
                    for k in ALL
                ]
                for x, y in zip(a, b, strict=True)
            ]
        )
        delta = diffs.sum(1)
        draws = np.random.default_rng(105).integers(len(ALL), size=(20000, len(ALL)))
        sensitivity = diffs.mean(0)[draws].sum(1)
        return dict(
            delta=delta.tolist(),
            win=bool(
                delta.mean() >= 1
                and (delta > 0).sum() >= 2
                and all(x["retained"]["old_lost"] == 0 for x in a)
                and sum(x["retained"]["reminder"] > stats(prior)["reminder"] for x in a)
                >= 2
            ),
            sensitivity95=np.quantile(sensitivity, [0.025, 0.975]).tolist(),
        )

    comparisons = {k: versus(k) for k in ("validation_loss", "training_loss")}
    save(
        root / "summary.json",
        dict(
            parent=stats(prior),
            arms=report,
            means=aggregate,
            comparisons=comparisons,
            replays=len(expected),
            seconds=cold["seconds"],
        ),
    )
    print("Parent", stats(prior)["correct"], stats(prior)["families"])
    for k, v in report.items():
        print(
            k,
            v["selected"],
            v["passed"],
            v["proposal"]["correct"],
            v["retained"]["families"],
            v["retained"]["old_lost"],
        )
    print(aggregate, comparisons)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("old", "root"):
        p.add_argument(key, type=Path)
    score(**vars(p.parse_args()))
