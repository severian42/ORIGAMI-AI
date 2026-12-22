"""Recompute decisions from saved text. No training dependency or model execution."""

import argparse, json
from pathlib import Path
import numpy as np
from cases import tests


def analyze(folder):
    arms = ["unguarded", "sft", "replay", "distill", "relational", "shuffled"]
    sizes = [42, 73, 117]
    panels = tests()

    def assess(ans):
        return {
            key: np.array(
                [
                    s == row["answer"].strip()
                    for s, row in zip(ans[key], rows, strict=True)
                ]
            )
            for key, rows in panels.items()
        }

    records = {}
    result = {}
    baseline = None
    costs = {}
    profile = None
    for arm in arms:
        entries = []
        hits = []
        for seed in sizes:
            d = json.loads((folder / f"{seed}-{arm}.json").read_text())
            cfg = d["settings"]
            assert (
                cfg["strategy"] == ("sft" if arm == "unguarded" else arm)
                and cfg["seed"] == seed
            )
            assert (
                cfg["steps"] == 32
                and cfg["lr"] == 2e-5
                and cfg["tokens"] == 10
                and cfg["batch"] == 16
            )
            assert cfg["max_lost"] == (1024 if arm == "unguarded" else 0)
            assert len(d["steps"]) == 32 and len(d["trials"]) == 4
            start = d["baseline_text"]
            if baseline is None:
                baseline = start
                profile = d["profile"]
            assert start == baseline and d["profile"] == profile
            base = assess(start)
            now = assess(d["final_text"])
            if d["selected"] == 0:
                assert d["final_text"] == start
            else:
                assert next(t for t in d["trials"] if t["step"] == d["selected"])[
                    "feasible"
                ]
            old = {}
            for k in now:
                a, b = base[k], now[k]
                lost = int((a & ~b).sum())
                gained = int((b & ~a).sum())
                check = d["audit"][k]
                assert (int(a.sum()), int(b.sum()), lost, gained) == tuple(
                    check[col] for col in ("initial", "correct", "lost", "gained")
                )
                if k != "target":
                    old[k] = dict(
                        n=len(a),
                        base=int(a.sum()),
                        correct=int(b.sum()),
                        lost=lost,
                        gained=gained,
                    )
            values = now["target"].reshape(2, 64, 2)
            hits.append(values)
            each = values.mean((1, 2))
            both = values.all(-1).mean()
            assert d["audit"]["target"]["both"] == int(128 * both)
            assert (
                int(each[0] * 128) == d["dispatch"]["correct"]
                and int(each[1] * 128) == d["inventory"]["correct"]
            )
            loss = sum(v["lost"] for v in old.values())
            work = tuple(
                d["work"][k]
                for k in ("fit_positions", "vocab_rows", "decode_positions")
            )
            assert costs.setdefault(seed, work) == work
            entries.append(
                dict(
                    seed=seed,
                    step=d["selected"],
                    correct=int(values.sum()),
                    command=float(values.mean()),
                    dispatch=float(each[0]),
                    inventory=float(each[1]),
                    both=float(both),
                    new_wording=d["new_wording"]["correct"] / 128,
                    known_wording=d["known_wording"]["correct"] / 128,
                    guard=old,
                    lost=loss,
                    passed=bool(each.min() >= 0.80 and both >= 0.70 and loss == 0),
                    fit_seconds=d["seconds"],
                    audit_seconds=d["audit_seconds"],
                    shuffled_pairs=d["work"].get("swapped_pairs", 0),
                )
            )
        records[arm] = np.stack(hits)
        summary = {
            k: float(np.mean([v[k] for v in entries]))
            for k in (
                "command",
                "dispatch",
                "inventory",
                "both",
                "new_wording",
                "known_wording",
                "lost",
                "fit_seconds",
                "audit_seconds",
            )
        }
        summary.update(passed=sum(v["passed"] for v in entries), runs=entries)
        result[arm] = summary
    # Only 128 input pairs. Group the two orders together and average over seeds first.
    mean = records["relational"].mean((0, 3))
    for arm, r in result.items():
        gap = mean - records[arm].mean((0, 3))
        rng = np.random.default_rng(471)
        draws = np.mean(
            [stratum[rng.integers(64, size=(10000, 64))].mean(1) for stratum in gap],
            axis=0,
        )
        r.update(
            gap=float(gap.mean()), interval=np.quantile(draws, [0.025, 0.975]).tolist()
        )
        print(
            arm,
            *[
                round(100 * r[k], 1)
                for k in ("command", "dispatch", "inventory", "both", "new_wording")
            ],
            r["passed"],
            [v["lost"] for v in r["runs"]],
            np.round(100 * np.array(r["interval"]), 2),
        )
    return dict(
        profile=profile,
        parameters=d["parameters"],
        setup_seconds=d["setup_seconds"],
        baseline={k: int(v.sum()) for k, v in base.items()},
        positions_by_seed=costs,
        methods=result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    result = analyze(args.folder)
    (args.folder / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
