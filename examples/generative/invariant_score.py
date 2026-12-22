"""Recompute the paired analysis from private completion files, including gross losses."""

import argparse, json, hashlib
from pathlib import Path
import numpy as np
from invariant_cases import audit, challenge
from collections import Counter
from preservation_score import path_scores


def analyze(folder):
    panels = audit()
    fresh = challenge()
    scores = {}
    pairs = {}
    profile = base = work = None
    for method in ("observe", "predictive", "invariant", "distant"):
        rows = []
        outcomes = []
        for seed in (42, 73):
            data = json.loads((folder / f"{seed}-{method}.json").read_text())
            guard = data["preservation"]
            assert (
                guard["policy"] == method
                and data["settings"]["seed"] == seed
                and guard["passes"] == 97
            )
            positions = [
                *data["work"].values(),
                guard["positions"],
                guard["path_tokens"],
            ]
            if base is None:
                base = data["before"]
                profile = data["profile"]
                work = positions
            assert (
                base == data["before"]
                and profile == data["profile"]
                and work == positions
            )
            stats = {}
            pair = []
            for k, items in panels.items():
                start, end = [
                    np.array(
                        [
                            r["answer"].strip() == x
                            for r, x in zip(items, pred[k], strict=True)
                        ]
                    )
                    for pred in [base, data["after"]]
                ]
                tests = dict(
                    initial=int(start.sum()),
                    correct=int(end.sum()),
                    n=len(items),
                    lost=int((start & ~end).sum()),
                    gained=int((~start & end).sum()),
                )
                assert all(
                    data["audit"][k][metric] == value for metric, value in tests.items()
                )
                if k in fresh:
                    n = len(fresh[k])
                    x, y = [v[-n:].reshape(-1, 2) for v in [start, end]]
                    u, v = x.all(1), y.all(1)
                    tests.update(
                        new_initial=int(x.sum()),
                        new_correct=int(y.sum()),
                        new_lost=int((x & ~y).sum()),
                        pairs=len(u),
                        both_initial=int(u.sum()),
                        both_correct=int(v.sum()),
                        lost_pairs=int((u & ~v).sum()),
                        gained_pairs=int((~u & v).sum()),
                    )
                    pair.append((u & ~v).astype(float))
                stats[k] = tests
            outcomes.append(np.concatenate(pair))
            commands = stats["target"]["correct"]
            watched = sum(v["lost"] for v in guard["selected_check"].values())
            losses = sum(s["lost"] for k, s in stats.items() if k != "target")
            detail = path_scores(guard["steps"], method)
            floor = (
                commands
                if method == "observe"
                else scores["observe"]["runs"][len(rows)]["commands"]
            )
            row = dict(
                seed=seed,
                commands=commands,
                watched_lost=watched,
                other_lost=losses,
                selected=data["selected"],
                accepted=data["accepted"]["passed"],
                goal=not watched
                and not losses
                and commands >= max(0.8 * 256, floor - 0.02 * 256),
                stats=stats,
                check=detail,
                seconds=data["seconds"],
                audit_seconds=data["audit_seconds"],
                setup=data["setup_seconds"],
                response_hash=hashlib.sha256(
                    json.dumps(data["after"], sort_keys=True).encode()
                ).hexdigest(),
            )
            rows.append(row)
            print(
                folder.name,
                method,
                seed,
                commands,
                watched,
                losses,
                [
                    (k, v["both_initial"], v["both_correct"], v["lost_pairs"])
                    for k, v in stats.items()
                    if "pairs" in v
                ],
                detail["actions"],
                row["goal"],
            )
        scores[method] = dict(runs=rows)
        pairs[method] = np.mean(outcomes, axis=0)
    for k, d in scores.items():
        # Each pair is sampled as a unit and retained across both seeds.
        rng = np.random.default_rng(173)
        saved = pairs[k] - pairs["invariant"]
        groups = np.split(saved, [len(fresh["reasoning"]) // 2])
        sims = sum(rng.choice(g, (5000, len(g))).sum(1) for g in groups) / len(saved)
        d["pair_loss_reduction"] = float(saved.mean())
        d["interval"] = np.quantile(sims, [0.025, 0.975]).tolist()
    return dict(positions=work, coverage=guard["coverage"], methods=scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    result = analyze(args.folder)
    (args.folder / "scores.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )
