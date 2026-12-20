"""Score paired outputs, including decisions on unchanged inputs and shared work."""

import json, sys
from pathlib import Path
from collections import Counter
import numpy as np
from predictive_checks import cases
from origami.portable.predictive import decision, POLICIES

JOBS = ("native", "hybrid", "reconstruct")


def score(paths):
    fixtures = {
        (i, s, r): (x.lower(), expected) for i, s, r, _, _, x, expected in cases()
    }
    out = {}
    panels = {}
    totals = {k: Counter() for k in (*JOBS, "ingest")}
    mismatches = Counter()
    transitions = Counter()
    profiles = Counter()
    for path in paths:
        setup, *rows = map(json.loads, Path(path).read_text().splitlines())
        m = setup["model"]
        if m in panels:
            raise ValueError("Duplicate model")
        grid = {(d["i"], d["s"], d["r"], d["job"]): d for d in rows}
        if len(rows) != len(grid) or set(grid) != {
            (*k, j) for k in fixtures for j in JOBS
        }:
            raise ValueError("Incomplete experiment")
        out[m] = setup
        panels[m] = []
        for k, (x, expected) in fixtures.items():
            native, h, rec = (grid[(*k, t)] for t in JOBS)
            assert all(set(d["selected"]) == expected for d in (native, h, rec))
            assert h["ingest"] == rec["ingest"] == native["ingest"]
            totals["ingest"].update(h["ingest"])
            for d in (h, native, rec):
                totals[d["job"]].update(d["work"])
            preds = {
                name: False
                for name in (
                    *POLICIES,
                    "native",
                    "reconstruct",
                    "direct_role",
                    "direct_cosine",
                    "direct_simple",
                    "first_slot",
                    "oracle",
                    "lexical_only",
                )
            }
            preds["native"] = native["text"].lower() == x
            preds["reconstruct"] = rec["text"].lower() == x
            o = h["control"].get("profile")
            if o is None:
                mismatches["abstain"] += 1
                panels[m].append(preds)
                continue
            assert all(
                d["work"]["prompt_tokens"] == h["work"]["prompt_tokens"]
                and d["work"]["prefills"] == 4
                for d in (native, h, rec)
            )
            assert h["work"]["extra_heads"] == 0
            profiles["supported"] += 1
            values = [a.lower() for a in o["values"]]
            assert x in values
            preds["first_slot"] = values[0] == x
            preds["lexical_only"] = values[int(o["lexical"] < 0)] == x
            for method in POLICIES:
                p = decision(o, method)
                preds[method] = values[p["index"]] == x
                if method in ("hybrid", "simple", "cosine"):
                    preds[
                        "direct_role" if method == "hybrid" else "direct_" + method
                    ] = (values[p["preferred"]] == x)
            assert preds["hybrid"] == (h["text"].lower() == x)
            preds["oracle"] = preds["contrast"] or preds["preserve"]
            mismatches["native_score_disagreement"] += int(
                preds["native"] != preds["contrast"]
            )
            profiles["lexical_tie"] += int(o["lexical"] == 0)
            profiles["rollback"] += int(
                rec["control"].get("reason") == "projection_failed"
            )
            profiles["both_wrong_recovered"] += int(
                preds["reconstruct"] and not preds["oracle"]
            )
            profiles["both_right_damaged"] += int(
                not preds["reconstruct"] and preds["preserve"] and preds["contrast"]
            )
            profiles["unreachable"] += int(
                not o["costs"][h["control"]["preferred"]]["feasible"]
            )
            before, after = preds["preserve"], preds["contrast"]
            truth = "same" if before == after else ("help" if after else "harm")
            transitions[truth + " predicted " + h["control"]["forecast"]] += 1
            panels[m].append(preds)
    metrics = {}
    matrix = {
        p: np.array([[int(v[p]) for v in model] for model in panels.values()])
        for p in next(iter(panels.values()))[0]
    }
    for p, a in matrix.items():
        metrics[p] = dict(
            total=int(a.sum()),
            by_model=a.sum(1).tolist(),
            by_group=a.reshape(len(panels), 3, -1).sum((0, 2)).tolist(),
            full=int(a.reshape(-1, 4).prod(1).sum()),
            paired=int(a.reshape(-1, 2).prod(1).sum()),
        )
    draws = np.random.default_rng(503).integers(
        0, len(fixtures) // 4, (20000, len(fixtures) // 4)
    )
    effects = {}
    for left, right in [
        ("hybrid", p)
        for p in (
            "native",
            "contrast",
            "preserve",
            "simple",
            "cosine",
            "first_view",
            "lexical",
            "confidence",
        )
    ] + [
        ("reconstruct", "native"),
        ("direct_cosine", "native"),
        ("reconstruct", "direct_role"),
        ("direct_role", "direct_simple"),
        ("direct_role", "direct_cosine"),
        ("projected", "cosine"),
    ]:
        diff = matrix[left] - matrix[right]
        u = diff.reshape(len(panels), -1, 4).mean((0, 2))
        effects[left + " minus " + right] = dict(
            gain=int((diff > 0).sum()),
            harm=int((diff < 0).sum()),
            delta=float(u.mean()),
            ci=np.quantile(u[draws].mean(1), [0.025, 0.975]).tolist(),
        )
    return dict(
        order=list(panels),
        setup=out,
        work=totals,
        checks=mismatches,
        profiles=profiles,
        transitions=transitions,
        accuracy=metrics,
        effects=effects,
    )


if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1:]), indent=2))
