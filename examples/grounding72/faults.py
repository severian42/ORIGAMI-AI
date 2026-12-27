"""Offline interventions before native decoding. Independent fault labels enter scoring only."""

from pathlib import Path
from collections import Counter, defaultdict
import sys, json
import numpy as np
from study import prepare, links, views, _profile, _pieces, _choice, _diagnose, gold


def audit(root, cache, prior, model):
    totals = defaultdict(Counter)
    for tag in ("00", "01", "10", "11"):
        banks, skills, state = prepare(cache / model, prior / model, model, tag)
        partner = tag[0] + str(1 - int(tag[1]))
        other = prepare(cache / model, prior / model, model, partner)[2]
        verified = links(root, tag)
        fit = _profile(state, banks, verified)
        points, weights = views(cache / model, tag, "fresh", skills, banks)
        target = gold(root, tag, "fresh")
        valid = _pieces(state, banks, fit, weights, *points)
        clean = _choice(valid["scores"][:, 0])
        for name in ("sham", "left", "right", "outcome", "operator", "upstream"):
            args = list(points)
            w = [dict(t) for t in weights]
            if name in ("left", "right", "outcome", "upstream"):
                slot = {"left": 0, "right": 1, "outcome": 2, "upstream": 0}[name]

                # Move projected feature after computing its independent reference. For upstream,
                # move the raw anchor evidence as well (valid alternate item).
                def shift(a):
                    if slot == 2:
                        return np.roll(a, 1, axis=1)
                    return np.roll(
                        a.reshape(-1, 4, 4, *a.shape[1:]), 1, axis=slot + 1
                    ).reshape(a.shape)

                args[slot] = shift(args[slot])
                if name == "upstream":
                    w[slot] = {key: shift(val) for key, val in w[slot].items()}
                # For isolated faults the independently measured posterior stays intact.
            obs = _pieces(state, banks, fit, w, *args)
            s = obs["scores"]
            if name == "operator":
                # Failure replaces the frozen predictor. The trusted corrective
                # path (bit 8) remains intact.
                s[:, :8] = _pieces(other, banks, fit, w, *args)["scores"][:, :8]
            broken = _choice(s[:, 0])
            proposed = _choice(s[:, 15])
            row = totals[name]
            safe = clean == target
            failed = safe & (broken != target)
            row["clean_right"] += int(safe.sum())
            row["induced"] += int(failed.sum())
            row["recovered"] += int((failed & (proposed == target)).sum())
            row["new_damage_if_always"] += int(
                (safe & (broken == target) & (proposed != target)).sum()
            )
            row["screened_recovery"] += int(
                (failed & (proposed == target) & (obs["support"] > 0.90)).sum()
            )
            for i in np.flatnonzero(failed):
                info = _diagnose(s[i], broken[i], proposed[i])
                row[info["status"]] += 1
                row["exact"] += int(
                    info["paths"] == [[name]] and proposed[i] == target[i]
                )
                row["listed"] += int(
                    any(name in p for p in info["paths"]) and proposed[i] == target[i]
                )
        # Negative control. Switch the verified response profile between two
        # worlds with identical texts. Test if predictions follow response data.
        neg = _profile(state, banks, links(root, partner))
        moved = _choice(
            _pieces(state, banks, neg, weights, *points)["programs"]["inverse"]
        )
        y2 = gold(root, partner, "fresh")
        diff = target != y2
        totals["wrong_profile"].update(
            dict(
                changed_truth=int(diff.sum()),
                follows_other=int((diff & (moved == y2)).sum()),
                retains_source=int((diff & (moved == target)).sum()),
            )
        )
    return dict(totals)


if __name__ == "__main__":
    print(
        json.dumps(
            {m: audit(*map(Path, sys.argv[1:]), m) for m in ("qwen", "smol")},
            sort_keys=True,
            indent=1,
        )
    )
