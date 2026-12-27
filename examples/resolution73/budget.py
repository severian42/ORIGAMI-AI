"""Budget replay with no look-ahead. The corruption sensitivity is an offline stress test."""

import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from recount import result, sample
from study import TAGS, rows


def replay(root, be, model):
    by_limit = {}
    pool = defaultdict(list)
    for tag in TAGS:
        out, y, questions, _, _, _ = sample(root, be, model, tag, "new")
        for name in ("active", "entropy", "ridge", "random"):
            scores = np.array(
                [
                    (
                        (
                            min(q["mass"], 1 - q["mass"])
                            if name == "entropy"
                            else q["value"]
                        )
                        if q
                        else -1
                    )
                    for q in questions[name]
                ]
            )
            if name == "random":
                scores = np.random.default_rng(73070 + int(tag)).random(len(scores))
            pool[name + "_order"].append(
                np.argsort(np.argsort(-scores, kind="stable")) / len(scores)
            )
        pool["group"].append(rows("new")[0] // 4 + 4 * int(tag[0]))
        for key, v in dict(out, y=y).items():
            pool[key].append(v)
    a = {k: np.concatenate(v, axis=-1) for k, v in pool.items()}
    y = a["y"]
    for pct in [0, 5, 10, 15, 20, 25, 40, 50, 75, 100]:
        candidates = {}
        for name in ("active", "entropy", "ridge", "random"):
            selected = a[name + "_order"] < pct / 100
            candidates[name] = np.where(selected, a[name], a["passive"])
        chosen = candidates["active"]
        # The same one-bit question is deliberately answered with the opposite sign.
        false = np.where(a["active_order"] < pct / 100, a["wrong"], a["passive"])
        benefit = int((chosen == y).sum() - (a["passive"] == y).sum())
        fragility = int((chosen == y).sum() - (false == y).sum())
        summary = {
            name: result(a["passive"], z, y, a["group"])
            for name, z in candidates.items()
        }
        summary["vs_entropy"] = result(candidates["entropy"], chosen, y, a["group"])
        summary["wrong"] = int((false == y).sum())
        summary["flip_break_even"] = benefit / fragility if fragility else None
        by_limit[str(pct)] = summary
    return by_limit


if __name__ == "__main__":
    print(
        json.dumps(
            {m: replay(Path(sys.argv[1]), sys.argv[2], m) for m in ["qwen", "smol"]},
            indent=1,
            sort_keys=True,
        )
    )
