from pathlib import Path
import numpy as np
import json, sys
from collections import defaultdict, Counter
from recount import sample, result, unpack
from study import read, rows, TAGS, NAMES, layout


def score(root, be, model):
    values = defaultdict(list)
    cost = Counter()
    for tag in TAGS:
        rec = read(root / be / model / tag / "reuse.json")
        out, y, asked, _, _, _ = sample(root, be, model, tag, "new")
        i, j, _ = rows("new")
        keep = i != j
        values["group"].append(i[keep] // 4 + int(tag[0]) * 4)
        for k, a in dict(passive=out["passive"], fresh=out["active"], truth=y).items():
            values[k].append(a[:, keep])
        cost["seconds"] += rec["seconds"]
        cost["initial_probes"] += 2 * sum(
            q is not None for q, x in zip(asked["active"], ~keep) if x
        )
        for stream in rec["records"]:
            cost.update(
                dict(
                    approved=len(stream["facts"]),
                    reviewed=stream["reviewed"],
                    reused=sum(c > 0 for c in stream["reused"]),
                    hits=sum(stream["reused"]),
                )
            )
        for key in ("memory", "reversed"):
            r = dict(
                names=NAMES,
                layout=layout(tag).tolist(),
                batches=[v["reads"][key] for v in rec["records"]],
            )
            values[key].append(unpack(r, tag, int(keep.sum())))
    arrays = {k: np.concatenate(v, axis=-1) for k, v in values.items()}
    y = arrays.pop("truth")
    group = arrays.pop("group")
    return dict(
        stats={k: result(arrays["passive"], v, y, group) for k, v in arrays.items()},
        cost=cost,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            {m: score(Path(sys.argv[1]), sys.argv[2], m) for m in ["qwen", "smol"]},
            sort_keys=True,
            indent=1,
        )
    )
