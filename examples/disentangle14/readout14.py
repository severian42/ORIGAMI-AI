"""Secondary diagnostics from already saved paired scores. No model calls or fitting."""

from pathlib import Path
import sys
import numpy as np
from origami.evolve.nexus import _read, _atomic, digest
from origami.evolve.position_projection import remove_position_bias


def results(entries, task):
    # The log stores target and target-minus-other per row. Recover a single
    # column order by token identifier before any debiasing. No best sign fit.
    token = np.array([r["labels"] for r in entries])
    if not all(len(set(row)) == 2 for row in token.tolist()):
        raise ValueError("Non-binary task")
    low = token.min(axis=1, keepdims=True)
    gold = token == low

    def scores(method):
        s = np.array([r["runs"][method]["margin"] for r in entries], float)
        return np.where(gold, s, -s)

    raw = scores("native")
    swapped = raw[:, [4, 5, 6, 7, 0, 1, 2, 3]]
    # This alternative explicitly knows whether the query is ordinal.
    pool = (raw + swapped * (1 if task == "role" else -1)) * 0.5
    output = remove_position_bias(raw[:, :, None])[:, :, 0]

    def score(x):
        selected = x > 0
        one = selected == gold
        alt = (x >= 0) == gold
        return dict(
            correct=int(one.sum()),
            ties=int((x == 0).sum()),
            alternate=int(alt.sum()),
            complete=int(one.all(1).sum()),
            changes=int((selected[:, :4] != selected[:, 4:]).sum()),
        )

    return {
        k: score(v)
        for k, v in dict(
            native=raw,
            hidden=scores("erase"),
            rotation=scores("position_control"),
            output=output,
            paired=pool,
        ).items()
    }


def shared(panel, reference, other):
    predictions = []
    for arm in [reference, other]:
        a = arm["predictions"]["primary"]["role_answers"]
        valid = []
        moves = []
        hit = []
        for i, case in enumerate(panel):
            names = {v["answer"] for v in case["role"]}
            for j in range(4):
                x, y = a[8 * i + j], a[8 * i + j + 4]
                valid.append(x in names and y in names)
                moves.append(x != y)
                hit.append(x == y == case["role"][j]["answer"])
        predictions.append(tuple(np.asarray(z) for z in (valid, moves, hit)))
    keep = predictions[0][0] & predictions[1][0]
    return dict(
        n=int(keep.sum()),
        flips=[int(x[1][keep].sum()) for x in predictions],
        stable_correct=[int(x[2][keep].sum()) for x in predictions],
    )


def run(root):
    s = _read(root / "results.json")
    out = {}
    for name in s["runs"]:
        m, seed = name.split("-")[:2]
        folder = root / "audit" / m
        p = _read(folder / "panel.json")["inputs"]
        z = _read(folder / (name + ".json"))
        if z["history"] != s["history"] or digest(p) != s["inputs"]:
            raise ValueError("Audit mismatch")
        ref = z if seed == "base" else _read(folder / (m + "-" + seed + "-ce.json"))
        out[name] = dict(
            common=shared(p["primary"], ref, z),
            role=results(z["details"][::2], "role"),
            order=results(z["details"][1::2], "order"),
        )
    _atomic(root / "readout.json", dict(history=s["history"], runs=out))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
