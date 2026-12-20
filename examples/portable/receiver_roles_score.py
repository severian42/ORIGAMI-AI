"""Score full two-by-two response profiles from receiver_roles.py."""

import re, json, sys
from pathlib import Path
import numpy as np
from receiver_roles import cases, inspect_frame
from origami.portable.memory import keys

RULES = ("preserve", "pool", "contrast", "adaptive", "reverse", "short")


def lexical(notes, q):
    selected, words = inspect_frame(notes, q)
    if len(words) != 2:
        return ""
    # Pick the changed value whose surrounding clause has greater query overlap.
    for j in sorted(selected):
        clauses = re.split(r"\b(?:and|but)\b", notes[j], flags=re.I)
        if len(clauses) != 2:
            continue
        scores = [len(keys(c) & keys(q)) for c in clauses]
        pos = int(scores[1] > scores[0])
        return words[pos]
    return words[0]


def score(paths):
    fixtures = {
        (i, s, r): (notes, q, x.lower(), sel) for i, s, r, notes, q, x, sel in cases()
    }
    panels = {}
    setup = {}
    for path in paths:
        header, *rows = map(json.loads, Path(path).read_text().splitlines())
        m = header["model"]
        assert m not in panels
        setup[m] = header
        grid = {(d["case"], d["swap"], d["role"], d["policy"]): d for d in rows}
        assert len(grid) == len(rows) and set(grid) == {
            (*k, p) for k in fixtures for p in RULES
        }
        for k in fixtures:
            assert (
                len(
                    {
                        tuple(
                            grid[(*k, p)]["work"][w]
                            for w in ("prefills", "prompt_tokens", "generated_tokens")
                        )
                        for p in RULES[:-1]
                    }
                )
                == 1
            )
            assert len({tuple(grid[(*k, p)]["selected"]) for p in RULES}) == 1
        panels[m] = grid
    output = dict(setup=setup, model_order=list(panels))
    data = {}
    for p in RULES:
        data[p] = np.array(
            [
                [
                    grid[(*k, p)]["text"].lower() == fixture[2]
                    for k, fixture in fixtures.items()
                ]
                for grid in panels.values()
            ],
            int,
        )
    ref = data["adaptive"]
    ing = [g[(*k, "adaptive")] for g in panels.values() for k in fixtures]
    output["ingest"] = {w: sum(x["ingest"][w] for x in ing) for w in ing[0]["ingest"]}
    output["recovered"] = sum(
        set(x["selected"]) == fixtures[x["case"], x["swap"], x["role"]][3] for x in ing
    )
    output["lexical"] = len(panels) * sum(
        lexical(n, q).lower() == x for n, q, x, _ in fixtures.values()
    )
    output["first_slot"] = len(panels) * sum(
        inspect_frame(n, q)[1][0].lower() == x for n, q, x, _ in fixtures.values()
    )
    for p, v in data.items():
        rows = [grid[(*k, p)] for grid in panels.values() for k in fixtures]
        output[p] = dict(
            total=int(v.sum()),
            by_model=v.sum(1).tolist(),
            both_questions=int(v.reshape(-1, 2).prod(-1).sum()),
            all_four=int(v.reshape(-1, 4).prod(-1).sum()),
            gain=int((ref > v).sum()),
            harm=int((ref < v).sum()),
            abstain=sum(x["action"] == "abstain" for x in rows),
            work={w: sum(x["work"][w] for x in rows) for w in rows[0]["work"]},
        )
    effects = np.array(
        [
            (ref - data[p]).reshape(len(panels), -1, 4).mean((0, 2))
            for p in ["preserve", "pool", "contrast"]
        ]
    )
    draws = np.random.default_rng(292).integers(
        0, effects.shape[1], (20000, effects.shape[1])
    )
    output["delta"] = float(effects.mean(1).min())
    output["interval"] = np.quantile(
        effects[:, draws].mean(2).min(0), [0.025, 0.975]
    ).tolist()
    return output


if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1:]), indent=2))
