"""Select recipes on development questions. Also used for offline verification."""

import json
from pathlib import Path
import numpy as np
from fit import sha, METHODS, RATES
from origami.evolve.adaptive import StrategyEvidence, select_strategy, BASE, RULES


def read(p):
    return json.loads(Path(p).read_bytes())


def menus():
    return (
        {
            "rotate" + str(j): [f"{m}-{(i+j)%4}" for i, m in enumerate(METHODS)]
            for j in range(4)
        }
        | {m: [f"{m}-{i}" for i in range(4)] for m in METHODS}
        | {"all": [f"{m}-{i}" for m in METHODS for i in range(4)]}
    )


def evidence(d):
    y = np.asarray(d["gold"])[:, None, None] ^ np.arange(2)
    correct = np.array(d["top"]) == np.take(d["labels"], y)
    signed = np.array(d["margin"]) * (1 - 2 * y)
    old = np.array(d["guard_top"]) == np.array(d["guard_gold"])
    return {
        k: StrategyEvidence(d["keys"], d["views"], h, s, o)
        for k, h, s, o in zip(d["names"], correct, signed, old, strict=True)
    }


def decide(root):
    path = root / "dev.json"
    d = read(path)
    if (
        d["views"] != ["dev1", "dev2"]
        or len(d["keys"]) != 96
        or set(d["names"]) != {BASE, *menus()["all"]}
    ):
        raise ValueError("Wrong development inputs")
    ev = evidence(d)
    choices = {
        rule: {
            name: select_strategy(ev[BASE], {k: ev[k] for k in group}, rule=rule)[
                "choice"
            ]
            for name, group in menus().items()
        }
        for rule in RULES
    }
    detail = select_strategy(ev[BASE], {k: v for k, v in ev.items() if k != BASE})
    best = choices["adaptive"]["all"]
    if best == BASE:
        best = min(
            menus()["all"],
            key=lambda k: (
                -detail["scores"][k]["complete"],
                -detail["scores"][k]["accuracy"],
                k,
            ),
        )
    return dict(
        source=sha(path),
        fit=sha(root / "fit.json"),
        choices=choices,
        detail=detail,
        ablate=best,
    )
