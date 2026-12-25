"""Small local smoke test. Both orderings must identify the same invoice."""

import argparse, json
from origami.evolve import Evolve, EvolveConfig, StrategyDiscovery


def lesson():
    rows = []
    for i, (a, b) in enumerate(
        [
            (16, 23),
            (49, 42),
            (35, 51),
            (74, 62),
            (81, 68),
            (19, 44),
            (57, 59),
            (26, 24),
            (68, 89),
            (44, 27),
            (87, 84),
            (32, 39),
            (36, 38),
            (93, 91),
            (74, 78),
            (57, 53),
        ]
    ):

        def question(u, v):
            return f"Invoice A is ${u}. Invoice B is ${v}. Which invoice costs more? Reply A or B. Answer:"

        rows.append(
            dict(id=f"invoice-{i}", x=[question(a, b), question(b, a)], y=int(b > a))
        )
    return dict(
        train=rows[:8],
        development=rows[8:12],
        holdout=rows[12:],
        labels=[" A", " B"],
        inverse=[1, 0],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--backend", choices=["hf", "mlx"], default="hf")
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    cfg = EvolveConfig(depth=2, rank=2, tokens=6, batch=4, candidates=0)
    with Evolve(
        a.model, backend=a.backend, device=a.device, config=cfg, max_weight_gb=8
    ) as model:
        result = model.discover(
            **lesson(), plan=StrategyDiscovery(blocks=8), keep_evidence=True
        )
    StrategyDiscovery.verify_decision(result)
    print(json.dumps(result, indent=2, allow_nan=False))
