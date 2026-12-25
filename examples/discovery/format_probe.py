"""Exploratory frozen-model diagnostic. Uses development reviews only."""

from pathlib import Path
from catalog import panel, write
from fit import Evolve, config, mx, _pads
import argparse
import numpy as np


def probe(e, spec):
    letters = [" A", " B", "A", "B"]
    ids = [e.tok.encode(s) for s in letters]
    if any(len(x) != 1 for x in ids) or len(set(v[0] for v in ids)) != 4:
        raise ValueError("Check answer tokens")
    ids = [x[0] for x in ids]

    def render(row, teaching):
        if not teaching:
            return row["x"]
        text = row["x"][0].splitlines()[0].removeprefix("Review: ")
        return [
            f"{text}\nA: negative B: positive\nAnswer:",
            f"{text}\nA: positive B: negative\nAnswer:",
        ]

    result = dict(ids=ids, profile=e.profile)
    for stage, original in (("teaching", True), ("development", False)):
        seq = [e.tok.encode(s) for r in spec["dev"] for s in render(r, original)]
        x, n = _pads(seq)
        data = []
        for j in range(0, len(seq), 32):
            h = e.net.model(x[j : j + 32])
            z = e._project(h[mx.arange(32), n[j : j + 32] - 1])
            data.append(np.asarray(z[:, mx.array(ids)]))
        result[stage] = np.vstack(data).reshape(-1, 2, 4).tolist()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("root", type=Path)
    p.add_argument("arch", choices=["q3", "s3"])
    a = p.parse_args()
    with Evolve(a.model, backend="mlx", config=config(3501), max_weight_gb=8) as e:
        result = probe(e, panel(a.root / "panels/reviews", "run"))
    write(a.root / a.arch / "format.json", result)
