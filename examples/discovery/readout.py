"""Post-lock diagnostic. Cannot modify any strategy, decision, checkpoint or test outcome."""

from catalog import read, panel, SEEDS
from origami.evolve import reciprocal_readout
import argparse, json
from pathlib import Path
import numpy as np


def describe(z, y, calibration):
    sign = (1 - 2 * np.asarray(y))[:, None] * np.array([[1, -1]])
    d = z[:, :, 0] - z[:, :, 1]
    anchor = np.median(calibration[:, :, 0] - calibration[:, :, 1])

    def count(m):
        return int((m > 0).all(1).sum())

    matched = (d[:, 0] - d[:, 1]) * sign[:, 0]
    shuffled = (d[:, 0] - np.roll(d[:, 1], 1)) * sign[:, 0]
    np.testing.assert_array_equal(
        reciprocal_readout(z, [1, 0])["classes"][:, 0] == y, matched > 0
    )
    return dict(
        pairs=len(z),
        independent=((sign * d) > 0).sum(0).tolist(),
        a=int((d > 0).sum()),
        ties=int((d == 0).sum()),
        both=count(sign * d),
        centered=count(sign * (d - anchor)),
        paired=int((matched > 0).sum()),
        shifted=int((shuffled > 0).sum()),
        gap=float(d.mean()),
        contrast=float(matched.mean()),
    )


def inspect(root, arch):
    spec = panel(root / "panels/reviews", "run")
    labels = np.array([r["y"] for r in spec["dev"]])
    probe = read(root / arch / "format.json")
    dev = {}
    for key in ("teaching", "development"):
        for name, z in zip(
            ("space", "letter"), np.split(np.array(probe[key]), 2, axis=2)
        ):
            dev[key + "-" + name] = describe(z, labels, z)
    test = panel(root / "panels/reviews", "answers")
    job = root / arch / "reviews"
    lock = read(root / "locked.json")[arch]["reviews"]
    ev = read(job / "evaluation/eval.json")
    out = {}
    with np.load(job / "evaluation/scores.npz", allow_pickle=False) as f:
        for s in map(str, SEEDS):
            path = job / s
            dst = lock[s]["persistent"]
            setup = read(path / "setup.json")
            if probe["profile"] != setup["profile"] or probe["ids"][:2] != ev["ids"]:
                raise ValueError("Wrong model or token")
            base = np.array(setup["base"])
            out["base"] = describe(f["base"].reshape(-1, 2, 2), test, base)
            k = ev["assignments"][s]["persistent"]
            z = (
                base
                if k == "base"
                else np.array(read(path / dst["choice"] / f'{dst["block"]}.json')["z"])
            )
            out[s] = describe(f[k].reshape(-1, 2, 2), test, z)
    return dict(development=dev, held=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    if not (root / "results.json").exists():
        raise ValueError("Complete primary scoring first")
    print(
        json.dumps(
            {a: inspect(root, a) for a in ("q3", "s3")}, indent=2, allow_nan=False
        )
    )
