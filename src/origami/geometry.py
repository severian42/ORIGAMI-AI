"""Descriptive geometry of measured interventions in capability space."""

import numpy as np


def geometry(result):
    """Weighted distances and centered spectrum. Inputs are from the probe split."""
    y = np.asarray(result["singles"], float)
    v = np.array(result["weights"], float)
    x = (y - y.mean(0)) * np.sqrt(v)
    s = np.linalg.svd(x, compute_uv=False)
    mass = s * s
    frac = mass / mass.sum() if mass.sum() > 0 else mass
    rank = float(1 / (frac @ frac)) if frac.sum() > 0 else 0.0
    names = result["recipe"]["sources"]
    distance = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    pairs = []
    for p in result["pairs"]:
        i, j = p["i"], p["j"]
        residual = np.asarray(p["gain"]) - (y[i] + y[j]) / 2
        pairs.append(
            dict(
                left=names[i],
                right=names[j],
                distance=float(distance[i, j]),
                residual=residual.tolist(),
                mean_residual=float(residual @ v),
                rms_residual=float(np.linalg.norm(residual * np.sqrt(v))),
            )
        )
    return dict(
        distance=distance.tolist(),
        spectrum=frac.tolist(),
        effective_rank=rank,
        pairs=pairs,
        skills=result["skills"],
        sources=names,
    )
