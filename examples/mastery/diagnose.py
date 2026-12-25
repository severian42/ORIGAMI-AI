"""Post-hoc attribution of two-view gains. No refit or threshold search."""

import json, argparse
from pathlib import Path
import numpy as np
from corpus import fetch
from select_receiver import split, classify
from audit import exact
from origami.evolve import reciprocal_readout


def compare(scores, truth):
    z = scores.astype(float)
    a = classify(z[:, 0])
    b = classify(z[:, 1, ::-1])
    da, db = (a == truth), (b == truth)
    margins = np.diff(np.sort(z, axis=2)[:, :, -2:], axis=2)[:, :, 0]
    copy = np.where(margins[:, 0] >= margins[:, 1], a, b)
    gated = reciprocal_readout(z, list(reversed(range(9))))
    both = da & db
    combined = gated["classes"][:, 0] == truth
    items = da.sum() + db.sum()
    return dict(
        n=len(a),
        original=int(both.sum()),
        copy_first=int(da.sum()),
        copy_second=int(db.sum()),
        more_confident=int((copy == truth).sum()),
        pooled=int(combined.sum()),
        gains_both_wrong=int((combined & ~da & ~db).sum()),
        incorrect_despite_agreement=int((gated["agree"] & ~combined).sum()),
        agreed=int(gated["agree"].sum()),
        raw_items=int(items),
        item_delta=int(combined.sum() * 2 - items),
    )


def analyse(root, chain, arch):
    if chain:
        ids = np.array(fetch(root / "chains", "reserved"))
        rows = fetch(root / "chains", "text")
        y = exact(np.array([p + [-1] * (5 - len(p)) for p in rows]))[ids]
    else:
        ix, targets = split(root / "cases", "test")
        ids = ix[:, 0] // 2
        y = targets[:, 0]
    path = root / (("c" if chain else "") + arch)
    report = {}
    modes = ["plain", "hard", "guided"] + (["adaptive"] if chain else [])
    with np.load(path / "read.npz") as out:
        for name in modes:
            z = np.vstack(
                [
                    out[f"{name}-{seed}/full"].reshape(-1, 2, 9)[ids]
                    for seed in (3407, 3413)
                ]
            )
            report[name] = compare(z, np.tile(y, 2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            {
                ("c" if chain else "") + arch: analyse(a.root, chain, arch)
                for chain in [False, True]
                for arch in ("q3", "s3")
            },
            sort_keys=True,
            indent=2,
        )
    )
