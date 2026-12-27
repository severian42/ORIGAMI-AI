"""Score a prospective study with independent verification wording and no shared anchors."""

import json, sys
from pathlib import Path
import numpy as np
from recount import unpack, read
from transfer import positions, SPLITS
from origami.evolve.ground72 import _Gate, _confirm, _screen

ARMS = {
    "stable": ("mix", "repair", True),
    "vote": ("mix", "repair", False),
    "standard": ("ridge", "rival", True),
}


def sample(root, d, tag, part):
    i, j, _ = positions(part)
    (a, b), dest = read(root / "0truth.json")["policies"][int(tag[1])]
    y = np.asarray(
        [dest[(a[x // 4][x % 4] + b[z // 4][z % 4]) % 4] for x, z in zip(i, j)]
    )
    assert all(
        np.array_equal(
            np.sort(y.reshape(-1, 4, 4), axis=ax),
            np.broadcast_to(
                np.arange(4).reshape((1, 4, 1) if ax == 1 else (1, 1, 4)),
                (len(y) // 16, 4, 4),
            ),
        )
        for ax in (1, 2)
    )
    out = {
        k: unpack(t, tag, len(y)) for k, t in read(d / (tag + part + ".json")).items()
    }
    h = {}
    with np.load(d / (tag + part + ".npz")) as data:
        for label, (mode, key, stable) in ARMS.items():
            evidence = data[mode + "_clear"] > 0
            ids = data[mode + "_ids"]
            identical = ((ids >= 0) & (ids == ids[:1])).all(axis=(0, 2))
            assert np.array_equal(identical, data[mode + "_stable"])
            if stable:
                evidence &= identical
            h[label] = np.where(
                evidence & (out[key] == data[mode + "_choices"][0]), 1.0, -1.0
            )
    return out, h, y, i // 4


def table(z, baseline, y, clusters):
    dx = (z == y).astype(float) - (baseline == y)
    g = np.stack([dx[clusters == r].mean() for r in range(6)])
    boot = g[np.random.default_rng(728129).integers(0, 6, (10000, 6))].mean(1)
    return dict(
        n=len(y),
        correct=int((z == y).sum()),
        fix=int((dx == 1).sum()),
        loss=int((dx == -1).sum()),
        failed_changes=int(((z != baseline) & (z != y)).sum()),
        ci=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def score(root, backend, model):
    d = root / backend / model
    approved = {}
    for tag in ["00", "01"]:
        approved[tag] = {}
        validation = [
            sample(root, d, tag, key) for key in ("dev", "confirm", "protect")
        ]
        for name, (mode, key, stable) in ARMS.items():
            approved[tag][name] = []
            for row in (0, 1):
                g = _Gate(0, True, "pending")
                for j, (out, support, y, _) in enumerate(validation):
                    b = out["base"][row]
                    p = out[key][row]
                    g = _confirm(g, b, p, support[name][row], y, 3 if j < 2 else 0)
                    if j == 2 and not (b == y).any():
                        g = _Gate(0, False, "no previously correct answer")
                approved[tag][name].append(g.enabled)
    report = {"approved": approved}
    for part in ("new", "learned"):
        pool = {}
        for tag in ("00", "01"):
            out, h, y, group = sample(root, d, tag, part)
            for name, (mode, key, stable) in ARMS.items():
                out[name + "_raw"] = np.where(h[name] > 0, out[key], out["base"])
                out[name] = np.stack(
                    [
                        _screen(
                            _Gate(0, ok, ""), out["base"][j], out[key][j], h[name][j]
                        )
                        for j, ok in enumerate(approved[tag][name])
                    ]
                )
            for k, arr in dict(out, y=np.tile(y, 2), group=np.tile(group, 2)).items():
                pool.setdefault(k, []).extend(arr.ravel().tolist())
        pairs = {k: np.array(z) for k, z in pool.items()}
        y = pairs.pop("y")
        group = pairs.pop("group")
        report[part] = {k: table(z, pairs["base"], y, group) for k, z in pairs.items()}
        report[part]["vs_standard"] = table(
            pairs["stable"], pairs["standard"], y, group
        )
    return report


if __name__ == "__main__":
    print(
        json.dumps(
            {
                name: score(Path(sys.argv[1]), sys.argv[2], name)
                for name in ("qwen", "smol")
            },
            sort_keys=True,
            indent=1,
        )
    )
