"""Independent corroboration. No class IDs enter either the predictors or the guard."""

import json, time, sys
from pathlib import Path
import numpy as np
from origami import LatentComposer
from origami.evolve.attention70 import features
from origami.evolve.operator71 import _route
from study import read, links, indices, prepare, order, _profile, _pieces, _choice
from route import NAMES


def extra_views(inputs, tag, skills, banks, shift):
    # Build side information outside the model. Missing descriptions veto action.
    grid = np.array(
        [
            (4 * g + i, 4 * ((g + shift) % 6) + j)
            for g in range(6)
            for i in range(4)
            for j in range(4)
        ]
    )
    columns = [*grid.T, np.tile(np.arange(4), (len(grid), 1))]
    valid = np.ones((len(grid), 3), bool)
    points = []
    weights = []
    for role, idx, bank, sk in zip(
        ("left", "right", "destination"), columns, banks, skills
    ):
        raw, available = inputs[tag[0] + role]
        valid &= available[idx].reshape(len(grid), -1, 3).all(axis=1)
        z = sk.project(raw.reshape(-1, raw.shape[-1]))
        point = z.reshape(*raw.shape[:2], -1)
        weight = bank.weights(raw.reshape(-1, raw.shape[-1]), z)
        points.append(point[idx])
        weights.append(
            {k: v.reshape(*raw.shape[:2], -1)[idx] for k, v in weight.items()}
        )
    for view in range(3):
        yield valid[:, view], [p[..., view, :] for p in points], [
            {k: x[..., view, :] for k, x in w.items()} for w in weights
        ]


def run(base, backend, model, path):
    dest = base / "extra" / backend / model
    dest.mkdir(exist_ok=False, parents=True)
    extra = read(base / "extra" / "extra.json")
    inputs = {}
    start = time.perf_counter()
    with LatentComposer(path, backend=backend) as m:
        selection = m.calibrate()
        before = time.perf_counter()
        for role, rows in extra.items():
            # A filler keeps tensor dimensions consistent. No result using a filler is scored.
            available = np.array([[bool(t) for t in row] for row in rows])
            actual = [s for row in rows for s in row if s]
            x = features(m._n, m._inputs(actual, set()))
            raw = np.empty((*available.shape, x.shape[1]), dtype=x.dtype)
            raw[:] = x[0]
            raw[available] = x
            inputs[role] = (raw, available)
            np.savez(dest / (role + ".npz"), raw=raw, available=available)
        stamp = time.perf_counter()
        cost = dict(sites=selection, setup=before - start, capture=stamp - before)
        for tag in ("00", "01", "10", "11"):
            banks, skills, state = prepare(
                base / "capture" / backend / model,
                base / "sources" / backend / model,
                model,
                tag,
            )
            profile = _profile(state, banks, links(base / "sources/panel71", tag))
            for shift in (0, 1, 2):
                records = {}
                for view, (valid, (x, z, k), w) in enumerate(
                    extra_views(inputs, tag, skills, banks, shift)
                ):
                    res = _pieces(state, banks, profile, w, x, z, k)
                    scores = dict(
                        valid=valid,
                        support=res["support"],
                        inverse=_choice(res["programs"]["inverse"]),
                        ridge=_choice(res["programs"]["ridge"]),
                        ridge_support=res["ridge_support"],
                    )
                    if view == 2 and shift != 1:
                        for arm, key in [
                            ("base", "keys"),
                            ("repair", "grounded_keys"),
                            ("rival", "rival_keys"),
                        ]:
                            batches = []
                            q = res[arm]
                            keys = k if key == "keys" else res[key]
                            for row in order(tag):
                                batches.append(
                                    [
                                        _route(
                                            m,
                                            NAMES,
                                            q[i : i + 32],
                                            keys[i : i + 32, row],
                                        )[0]
                                        for i in range(0, len(q), 32)
                                    ]
                                )
                            records[arm] = dict(
                                batches=batches, names=NAMES, order=order(tag).tolist()
                            )
                    np.savez(dest / f"{tag}-{shift}-{view}.npz", **scores)
                if records:
                    (dest / f"{tag}-{shift}.json").write_text(json.dumps(records))
        cost.update(measure_and_route=time.perf_counter() - stamp)
        (dest / "cost.json").write_text(json.dumps(cost))
        print(model, backend, cost["capture"], cost["measure_and_route"], flush=True)


if __name__ == "__main__":
    base, backend, q, s = sys.argv[1:]
    if backend == "mlx":
        import mlx.core as mx

        mx.set_cache_limit(256 * 1024**2)
    for name, path in zip(("qwen", "smol"), (q, s)):
        run(Path(base), backend, name, path)
