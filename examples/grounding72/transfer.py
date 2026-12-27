"""From scratch on new concepts. Export proposals without evaluation labels."""

import time, sys, json
from pathlib import Path
import numpy as np
from origami import LatentComposer, RelationalOperator, ConceptGrounder
from origami.evolve.ground72 import _pieces, _choice, _stable, _concepts, _agreement
from origami.evolve.operator71 import _route
from study import read, order
from route import NAMES

# design imports its own capture helper
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators71"))
from design import triples

ROLES = ["left", "right", "destination"]
SPLITS = {"dev": 1, "confirm": 1, "protect": 2, "new": 0, "learned": 3}


def positions(part):
    n = 2 if part in ["new", "learned"] else 1
    return np.array(
        [
            (4 * g + i, 4 * ((g + SPLITS[part]) % 6) + j, t)
            for g in range(6)
            for t in range(n)
            for i in range(4)
            for j in range(4)
        ]
    ).T


def propose(grounder, part, content):
    i, j, t = positions(part)
    results = []
    ids = {"mix": [], "ridge": []}
    for v in range(3):
        z = []
        ws = []
        for r, (role, id_list) in enumerate(
            zip(ROLES, [i, j, np.tile(np.arange(4), (len(i), 1))])
        ):
            entries = content[role]
            n = len(entries[0]) // 3
            raw, code = grounder._encode(
                r, [x for g in entries for x in g[v::3]], set()
            )
            idx = id_list * n + (t[:, None] if r == 2 else t)
            z.append(code[idx])
            ws.append(
                {k: a[idx] for k, a in grounder._banks[r].weights(raw, code).items()}
            )
        if not results:
            keys = z[-1]
        results.append(
            _pieces(grounder._op._state, grounder._banks, grounder._fit, ws, *z)
        )
        for mode in ids:
            ids[mode].append(_concepts(ws, mode))
    data = results[0]
    summary = dict(keys=keys, scores=data["scores"])
    for k in ("base", "rival", "repair", "grounded_keys", "rival_keys"):
        summary[k] = data[k]
    for mode, method, conf in [
        ("mix", "inverse", "support"),
        ("ridge", "ridge", "ridge_support"),
    ]:
        pred = [_choice(v["programs"][method]) for v in results]
        h = _agreement(pred[0], pred, [v[conf] for v in results])
        summary[mode + "_ids"] = np.stack(ids[mode])
        summary[mode + "_choices"] = np.stack(pred)
        summary[mode + "_clear"] = h
        summary[mode + "_stable"] = _stable(ids[mode])
    return summary


def route(m, data, tag):
    out = {}
    for k, s in [
        ("base", "keys"),
        ("repair", "grounded_keys"),
        ("rival", "rival_keys"),
    ]:
        q, keys = data[k], data[s]
        t = time.perf_counter()
        results = []
        for row in order(tag):
            results.append(
                [
                    _route(m, NAMES, q[a : a + 32], keys[a : a + 32, row])[0]
                    for a in range(0, len(q), 32)
                ]
            )
        out[k] = dict(
            batches=results,
            order=order(tag).tolist(),
            names=NAMES,
            seconds=time.perf_counter() - t,
        )
    return out


def run(root, backend, model, path):
    out = root / backend / model
    out.mkdir(exist_ok=False, parents=True)
    start = time.perf_counter()
    train = read(root / "0train.json")
    groups = [train[k] for k in ROLES]
    approved = {
        (k, g[0], s)
        for k, b in zip(("left", "right", "outcome"), groups)
        for g in b
        for s in g
    }
    stats = {}
    with LatentComposer(path, backend=backend) as m:
        stats["calibration"] = m.calibrate()
        for name, items in read(root / "0skill.json").items():
            pairs = [(s[a], s[a + 1]) for s in items for a in range(0, len(s), 2)]
            allowed = set(pairs)
            stats[name] = m.fit(name, pairs, verify=lambda a, b: (a, b) in allowed)
            m.save_skill(name, out / (name + ".safetensors"))
        stats["setup"] = time.perf_counter() - start
        for tag in ("00", "01"):
            clock = time.perf_counter()
            obs = triples(root, tag)
            reg = set(obs)

            def check(*triple):
                return triple in reg

            op = RelationalOperator(m, *ROLES)
            stats[tag] = op.fit(
                obs,
                verify=check,
                rank=3,
                ridge=0.08 if model == "qwen" else 1.0,
                shrink=0.015,
                refine=3,
            )
            op.save(out / (tag + ".safetensors"))
            g = ConceptGrounder(op)
            stats[tag + "-ground"] = g.fit(
                *groups, obs, equivalent=lambda *key: key in approved, verify=check
            )
            stats[tag + "-fit"] = time.perf_counter() - clock
            for part in SPLITS:
                clock = time.perf_counter()
                data = propose(g, part, read(root / ("0" + part + ".json")))
                stats[tag + part] = time.perf_counter() - clock
                np.savez(out / (tag + part + ".npz"), **data)
                batch = route(m, data, tag)
                (out / (tag + part + ".json")).write_text(
                    json.dumps(batch, allow_nan=False)
                )
            print(
                model, backend, tag, round(time.perf_counter() - start, 2), flush=True
            )
        (out / "fit.json").write_text(
            json.dumps(dict(stats, total=time.perf_counter() - start))
        )


if __name__ == "__main__":
    root, backend, q, s = sys.argv[1:]
    if backend == "mlx":
        import mlx.core as mx

        mx.set_cache_limit(256 * 1024**2)
    for name, path in zip(("qwen", "smol"), (q, s)):
        run(Path(root), backend, name, path)
