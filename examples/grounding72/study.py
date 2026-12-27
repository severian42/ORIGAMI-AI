"""Model-independent geometry, fitted and evaluated in independent phases."""

import json, time, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from origami.evolve.latent70 import _Skill
from origami.evolve.ground72 import (
    _Bank,
    _profile,
    _pieces,
    _choice,
    _score,
    _predict,
    _minimal,
    _diagnose,
    _choose,
    _confirm,
    _screen,
)
from origami.evolve.engram_memory import unit


def read(f):
    return json.loads(f.read_text())


def links(root, tag):
    # Derive verified observations through 7.1's training records only.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators71"))
    from design import triples

    grouped = read(root / (tag[0] + "train.json"))
    groups = [
        {s: i for i, cluster in enumerate(grouped[k]) for s in cluster}
        for k in ("left", "right", "destination")
    ]
    return sorted(
        set(tuple(m[v] for m, v in zip(groups, t)) for t in triples(root, tag))
    )


def indices(panel, part):
    # No policy outcomes or query topic IDs reach the prediction code.
    times = dict(dev=2, confirm=2, fresh=4, learned=2, old=8)[part]
    shift = dict(dev=1, confirm=1, fresh=0, learned=2, old=0)[part]
    rows = []
    for g in range(6):
        for t in range(times):
            for i in range(4):
                for j in range(4):
                    rows.append(
                        (
                            (4 * g + i) * times + t,
                            (4 * ((g + shift) % 6) + j) * times + t,
                            t,
                        )
                    )
    return np.array(rows).T


def gold(root, tag, part):
    (a, b), d = read(root / (tag[0] + "truth.json"))["policies"][int(tag[1])]
    i, j, t = indices(tag[0], part)
    n = max(t) + 1
    return np.array(
        [d[(a[x // 4][x % 4] + b[z // 4][z % 4]) % 4] for x, z in zip(i // n, j // n)]
    )


def order(tag):
    a = np.random.default_rng(71813 + int(tag[0])).permutation(4)
    return np.stack([a, np.roll(a, 1)])


def prepare(cache, prior, model, tag):
    banks = []
    skills = []
    for key, num in zip(("left", "right", "destination"), (24, 24, 4)):
        k = tag[0] + key
        sk = _Skill(**load_file(prior / (k + ".safetensors")))
        train = np.load(cache / (k + "-train.npy"))
        assert len(train) == num * 16
        z = sk.project(train)
        banks.append(_Bank(train, z, np.repeat(np.arange(num), 16)))
        skills.append(sk)
    state = load_file(prior / (model + tag + ".safetensors"))
    return banks, skills, state


def views(cache, tag, part, skills, banks):
    point = []
    weights = []
    for role, sk, bank in zip(("left", "right", "destination"), skills, banks):
        data = np.load(cache / (tag[0] + role + "-" + part + ".npy"))
        v = sk.project(data)
        point.append(v)
        weights.append(bank.weights(data, v))
    i, j, t = indices(tag[0], part)
    keys = np.arange(4)[None, :] * (max(t) + 1) + t[:, None]
    at = [i, j, keys]
    return [v[ids] for v, ids in zip(point, at)], [
        {k: w[ids] for k, w in view.items()} for view, ids in zip(weights, at)
    ]


def natural(cache, tag, skills, banks, panels):
    out = {}
    for index, name in enumerate(["left", "right"]):
        k = tag[0] + name
        group = read(panels / "natural.json")[k]
        gold = np.repeat(np.arange(len(group)), list(map(len, group)))
        data = np.load(cache / (k + "-natural.npy"))
        pred = banks[index].weights(data, skills[index].project(data))
        out[k] = dict(
            gold=gold.tolist(),
            pred={name: _choice(a).tolist() for name, a in pred.items()},
        )
    return out


def freeze(d, name, result, x, z, k):
    data = {
        s: result[s]
        for s in (
            "scores",
            "base",
            "repair",
            "grounded_keys",
            "rival",
            "rival_keys",
            "support",
            "confidence",
            "conventional",
            "ridge_support",
        )
    }
    np.savez(
        d / (name + ".npz"),
        **data,
        **{"pred_" + key: value for key, value in result["programs"].items()},
        x=x,
        z=z,
        keys=k,
    )


def run(stage, root, panels, cache, prior, dest):
    from dataclasses import asdict

    dev = stage == "dev"
    if stage not in ["dev", "test"]:
        raise ValueError("Unknown phase")
    parts = ["dev"] if dev else ["confirm", "fresh", "learned", "old"]
    for model in ("qwen", "smol"):
        c = cache / model
        for tag in ["00", "01", "10", "11"]:
            path = dest / model / tag
            if dev:
                path.mkdir(parents=True, exist_ok=False)
            start = time.monotonic()
            banks, skills, state = prepare(c, prior / model, model, tag)
            tie = links(root, tag)
            assert len(tie) == 384
            profile = _profile(state, banks, tie)
            times = dict(setup=time.monotonic() - start, error=profile["loss"])
            if not dev:
                np.savez(
                    path / "anchors.npz",
                    **profile,
                    **{k: b.center for k, b in zip(("x", "z", "y"), banks)},
                )
                if tag[1] == "0":
                    (path / "natural.json").write_text(
                        json.dumps(natural(c, tag, skills, banks, panels))
                    )
            for part in parts:
                t = time.monotonic()
                (x, z, k), evidence = views(c, tag, part, skills, banks)
                v = time.monotonic()
                result = _pieces(state, banks, profile, evidence, x, z, k)
                times[part] = dict(views=v - t, proposals=time.monotonic() - v)
                freeze(path, part, result, x, z, k)
                if dev:
                    truth = gold(root, tag, part)
                    preds = {
                        key: _choice(val) for key, val in result["programs"].items()
                    }
                    gate = _choose(
                        preds["base"], preds["inverse"], result["support"], truth, 3
                    )
                    print(
                        model,
                        tag,
                        "loss",
                        np.round(profile["loss"], 4),
                        {key: int((val == truth).sum()) for key, val in preds.items()},
                        "agreement",
                        int((result["support"] >= 0).sum()),
                        "gate",
                        round(gate.threshold, 3),
                        gate.enabled,
                        flush=True,
                    )
            (path / (stage + "-cost.json")).write_text(json.dumps(times))


if __name__ == "__main__":
    run(sys.argv[1], *map(Path, sys.argv[2:]))
