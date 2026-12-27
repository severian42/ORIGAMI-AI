"""Plan on frozen evidence. The responder receives a proposed consequence, never a target label."""

from pathlib import Path
import json, time, sys
from dataclasses import asdict
import numpy as np
from safetensors.numpy import load_file
from data import read
from origami.evolve.latent70 import _Skill
from origami.evolve.ground72 import _Bank, _profile, _table, _choice, _score
from origami.evolve.resolve73 import (
    _pack,
    _prior,
    _parts,
    _plan,
    _update,
    _rebuild,
    _direct,
    _predict,
    _probe,
)

ROLES = ("left", "right", "outcome")
TAGS = ("00", "01", "10", "11")
ARMS = ("operator", "passive", "active", "entropy", "random", "ridge", "wrong")
NAMES = [" Alice", " Bob", " Tom", " Lucy"]
REF = (tuple(range(16, 20)),) * 2


def layout(tag):
    a = np.random.default_rng(7322 + int(tag[0])).permutation(4)
    return np.stack([a, np.roll(a, 1)])


def rows(part):
    n, shift = {
        "dev": (3, 1),
        "confirm": (3, 1),
        "protect": (2, 2),
        "new": (5, 0),
        "practiced": (3, 3),
    }[part]
    return np.array(
        [
            (g * 4 + i, ((g + shift) % 4) * 4 + j, k)
            for g in range(4)
            for k in range(n)
            for i in range(4)
            for j in range(4)
        ]
    ).T


def build(root, be, model, tag):
    folder = root / "maps" / be / model / tag[0]
    src = root / "data" / tag[0]
    start = time.perf_counter()
    teach = read(src / "train.json")
    ids = [{t: i for i, g in enumerate(teach[r]) for t in g} for r in ROLES]
    reps = [[g[0] for g in teach[r]] for r in ROLES]
    observed = read(src / (tag[1] + "-observed.json"))
    links = sorted({tuple(m[t] for m, t in zip(ids, item)) for item in observed})
    assert len(links) == 272
    t = _table(links, (20, 20, 4))
    state = load_file(folder / (tag[1] + ".safetensors"))
    banks = []
    skills = []
    with np.load(folder / "train.npz") as cache:
        for role in ROLES:
            data = cache[role]
            raw = data.reshape(-1, data.shape[-1])
            sk = _Skill(**load_file(folder / (role + ".safetensors")))
            skills.append(sk)
            banks.append(
                _Bank(
                    raw, sk.project(raw), np.repeat(np.arange(len(data)), data.shape[1])
                )
            )
    profile = _profile(state, banks, links)
    pack = _pack(banks, profile, t, REF)
    book = {(i, j): k for i, j, k in links}
    return (
        folder,
        src,
        skills,
        banks,
        pack,
        state,
        reps,
        book,
        dict(fit=time.perf_counter() - start, residual=profile["loss"]),
    )


def case(part, bundle):
    folder, src, skills, banks, pack, state, reps, book, cost = bundle
    text = read(src / (part + ".json"))
    i, j, k = rows(part)
    slot = [(i, k), (j, k), (np.arange(4)[None, :], k[:, None])]
    coords = []
    modes = {"mix": [], "ridge": []}
    with np.load(folder / (part + ".npz")) as cache:
        for role, sk, bank, idx in zip(ROLES, skills, banks, slot):
            raw = cache[role]
            flat = raw.reshape(-1, raw.shape[-1])
            z = sk.project(flat)
            w = bank.weights(flat, z)
            coords.append(z.reshape(*raw.shape[:2], -1)[idx])
            for mode in modes:
                modes[mode].append(w[mode].reshape(*raw.shape[:2], -1)[idx])
    priors = {m: _prior(pack, v) for m, v in modes.items()}
    # This lookup belongs only to the environment for a requested binary check.
    lookup = [
        {word: num for num, group in enumerate(text[role]) for word in group}
        for role in ROLES
    ]
    for d, anchors in zip(lookup, reps):
        d.update({w: k for k, w in enumerate(anchors)})

    def observe(question):
        a, b, c = [
            d[s]
            for d, s in zip(lookup, (question.left, question.right, question.outcome))
        ]
        assert a >= 16 or b >= 16
        return bool(book[a, b] == c)

    words = [
        [text["left"][a][n], text["right"][b][n], *[g[n] for g in text["outcome"]]]
        for a, b, n in zip(i, j, k)
    ]
    return priors, coords, words, observe


def predict(pack, state, p, mode):
    q, k = _rebuild(state, pack, p, mode)
    return q, k, _choice(_score(q, k)), _direct(pack, p)


def run(root, be, stage):
    parts = {"dev": ["dev"], "locked": ["confirm", "protect", "new", "practiced"]}[
        stage
    ]
    for model in ("qwen", "smol"):
        for tag in TAGS:
            d = root / be / model / tag
            if stage == "dev":
                d.mkdir(exist_ok=False, parents=True)
            bundle = build(root, be, model, tag)
            _, _, _, _, pack, state, reps, _, cost = bundle
            for part in parts:
                t = time.perf_counter()
                p0, (x, z, k), words, observe = case(part, bundle)
                result = {"operator": _predict(state, x, z), "operator_keys": k}
                cost[part] = {"acquire": time.perf_counter() - t}
                queries = {}
                for arm in ARMS[1:]:
                    begin = time.perf_counter()
                    mode = "ridge" if arm == "ridge" else "mix"
                    method = arm if arm in ("entropy", "random") else "value"
                    rng = np.random.default_rng(730193 + int(tag))
                    p = [a.copy() for a in p0[mode]]
                    records = []
                    if arm != "passive":
                        for n, item in enumerate(words):
                            view = [v[n] for v in p]
                            test = _plan(pack, view, method=method, rng=rng)
                            if test is None:
                                records.append(None)
                                continue
                            question = _probe(pack, reps, item, test)
                            reply = observe(question)
                            if arm == "wrong":
                                reply = not reply
                            _update(pack, view, test.slot, test.index, reply)
                            records.append(dict(asdict(test), answer=reply))
                    q, key, rank, independent = predict(
                        pack, state, p, "table" if arm == "ridge" else "inverse"
                    )
                    result.update(
                        {
                            arm: q,
                            arm + "_keys": key,
                            arm + "_rank": rank,
                            arm + "_table": independent,
                        }
                    )
                    queries[arm] = records
                    cost[part][arm] = time.perf_counter() - begin
                with (d / (part + "-queries.json")).open("x") as f:
                    json.dump(queries, f, allow_nan=False)
                np.savez(d / (part + ".npz"), **result)
                if stage == "dev":
                    a, b, _ = rows(part)
                    y = np.array(read(bundle[1] / (tag[1] + "-truth.json")))[a, b]
                    print(
                        be,
                        model,
                        tag,
                        len(y),
                        *[
                            arm
                            + "="
                            + str(
                                int(
                                    (
                                        _choice(
                                            _score(result[arm], result[arm + "_keys"])
                                        )
                                        == y
                                    ).sum()
                                )
                            )
                            for arm in ARMS
                        ],
                        flush=True,
                    )
            (d / (stage + "-cost.json")).write_text(json.dumps(cost))


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:])
