"""Compute bank readouts, then train and freeze decisions before opening test answers."""

from pathlib import Path
import json, time, sys, itertools, hashlib
import numpy as np
from origami import DiagnosisPolicy


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=2)


def scores(root):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    from scipy.linalg import solve

    start = time.perf_counter()
    log = {}
    data = root / "bank"
    if read(data / "manifest.json")["messages"] != sha(data / "inputs.json"):
        raise ValueError("Input mismatch")
    text = read(data / "inputs.json")
    y = np.eye(77, dtype="f")[read(data / "teach.json")]
    n = len(y)

    def ridge(x, alpha):
        kernel = x[:n] @ x[:n].T
        if hasattr(kernel, "toarray"):
            kernel = kernel.toarray()
        kernel.flat[:: n + 1] += alpha
        return x @ (x[:n].T @ solve(kernel, y, assume_a="pos"))

    lex = {}
    for key, args in [
        ("word", dict(ngram_range=(1, 2))),
        ("char", dict(analyzer="char_wb", ngram_range=(3, 5))),
    ]:
        t = time.perf_counter()
        vec = TfidfVectorizer(**args, dtype=np.float32, sublinear_tf=True)
        vec.fit(text[:n])
        lex[key] = ridge(vec.transform(text), 1.0)
        log[key] = time.perf_counter() - t
    for name in ("qwen", "smol"):
        src = root / ("features-" + name)
        out = lex.copy()
        for key in ("original", "intent"):
            t = time.perf_counter()
            path = src / (key + ".npy")
            if sha(path) != read(src / "features.json")[key]["sha256"]:
                raise ValueError("Feature mismatch")
            x = np.load(path, allow_pickle=False)
            x -= x[:n].mean(0)
            x = normalize(x, copy=False)
            out[key] = ridge(x, 0.5)
            log[name + "-" + key] = time.perf_counter() - t
            if key == "original":
                t = time.perf_counter()

                def nearest(query):
                    v = query @ x[:n].T
                    idx = np.argpartition(-v, 11, axis=1)[:, :12]
                    w = np.take_along_axis(v, idx, 1)
                    return (
                        np.exp(16 * (w - w.max(1, keepdims=True)))[:, :, None] * y[idx]
                    ).sum(1)

                out["neighbor"] = np.vstack(
                    [nearest(x[j : j + 256]) for j in range(0, len(x), 256)]
                )
                log[name + "-neighbor"] = time.perf_counter() - t
        path = src / "scores.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, **out)
        log[name] = sha(path)
    log["total"] = time.perf_counter() - start
    save(root / "readouts.json", log)
    print(log, flush=True)


def bank(root, name):
    src = root / ("features-" + name)
    if sha(src / "scores.npz") != read(root / "readouts.json")[name]:
        raise ValueError("Score mismatch")
    counts = read(root / "bank/manifest.json")["counts"]
    allowed = ("intent", "neighbor", "word", "char")
    with np.load(src / "scores.npz") as f:
        raw = {k: f[k][counts[0] :] for k in f.files}
    z = {
        k: (v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True).clip(1e-6)
        for k, v in raw.items()
    }
    base = z["original"]
    n = len(base)
    top = base.argmax(1)

    def remaining(v):
        v = v.copy()
        v[np.arange(n), top] = -np.inf
        return v.argmax(1)

    runner = remaining(base)
    gap = base.max(1) - base[np.arange(n), runner]
    context = np.where(gap > 1, "clear", "close")
    obs = []
    for k in allowed:
        v = z[k]
        winner = v.argmax(1)
        obs.append(np.where(winner == top, 0, np.where(winner == runner, 1, 2)))
    repairs = {"runner": []}
    options = [runner]
    fixed = {}
    for r in (1, 2):
        for names in itertools.combinations(allowed, r):
            ids = [allowed.index(k) + 1 for k in names]
            fusion = sum(z[k] for k in names)
            for prefix, v in [("blend", base + fusion), ("alone", fusion)]:
                action = prefix + "-" + "-".join(names)
                repairs[action] = list(names)
                fixed[action] = [len(options), *ids, *([0] * (2 - r))]
                options.append(remaining(v))
    full = remaining(sum(z.values()))
    data = dict(
        context=context,
        obs=np.array(obs).T,
        original=top,
        choices=np.array(options).T,
        full=full,
    )
    chunks = []
    off = 0
    for split, size in zip(["learn", "dev", "test"], counts[1:]):
        part = {k: v[off : off + size] for k, v in data.items()}
        part["groups"] = np.arange(size).astype(str)
        if split != "test":
            part["gold"] = np.array(read(root / "bank" / (split + ".json")))
        chunks.append(part)
        off += size
    return (
        dict(
            receiver="bank-" + name, probes=dict.fromkeys(allowed, 1), repairs=repairs
        ),
        chunks,
        fixed,
    )


# Scope slots are the distinct relation keys of the two selectable scopes, in order.
DEPS = [(), (), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
SLOTS = tuple(f"{s}{j}" for j in range(3) for s in ("primary", "alternate"))
ACTIONS = tuple(f"{route}-{m}" for route in ("contrast", "initial") for m in range(4))


def encode(p, value):
    if value is None:
        return p * 4
    if value not in (" home", " store", True, False):
        raise ValueError("Unexpected answer")
    return p * 4 + (1 if value in (" home", True) else 2)


def plan(pair, baseline):
    (p, _, _, _, v), (q, *_) = pair
    tag = "veto" if v else "weak" if p >= 2 and baseline % 4 == 0 else "other"
    return f"r{len(DEPS[p])}-{len(DEPS[q])}-{int(p==q)}-{tag}", list(
        dict.fromkeys(DEPS[q] + DEPS[p])
    )


def apply(p, mode, fetch):
    vals = [fetch(k, (mode >> j) & 1) for j, k in enumerate(DEPS[p])]
    if not vals or None in vals:
        return encode(p, None)
    return encode(p, vals[0] if len(vals) == 1 else vals[0] == vals[1])


def symbol(pair):
    from origami.evolve.scope78 import _consensus

    v = _consensus(pair, 1.0)
    return (0 if not pair else 1 if v is None else 2), v


def scope_gold(panel, split):
    from native import PANELS
    from fit import assignments

    new = split == "new"
    keys = read(panel / ("key.json" if new else split + "-key.json"))
    ans = []
    family = []
    for c in [3, 4] if new else range(3):
        truth = assignments(c)[1]
        for who in PANELS[c]:
            a, b, d = truth[who]
            for group, _, p in keys:
                ans.append(encode(p, [None, None, a, b, d, a == b, a == d, b == d][p]))
                family.append(group)
    return np.array(ans), np.array(family)


def scope(folder, panel, split):
    from native import PANELS, SKILLS

    data = read(folder / "native.json")
    assets = read(folder / "manifest.json")["assets"]
    new = split == "new"
    if data["inputs"][split] != sha(
        panel / ("text.json" if new else split + "-text.json")
    ):
        raise ValueError("Panel mismatch")
    pairs = list(zip(*data["branches"][split], strict=True))
    rows = {
        k: []
        for k in (
            "context",
            "obs",
            "original",
            "choices",
            "groups",
            "simple",
            "switch",
            "need",
        )
    }
    for c in [3, 4] if new else range(3):
        old = {r["name"] for r in assets if r["cohort"] == c and r["original"]}
        for who in PANELS[c]:
            vals = [[symbol(v.get(k, [])) for k in SKILLS] for v in data["probes"][who]]

            def get(k, alt):
                return vals[alt][k][1]

            for j, pair in enumerate(pairs):
                (p, _, _, _, v), (q, *_) = pair
                base = (
                    encode(1, None)
                    if v
                    else apply(
                        p, 0, lambda k, a: get(k, a) if SKILLS[k] in old else None
                    )
                )
                ctx, roles = plan(pair, base)
                rows["groups"].append(split + str(j))
                rows["context"].append(ctx)
                rows["original"].append(base)
                obs = [vals[a][k][0] for k in roles for a in (0, 1)] + [0] * (
                    6 - 2 * len(roles)
                )
                rows["obs"].append(obs)
                rows["choices"].append(
                    [apply(t, m, get) for t in (q, p) for m in range(4)]
                )
                # Bitmask of distinct native pairs needed by each terminal repair.
                rows["need"].append(
                    [
                        sum(
                            1 << (2 * roles.index(k) + ((m >> i) & 1))
                            for i, k in enumerate(DEPS[t])
                            if vals[(m >> i) & 1][k][0]
                        )
                        for t in (q, p)
                        for m in range(4)
                    ]
                )
                weak = sum(1 << i for i, k in enumerate(DEPS[q]) if get(k, 0) is None)
                path = [1 + 2 * i for i in range(len(DEPS[q]))] + [0] * (
                    2 - len(DEPS[q])
                )
                rows["simple"].append([weak, *path])
                rows["switch"].append([3 if weak else 0, *path])
    out = {k: np.array(v) for k, v in rows.items()}
    if not new:
        out["gold"] = scope_gold(panel, split)[0]
    return out


def dataset(root, archive, tag):
    if tag.startswith("bank-"):
        return bank(root, tag.split("-")[1])
    args = (archive / "controllers" / tag, archive / "panel")
    hist = [scope(*args, s) for s in ("learn", "test")]
    learn = {k: np.concatenate([h[k] for h in hist]) for k in hist[0]}
    dev = scope(*args, "check")
    test = scope(root / tag, root / "panel", "new")
    return (
        dict(
            receiver=tag,
            probes=dict.fromkeys(SLOTS, 1),
            repairs={k: [] for k in ACTIONS},
        ),
        [learn, dev, test],
        {"contrast": [0, 0, 0], "initial": [4, 0, 0]},
    )


def replay(policy, part, shuffle=False):
    x = part["obs"]
    if shuffle:
        x = np.random.default_rng(8010).permutation(x)
    idx = {k: i for i, k in enumerate(policy.probes)}
    out = []

    def allow(*args):
        return True

    for ctx, row in zip(part["context"], x, strict=True):
        d = policy.diagnose(
            str(ctx), observe=lambda k: int(row[idx[k]]), authorize=allow
        )
        a = -1 if d.repair is None else policy.repairs.index(d.repair)
        out.append([a, *[1 + idx[k] for k in d.probes], *([0] * (2 - len(d.probes)))])
    return np.array(out)


def evaluate(part, r):
    a = r[:, 0]
    hit = (a >= 0) & (part["choices"][np.arange(len(a)), a] == part["gold"])
    fail = part["original"] != part["gold"]
    spend = (r[:, 1:] != 0).sum(1)
    return hit, fail, spend


def select(root, archive, out, tag):
    start = time.perf_counter()
    schema, (train, dev, test), constants = dataset(root, archive, tag)
    history = []
    dest = out / tag
    dest.mkdir()
    take = train["gold"] != train["original"]
    y = train["choices"][take] == train["gold"][take, None]

    def rank(r, config):
        hit, fail, c = evaluate(dev, r)
        wins = int(hit[fail].sum())
        used = int(c[fail].sum())
        history.append(dict(**config, fixes=wins, slots=used))
        return (100 * wins - used, -used)

    fixed = [c for r in (1, 2) for c in itertools.combinations(schema["probes"], r)]
    proposals = {}
    policies = {}
    for mode, grid in [
        ("zero", [dict(mode="fixed")]),
        ("fixed", [dict(mode="fixed", schedule=c) for c in fixed]),
    ] + [
        (
            m,
            [
                dict(mode=m, min_groups=k, price=p)
                for k in (1, 5)
                for p in (0.04, 0.01, 0.0)
            ],
        )
        for m in ("greedy", "adaptive")
    ]:
        best = None
        for config in grid:
            pol = DiagnosisPolicy(**schema)
            info = pol.fit(
                train["context"][take],
                train["obs"][take],
                y,
                groups=train["groups"][take],
                **dict({"min_groups": 1}, **config),
            )
            score = rank(replay(pol, dev), dict(arm=mode, params=config))
            if best is None or score > best:
                best = score
                winner = pol
                record = dict(history[-1], fit=info)
        path = dest / (mode + ".json")
        record["digest"] = winner.save(path)
        policy = DiagnosisPolicy(**schema)
        policy.load(path, sha256=record["digest"])
        policies[mode] = record
        proposals[mode] = replay(policy, test)
        if mode == "adaptive":
            proposals["shuffle"] = replay(policy, test, True)
    options = {k: np.tile(v, (len(dev["obs"]), 1)) for k, v in constants.items()}
    if "simple" in dev:
        options.update({k: dev[k] for k in ("simple", "switch")})
    rival = max(options, key=lambda k: rank(options[k], dict(arm="rule", name=k)))
    for k in (
        ["simple", "switch", "contrast", "initial"] if "simple" in dev else [rival]
    ):
        proposals[k] = (
            test[k] if k in test else np.tile(constants[k], (len(test["obs"]), 1))
        )
    # Freeze which competitor wins on validation before grading.
    rivals = {
        k: (100 * v["fixes"] - v["slots"], -v["slots"])
        for k, v in policies.items()
        if k != "adaptive"
    }
    rivals[rival] = rank(options[rival], dict(arm="best-rule", name=rival))
    strong = max(rivals, key=rivals.get)
    path = dest / "predictions.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **test, **{"pred_" + k: v for k, v in proposals.items()})
    save(
        dest / "freeze.json",
        dict(
            schema=schema,
            policies=policies,
            rival=strong,
            rule=rival,
            dev=history,
            sha=sha(path),
            seconds=time.perf_counter() - start,
        ),
    )
    print(
        tag,
        round(time.perf_counter() - start, 2),
        strong,
        rival,
        policies["adaptive"],
        flush=True,
    )


TAGS = ("mlx-qwen", "mlx-smol", "hf-qwen", "hf-smol", "bank-qwen", "bank-smol")
if __name__ == "__main__":
    if sys.argv[1] == "scores":
        scores(Path(sys.argv[2]))
    elif sys.argv[1] == "freeze":
        root, archive, out = map(Path, sys.argv[2:])
        out.mkdir(exist_ok=False)
        for tag in TAGS:
            select(root, archive, out, tag)
        save(out / "lock.json", {k: sha(out / k / "freeze.json") for k in TAGS})
