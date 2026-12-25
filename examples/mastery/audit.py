"""Offline paired audit. Run after locking both selectors. NumPy and the installed wheel suffice."""

from pathlib import Path
import numpy as np
import argparse, json, time
from corpus import fetch, read, write, digest
from routes import KEYS, INVERSE
from chains import recovered
from select_receiver import counts, split, classify, pooled
from origami.evolve import MasteryGate, RelationSpace

SEEDS = (3407, 3413)
DIRECTIONS = np.array([(i % 3 - 1, i // 3 - 1) for i in range(9)])


def exact(x):
    valid = x >= 0
    y = np.sign((DIRECTIONS[x] * valid[..., None]).sum(1)) @ [1, 3] + 4
    return np.where(valid.any(1), y, -1)


def pair_effects(values, modes, target):
    out = {}
    for kind in ("full", "pooled", "selected", "raw"):

        def rows(mode):
            return np.stack([values[f"{mode}-{seed}#{kind}"] for seed in SEEDS])

        if f"{target}-{SEEDS[0]}#{kind}" not in values:
            continue
        main = rows(target)
        for rival in modes:
            if rival == target:
                continue
            ref = rows(rival)
            unit = (main.astype(float) - ref).mean(0)
            rng = np.random.default_rng(3434)
            estimates = np.array(
                [rng.choice(unit, (500, len(unit))).mean(1) for _ in range(20)]
            ).flatten()
            out[kind + "/" + rival] = dict(
                delta=float(unit.mean()),
                interval=np.quantile(estimates, [0.025, 0.975]).tolist(),
                wins=int((main & ~ref).sum()),
                losses=int((ref & ~main).sum()),
            )
    return out


def old_skills(rep):
    def hits(k):
        return np.array(
            [a == b for a, b in zip(rep["labels"], rep["retention"][k], strict=True)]
        )

    base = hits("base")
    if len(base) != 140:
        raise ValueError("Missing old responses")
    out = {}
    for key in rep["retention"]:
        p = hits(key)
        out[key] = {}
        for name, s in (
            ("anchors", slice(0, 44)),
            ("all", slice(44, None)),
            ("reasoning", slice(44, 76)),
            ("coding", slice(76, 108)),
            ("knowledge", slice(108, None)),
        ):
            out[key][name] = dict(
                correct=int(p[s].sum()),
                lost=int((base[s] & ~p[s]).sum()),
                gained=int((~base[s] & p[s]).sum()),
            )
    return out


def reviewed(course, log, lost):
    # Counterfactual allocation from only the locked checkpoint, with unused reviews held back.
    g = MasteryGate()
    history = log["trace"][: log["best"]]

    def act(novel, loss):
        answers = {tuple(r["path"]): r["answer"] for r in course["trace"]}
        return g.advance(
            history,
            RelationSpace.compass(INVERSE).session(),
            answers.__getitem__,
            budget=3,
            novel=novel,
            protected_losses=loss,
        )

    return dict(known=act(False, 0), new=act(True, 0), protected=act(False, lost))


def language(data, arch, public, root, out):
    t = time.perf_counter()
    meta = read(root / "choices.json")
    report = read(arch / "read.json")
    panels = read(public / "panels.json")
    if (
        meta["predictions"] != digest(root / "locked.npz")
        or meta["source"] != digest(arch / "read.json")
        or panels["public"] != digest(public / "public.npz")
        or panels["course"] != digest(public / "course.json")
    ):
        raise ValueError("Changed scores or panels")
    course = read(public / "course.json")
    if course["inputs"] != digest(data / "manifest.json"):
        raise ValueError("Changed course")
    code = recovered(course)
    into = np.array([code.names.index(k) for k in KEYS])
    back = np.array([KEYS.index(k) for k in code.names])
    with np.load(public / "public.npz", allow_pickle=False) as f:
        x, y, k = f["x"], f["y"], f["k"]
    if len(y) != 100000 or not (np.bincount(k)[1:] == 10000).all():
        raise ValueError("Incomplete official panel")
    mask = x >= 0
    length = mask.sum(1)
    test = split(data, "test")
    train = split(data, "train")
    dev = split(data, "dev")
    if len(test[0]) != 40 or set(test[0].flatten()) & set(
        np.concatenate((train[0], dev[0])).flatten()
    ):
        raise ValueError("Test overlap")
    known = (np.isin(x, train[0]) | ~mask).all(1) & (length >= 2)
    new = np.isin(x, test[0]).any(1) & (length >= 2)
    consensus = np.full(len(fetch(data, "text")) * 2, -1, int)
    for idx, v in (train, dev, test):
        consensus[idx] = v
    groups = {
        "all": np.ones(len(y), bool),
        "known_multi": known,
        "novel_multi": new,
        "multi": length >= 2,
        "repeat": length == 1,
        "unreachable": length == 0,
    }
    groups.update({f"stratum{i}": k == i for i in range(1, 11)})
    groups.update({f"length{i}": length == i for i in range(1, length.max() + 1)})
    modes = ("plain", "hard", "guided")
    old = old_skills(report)
    matrix = {}
    stats = {}
    effects = {}
    actions = {}
    for name, rec in meta["menu"].items():
        if "checkpoint" in rec:
            log = read(arch / name / "trial.json")
            if report["files"][name] != digest(arch / name / "trial.json"):
                raise ValueError("Changed training log")
            actions[name] = reviewed(
                course, log, old[name + "/full"]["anchors"]["lost"]
            )
    with np.load(root / "locked.npz", allow_pickle=False) as f:
        preds = dict(f)
    preds["reference"] = consensus
    for name, p in preds.items():
        h = (p[test[0]] == test[1]).all(1)
        effects[name] = h
        edges = np.where(mask, p[x], -1)
        complete = (~mask | (edges >= 0)).all(1) & (length > 0)
        edges[~complete] = -1
        resolved = code.predict(np.where(edges < 0, -1, into[edges]))
        v = np.where(resolved < 0, -1, back[resolved])
        if not np.array_equal(v, exact(edges)):
            raise ValueError("Recovered composer disagrees with independent formula")
        matrix[name] = v.astype(np.int8)
        stats[name] = dict(
            test=counts(p, test),
            teach=counts(p, train),
            dev=counts(p, dev),
            flips=int(((p[test[0]].sum(1) == 8) & (p[test[0]] >= 0).all(1)).sum()),
            issued=int(complete.sum()),
            public={g: int(((v == y) & s).sum()) for g, s in groups.items()},
        )
    # Count answer changes in both directions on the very same public problems.
    changes = {}
    for mode in ("plain", "hard"):
        for seed in SEEDS:
            a = matrix[f"guided-{seed}#full"] == y
            b = matrix[f"{mode}-{seed}#full"] == y
            changes[f"{mode}-{seed}"] = [int((a & ~b).sum()), int((~a & b).sum())]
    result = dict(
        n={g: int(s.sum()) for g, s in groups.items()},
        stats=stats,
        actions=actions,
        comparisons=pair_effects(effects, modes, "guided"),
        old=old,
        changes=changes,
    )
    out.mkdir(exist_ok=False)
    np.savez_compressed(out / "public.npz", **matrix)
    write(out / "report.json", result)
    write(
        out / "cost.json",
        dict(
            seconds=time.perf_counter() - t,
            outputs=digest(out / "public.npz"),
            report=digest(out / "report.json"),
            lock=digest(root / "choices.json"),
        ),
    )


def chains(data, arch, public, out):
    rep = read(arch / "read.json")
    cache = read(arch / "cache.json")
    if (
        rep["score"] != digest(arch / "read.npz")
        or cache["inputs"] != digest(data / "manifest.json")
        or rep["cache"] != digest(arch / "cache.json")
    ):
        raise ValueError("Changed chain run")
    course = read(public / "course.json")
    if digest(public / "course.json") != read(data / "manifest.json")["course"]:
        raise ValueError("Wrong teacher")
    code = recovered(course)
    text = fetch(data, "text")
    i = np.array(fetch(data, "reserved"))
    if len(i) != 566 or len(text) != 650:
        raise ValueError("Incomplete paths")
    x = np.array([p + [-1] * (5 - len(p)) for p in text])
    label = exact(x)
    if any(KEYS[v] != code.compose([KEYS[j] for j in p]) for p, v in zip(text, label)):
        raise ValueError("Independent verification failed")
    seen = set()
    for path in text:
        key = min(tuple(sorted(path)), tuple(sorted(8 - j for j in path)))
        if key in seen:
            raise ValueError("Multiset leakage")
        seen.add(key)
    train, dev = split(data, "train"), split(data, "dev")
    for ix, y in (train, dev):
        if not np.array_equal(label[ix[:, 0] // 2], y[:, 0]) or not all(
            len(text[j // 2]) <= 3 for j in ix[:, 0]
        ):
            raise ValueError("Unverified example")
    test = (np.stack([2 * i, 2 * i + 1], 1), np.stack([label[i], 8 - label[i]], 1))
    lens = (x[i] >= 0).sum(1)
    z = np.zeros((len(i), 2), int)
    for step in x[i].T:
        z = np.sign(z + (step >= 0)[:, None] * DIRECTIONS[step])
    hard = (z @ [1, 3] + 4) != label[i]
    summary = {}
    effects = {}

    def register(k, p):
        h = p[test[0]] == test[1]
        both = h.all(1)
        effects[k] = both
        summary[k] = dict(
            both=int(both.sum()),
            items=int(h.sum()),
            four=int(both[lens == 4].sum()),
            five=int(both[lens == 5].sum()),
            clipping=int(both[hard].sum()),
            train=counts(p, train),
            dev=counts(p, dev),
        )

    modes = ("plain", "guided", "hard", "adaptive")
    if set(rep["files"]) != {f"{mode}-{seed}" for mode in modes for seed in SEEDS}:
        raise ValueError("Missing branch")
    for k, d in rep["files"].items():
        log = read(arch / k / "trial.json")
        if (
            d != digest(arch / k / "trial.json")
            or log["updates"] != 512
            or log["train_rows"] != 8192
            or MasteryGate().select(log["trace"])[0] + 1 != log["best"]
        ):
            raise ValueError("Checkpoint mismatch")
    with np.load(arch / "read.npz", allow_pickle=False) as f:
        for k, top in rep["top"].items():
            z = f[k]
            name = k.split("/")[0]
            register(k.replace("/", "#") if k != "base" else "base#full", classify(z))
            if k == "base" or k.endswith("full"):
                register(name + "#pooled", classify(pooled(z)))
                right = np.array(top)[:, None] == np.array(cache["ids"])
                register(name + "#raw", np.where(right.any(1), right.argmax(1), -1))
    out.mkdir(exist_ok=False)
    write(
        out / "report.json",
        dict(
            stats=summary,
            old=old_skills(rep),
            baseline=dict(
                clipping_failures=int(hard.sum()),
                four=int((lens == 4).sum()),
                five=int((lens == 5).sum()),
            ),
            comparisons=pair_effects(effects, modes, "adaptive"),
            guided=pair_effects(effects, modes, "guided"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "arch", "public", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--lock", type=Path)
    a = p.parse_args()
    if a.lock:
        language(a.data, a.arch, a.public, a.lock, a.out)
    else:
        chains(a.data, a.arch, a.public, a.out)
