"""Independent CPU-only integrity checks and paired estimates, using no ORIGAMI imports."""

import hashlib, json, sys, math
from collections import Counter
from pathlib import Path
import numpy as np

POLICIES = (
    "invariant",
    "uniform",
    "full",
    "distill",
    "central",
    "boundary",
    "boundary_distill",
    "shuffle",
    "random_pair",
    "open_sequential",
    "open_uniform",
    "open_invariant",
)
FAMILY = ("rules", "bank", "clinc")
SEEDS = (6701, 6702)
RATES = (0.00045, 0.0015)
RIVALS = ("uniform", "central", "full", "distill")


def load(path):
    return json.loads(path.read_text())


def key(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def check_development(root):
    lock = load(root / "dev.json")
    totals = {}
    caps = {}
    for family in FAMILY:
        rows = load(root / (family + "0.json"))["runs"]
        assert len(rows) == 10
        limit = max(x["elapsed"] + x["capture"] for x in rows)
        caps[family] = math.ceil(12.5 * limit) / 10
        for r in rows:
            good = np.array(r["audit"][-1]).reshape(-1, 2) * [1, -1] > 0
            totals.setdefault((r["mode"], r["lr"]), np.zeros(2, int))[:] += [
                np.all(good, axis=1).sum(),
                good.sum(),
            ]

    def score(k, t):
        return tuple(totals[k, t].tolist())

    for mode in (*RIVALS, "invariant"):
        assert [list(score(mode, t)) for t in RATES] == lock["scores"][mode]
        assert max(RATES, key=lambda t: score(mode, t)) == lock["rates"][mode]
    assert max(RIVALS, key=lambda k: score(k, lock["rates"][k])) == lock["rival"]
    return lock, caps


def correct(x):
    a = np.asarray(x, float)
    assert np.isfinite(a).all()
    return a.reshape(-1, 2) * [1, -1] > 0


def quality(x):
    a = correct(x)
    return [
        int(a.sum()),
        int(a.all(axis=1).sum()),
        float((np.asarray(x).reshape(-1, 2) * [1, -1]).clip(-2, 2).mean()),
    ]


def check_run(r, baseline, lock):
    pol = r["mode"]
    tune = pol.removeprefix("open_")
    if tune not in lock["rates"]:
        tune = "uniform" if tune == "sequential" else "invariant"
    assert r["lr"] == lock["rates"][tune] and r["steps"] == 24
    previous = baseline
    seen = []
    for j, (s, v) in enumerate(zip(r["stages"], r["audit"], strict=True)):
        assert s["version"] == j + 1 and len(v) == 160
        assert (
            s["guard_reads"] == 56 * (j + 1)
            and s["steps"] == 24
            and s["verification_calls"] == 64
        )
        assert s["teacher_reads"] == 24 and s["encoded"] == 32
        assert s["updates_positions"] == 384 * s["train_width"]
        assert len(s["selected"]) == (12 if pol == "full" else 4)
        indices = [u for p in s["selected"] for u in p]
        assert len(set(indices)) == len(indices) and all(
            0 <= v < 24 and i % 2 == v % 2 for i, v in enumerate(indices)
        )
        assert len(indices) == len(s["teacher"]) and np.isfinite(s["teacher"]).all()
        seen.extend(indices)
        assert s["replay_pairs"] * 2 == len(seen)
        assert 0 < s["elapsed"] <= r["elapsed"]
        prior = s["before"]
        n = 8 * j
        assert len(prior) == n + 8
        assert [a["step"] for a in s["attempts"]] == [1, 2, 4, 8, 16, 24]
        best = None
        chosen = None
        for i, a in enumerate(s["attempts"]):
            now = a["margins"]
            assert len(now) == n + 8 and math.isfinite(a["loss"]) and a["norm"] > 0
            lost = int((correct(prior[:n]) & ~correct(now[:n])).sum())
            new, all_score = quality(now[n:]), quality(now)
            ok = pol.startswith("open_") or (
                not lost and new[0] > quality(prior[n:])[0]
            )
            assert (a["lost"], a["eligible"]) == (lost, ok)
            assert np.allclose(a["new"], new) and np.allclose(a["overall"], all_score)
            score = all_score[0], all_score[1], new[0], all_score[2]
            if ok and (best is None or score > best):
                chosen, best = i, score
        assert chosen == s["chosen"]
        assert (s["action"] == "preserve") == (chosen is None)
        if chosen is None:
            assert previous == v
        previous = v


def metrics(r, baseline, limit):
    sequence = np.stack([correct(x).reshape(4, 20, 2) for x in [baseline] + r["audit"]])
    frozen, final = sequence[0], sequence[-1]
    post = np.stack([sequence[i + 1, i] for i in range(4)])
    pre = np.stack([sequence[i, i] for i in range(4)])
    lost = np.stack([post[i] & ~sequence[i + 2 :, i].all(axis=0) for i in range(3)])
    gained = post[:3] & ~pre[:3]
    old = post[:3]
    permanent = old & ~final[:3]
    spent = r["elapsed"] + r["capture"]
    prefix = sum(s["elapsed"] + r["capture"] <= limit for s in r["stages"])
    result = dict(
        n=1,
        pair=int(final.all(2).sum()),
        base=int(frozen.all(2).sum()),
        base_item=int(frozen.sum()),
        items=int(final.sum()),
        first=int(post.all(2).sum()),
        immediate=int(post.sum()),
        before=int(pre.sum()),
        previous_pairs=int(pre.all(2).sum()),
        now_fixed=int((post & ~pre).sum()),
        now_broken=int((pre & ~post).sum()),
        new_fixed=int((final & ~frozen).sum()),
        new_broken=int((frozen & ~final).sum()),
        old=int(old.sum()),
        any_loss=int(lost.sum()),
        permanent=int(permanent.sum()),
        restored=int((lost & ~permanent).sum()),
        newly_correct=int(gained.sum()),
        lost_new=int((gained & lost).sum()),
        keep_new=int((gained & final[:3]).sum()),
        clean=int(lost.sum() == 0),
        accepted=sum(s["action"] == "learn" for s in r["stages"]),
        guard_lost=sum(
            0 if s["chosen"] is None else s["attempts"][s["chosen"]]["lost"]
            for s in r["stages"]
        ),
        complete=prefix == 4,
        within=int(sequence[prefix].all(axis=-1).sum()),
        deployment=spent,
        charged=min(limit, spent),
        review=r["audit_seconds"],
        capture=r["capture"],
        extra_reads=r["extra_reads"],
        positions=sum(s["updates_positions"] for s in r["stages"]),
        cost_checks=sum(s["guard_reads"] for s in r["stages"]),
        training=sum(s["seconds"]["fit_and_checks"] for s in r["stages"]),
        buffer=r["stages"][-1]["replay_pairs"],
        old_complete=int(old.all(axis=-1).sum()),
        pair_lost=int((old.all(axis=-1) & lost.any(axis=-1)).sum()),
        early=sum(
            1 for s in r["stages"] if s["chosen"] is not None and s["chosen"] < 3
        ),
    )
    for j in range(4):
        result[f"gain{j}"] = int(final[j].sum()) - int(frozen[j].sum())
        result[f"stage{j}"] = int(sequence[j + 1].all(axis=-1).sum())
        result[f"immediate{j}"] = int(post[j].all(axis=-1).sum())
        result[f"final{j}"] = int(final[j].all(axis=-1).sum())
    return result, final.all(2), old, lost


def compare(groups, ours, theirs):
    rng = np.random.default_rng(67067)
    n = len(groups)
    indexes = np.hstack([rng.integers(i, i + 4, (10000, 4)) for i in range(0, n, 4)])

    def values(field):
        return np.array([g[ours][field] - g[theirs][field] for g in groups], float)

    def interval(x):
        return np.round(
            np.r_[x.mean(), np.percentile(x[indexes].mean(1), [2.5, 97.5])], 3
        ).tolist()

    def rate(m):
        a, b = (np.array([g[m][k] for g in groups], float) for k in ("any_loss", "old"))
        return 100 * a.sum() / b.sum(), 100 * a[indexes].sum(1) / b[indexes].sum(1)

    aa, ba = rate(ours)
    ab, bb = rate(theirs)
    return dict(
        pair=interval(100 * values("pair") / 160),
        time=interval(100 * values("within") / 160),
        base_gain=interval(
            100 * (np.array([g[ours]["pair"] - g[ours]["base"] for g in groups])) / 160
        ),
        old_loss=np.round(
            np.r_[aa - ab, np.percentile(ba - bb, [2.5, 97.5])], 3
        ).tolist(),
        stream_delta=values("pair").astype(int).tolist(),
    )


def summarize(panels, results, model):
    root = results / model
    policy, caps = check_development(root)
    streams = []
    matched = Counter()
    first_timing = None
    for f in FAMILY:
        for i in range(1, 5):
            group = f + str(i)
            data = load(panels / (group + ".json"))
            audit = load(panels / (group + "-audit.json"))
            raw = {m: Counter() for m in POLICIES}
            # Compare in original skill order after each reversal.
            for seed in SEEDS:
                row = load(root / f"{group}-{seed}.json")
                assert row["lock"] == key(policy) and row["lesson"] == key(data)
                assert row["meta"]["model"] == policy["model"]
                first_timing = row["meta"]
                order = [0, 1, 2, 3] if seed == SEEDS[0] else [3, 2, 1, 0]
                assert row["base"]["inputs"] == key(
                    [q for j in order for p in audit[j] for q in p]
                )
                runs = {r["mode"]: r for r in row["runs"]}
                assert len(row["runs"]) == len(POLICIES) and set(runs) == set(POLICIES)
                assert (
                    len(
                        {
                            tuple(s["updates_positions"] for s in r["stages"])
                            for r in runs.values()
                        }
                    )
                    == 1
                )
                scores = {}
                for k, r in runs.items():
                    assert r["seed"] == seed and r["order"] == order
                    check_run(r, row["base"]["base"], policy)
                    summary, *scores[k] = metrics(r, row["base"]["base"], caps[f])
                    for j, task in enumerate(order):
                        summary[f"task{task}"] = summary[f"gain{j}"]
                    raw[k].update(summary)
                a, b = (scores[k] for k in ("invariant", policy["rival"]))
                matched.update(
                    dict(
                        win=int((a[0] & ~b[0]).sum()),
                        loss=int((b[0] & ~a[0]).sum()),
                        common=int((a[1] & b[1]).sum()),
                        ours_lost=int((a[2] & b[1]).sum()),
                        rival_lost=int((b[2] & a[1]).sum()),
                    )
                )
            streams.append(raw)
    views = {}
    for name, groups in (
        ("all", streams),
        ("rules", streams[:4]),
        ("natural", streams[4:]),
        ("bank", streams[4:8]),
        ("clinc", streams[8:]),
    ):
        combined = {}
        for m in POLICIES:
            totals = Counter()
            for g in groups:
                totals.update(g[m])
            totals["progress"] = sum(
                sum(g[m][f"task{j}"] > 0 for j in range(4)) >= 3 for g in groups
            )
            combined[m] = dict(totals)
        views[name] = dict(
            totals=combined,
            intervals={
                k: compare(groups, "invariant", k) for k in POLICIES if k != "invariant"
            },
        )
    return dict(
        views=views, caps=caps, settings=policy, common=matched, setup=first_timing
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use normal assertion mode")
    print(
        json.dumps(
            {
                model: summarize(Path(sys.argv[1]), Path(sys.argv[2]), model)
                for model in sys.argv[3:] or ("qwen", "smol")
            },
            allow_nan=False,
        )
    )
