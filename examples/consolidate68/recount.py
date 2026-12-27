"""Independent NumPy audit. Reads private results, never imports ORIGAMI."""

from collections import Counter
import numpy as np
import hashlib, json, sys
from pathlib import Path


def load(f):
    return json.loads(f.read_text())


def key(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def correct(z):
    a = np.asarray(z)
    assert np.isfinite(a).all()
    return a * np.tile([1.0, -1.0], a.shape[-1] // 2) > 0


def development(dev):
    grid = (0.003, 0.08, 0.35)
    totals = {}
    for r in dev["raw"]:
        ok = correct(r["margins"])
        assert (
            len(ok) == 320
            and r["items"] == int(ok.sum())
            and r["pairs"] == int(ok.reshape(-1, 2).all(1).sum())
        )
        row = totals.setdefault((r["mode"], r["ridge"]), [0, 0, []])
        row[0] += r["pairs"]
        row[1] += r["items"]
        row[2].append(r["name"])
    assert len(totals) == 12 and all(
        z[2] == ["intent0", "mixed0"] for z in totals.values()
    )
    for k in ("elastic", "joint", "replay", "rigid"):
        rate = max(grid, key=lambda x: totals[k, x][:2])
        assert dev["summary"][k] == totals[k, rate][:2] and dev["rates"][k] == rate
    assert dev["winner"] == max(("elastic", "joint"), key=lambda k: dev["summary"][k])
    return max(
        ("fixed", "replay"),
        key=lambda k: dev["summary"]["rigid" if k == "fixed" else k],
    )


def validate(r, mode):
    legacy = mode in ("invariant", "distill")
    audit = r["audit"]
    assert np.shape(audit["margins"]) == (9, 320) and len(r["stages"]) == 8
    assert len(r["stages"]) == 8 and r["stages"][-1]["elapsed"] <= r["seconds"]
    guard = "strict" if legacy else r["config"][2]
    for j, s in enumerate(r["stages"]):
        n = 8 * j
        assert (
            s["verification_calls"] == 64
            and s["version"] == j + 1
            and s["new_checks"] == 8
        )
        assert len(s["before"]) == n + 8 and (
            j == 0 or s["elapsed"] > r["stages"][j - 1]["elapsed"]
        )
        a = correct(s["before"])
        if legacy:
            assert (
                s["steps"] == 24
                and s["updates_positions"] == 384 * s["train_width"]
                and s["guard_reads"] == 56 * (j + 1)
            )
            assert [x["step"] for x in s["attempts"]] == [1, 2, 4, 8, 16, 24]
        else:
            assert (
                s["cost"]["prefix"] > 0
                and s["cost"]["last"] >= s["cost"]["prefix"] - 24 * 256
            )
            assert [x["scale"] for x in s["attempts"]] == [1, 0.5, 0.2]
            if s["responses"]:
                lo, zero, hi = np.asarray(s["responses"])
                g = np.where(zero >= 0, zero - lo, hi - zero) / 0.4
                ok = (lo < zero) & (zero < hi) & (g > 1e-5)
                assert ok.sum() == s["monotone"]
                assert np.allclose(
                    s["crossing"],
                    np.where(ok, np.clip(-zero / np.maximum(g, 1e-5), -0.4, 0.4), 0),
                    atol=1e-6,
                )
        best = None
        idx = None
        for i, c in enumerate(s["attempts"]):
            z = np.asarray(c["margins"])
            b = correct(z)
            assert len(b) == len(a)
            lost = int((a[:n] & ~b[:n]).sum())
            broken = int(
                (a[:n].reshape(j, 4, 2).all(2) & ~b[:n].reshape(j, 4, 2).all(2)).sum()
            )
            gain = int(b[n:].sum()) - int(a[n:].sum())
            allowed = (
                guard == "off"
                or gain > 0
                and (lost == 0 if guard == "strict" else broken == 0)
            )
            assert c["lost"] == lost and c["eligible"] == allowed
            rank = [
                int(b.sum()),
                int(b.reshape(-1, 2).all(1).sum()),
                int(b[n:].sum()) if legacy else gain,
                float(np.clip(z * np.tile([1, -1], len(z) // 2), -2, 2).mean()),
            ]
            if not legacy:
                assert (gain, broken) == (c["gain"], c["broken_pairs"]) and np.allclose(
                    rank, c["score"]
                )
            if allowed and (idx is None or rank > best):
                idx = i
                best = rank
        assert idx == s["chosen"] and s["action"] == (
            "learn" if idx is not None else "preserve"
        )
        if idx is None:
            assert audit["margins"][j] == audit["margins"][j + 1]
        if not legacy:
            assert np.max(audit["edits"][j + 1]) <= 0.160001
            assert np.max(np.abs(audit["amplitudes"][j + 1])) <= 1


def tally(r, sources):
    audit = r["audit"]
    ok = correct(audit["margins"]).reshape(9, 8, 40)
    frozen, end = ok[0], ok[-1]
    pre = np.stack([ok[j, j] for j in range(8)])
    post = np.stack([ok[j + 1, j] for j in range(8)])
    old = post[:7]
    lost = np.stack([old[j] & ~ok[j + 2 :, j].all(0) for j in range(7)])
    final_lost = old & ~end[:7]
    fixed = old & ~pre[:7]
    rise = post.sum(1) > pre.sum(1)
    joint = bool(rise.all() and not lost.any())
    paired = ok.reshape(9, 8, 20, 2).all(-1)
    rule = np.asarray([k == "rules" for k in sources])
    chosen = [s["chosen"] is not None for s in r["stages"]]
    changed = ~frozen & end
    cap = lambda c: sum(s["elapsed"] <= c for s in r["stages"])
    m = dict(
        n=1,
        pairs=int(paired[-1].sum()),
        items=int(end.sum()),
        base=int(paired[0].sum()),
        frozen_items=int(frozen.sum()),
        rules=int(paired[-1, rule].sum()),
        intent=int(paired[-1, ~rule].sum()),
        near=int(paired[-1, rule, ::4].sum()),
        lost=int(lost.sum()),
        old=int(old.sum()),
        permanent=int(final_lost.sum()),
        new=int(fixed.sum()),
        kept=int((fixed & end[:7]).sum()),
        broken_frozen=int((frozen & ~end).sum()),
        fixed_frozen=int(changed.sum()),
        gains=int(rise.sum()),
        clean=int(not lost.any()),
        joint=int(joint),
        strong=int(joint and (end.sum(1) > frozen.sum(1)).all()),
        accepted=sum(chosen),
        accepted_back=sum(chosen[4:]),
        back_gain=int(end[4:].sum()) - int(ok[4, 4:].sum()),
        front_losses=int((ok[4, :4] & ~ok[5:, :4].all(0)).sum()),
        guard_loss=sum(
            s["attempts"][s["chosen"]]["lost"]
            for s in r["stages"]
            if s["chosen"] is not None
        ),
        time=r["seconds"],
        eval=r["audit_seconds"],
        one=int(paired[cap(1)].sum()),
        four=int(paired[cap(4)].sum()),
        done1=int(cap(1) == 8),
        done4=int(cap(4) == 8),
        charged1=min(1, r["seconds"]),
        charged4=min(4, r["seconds"]),
    )
    if "edits" in audit:
        direct = correct(audit["amplitudes"][-1]).reshape(8, 20, 2).all(2)
        reverse = correct(audit["reverse"]).reshape(-1, 2).all(1)
        stats = audit["lessons"]
        motion = np.array([a["relative_changes"] for a in stats])[:7]
        stable = old & end[:7]
        assert np.isfinite(motion).all()
        assert [a["lost_later"] for a in stats[:7]] == [
            np.flatnonzero(row).tolist() for row in lost
        ]
        assert (
            audit["correct"] == ok.sum((1, 2)).tolist()
            and audit["complete"] == paired.sum((1, 2)).tolist()
        )
        assert audit["any_old_loss"] == bool(lost.any())
        m.update(
            reverse=int(reverse.sum()),
            direct=int(direct.sum()),
            over_direct=int((~direct & paired[-1]).sum()),
            under_direct=int((direct & ~paired[-1]).sum()),
            stable=int(stable.sum()),
            drift=float(motion[stable].sum()),
            moved=int((motion[stable] > 0.01).sum()),
            displacement=float(np.sum(audit["edits"][-1])),
            cka=sum(a["cka"] or 0 for a in stats[:7]),
            cka_n=sum(a["cka"] is not None for a in stats[:7]),
            prefix=sum(s["cost"]["prefix"] for s in r["stages"]),
            last=sum(s["cost"]["last"] for s in r["stages"]),
        )
    else:
        m["train_positions"] = sum(s["updates_positions"] for s in r["stages"])
    return m, old, lost


def paired(groups, a, b):
    rng = np.random.default_rng(68068)
    # Opposite orders from the same course stay together.
    ix = np.column_stack(
        [rng.integers(i, i + 4, (10000, 4)) for i in range(0, len(groups), 4)]
    )

    def sample(arm, k):
        v = np.array([g[arm][k] for g in groups], float)
        return np.r_[v.sum(), v[ix].sum(1)]

    def bounds(d):
        return [round(float(x), 4) for x in (d[0], *np.percentile(d[1:], [2.5, 97.5]))]

    out = {
        key: bounds((sample(a, key) - sample(b, key)) * 100 / (320 * len(groups)))
        for key in ("pairs", "four", "one")
    }
    out["loss"] = bounds(
        100
        * (sample(a, "lost") / sample(a, "old") - sample(b, "lost") / sample(b, "old"))
    )
    return out


def inspect_inputs(panels):
    prior = panels / "prior"
    seen = set()
    classes = set()
    for family in ["bank", "clinc"]:
        for j in range(5):
            for g in load(prior / f"{family}{j}.json"):
                classes.update((family, i) for i in g["ids"])
    for name in [f"{f}{j}" for f in ("mixed", "intent") for j in range(1, 5)]:
        rows = load(panels / (name + ".json"))
        audit = load(panels / (name + "-audit.json"))
        assert len(rows) == len(audit) == 8
        for g, u in zip(rows, audit):
            assert len(g["pairs"]) == 12 and len(g["checks"]) == 4 and len(u) == 20
            if "ids" in g:
                for i in g["ids"]:
                    k = (g["source"], i)
                    assert k not in classes
                    classes.add(k)
            for i, p in enumerate(g["pairs"] + g["checks"] + u):
                assert len(p) == 2
                for t in p:
                    norm = "".join(
                        c for c in t.casefold() if c.isascii() and c.isalnum()
                    )
                    assert norm and norm not in seen
                    seen.add(norm)
    assert len(seen) == 4608


def summarize(panels, root, kinds=("native", "typed", "legacy")):
    locks = {k: load(root / f"dev-{k}.json") for k in kinds if k != "legacy"}
    rival = development(locks["native"])
    for k, d in locks.items():
        development(d)
    raw = {}
    common = Counter()
    for name in [f"{s}{i}" for s in ("intent", "mixed") for i in range(1, 5)] + [
        "stall"
    ]:
        for d in range(1 if name == "stall" else 2):
            data = load(panels / f"{name}.json")[:: 1 - 2 * d]
            prompts = [
                q
                for g in load(panels / f"{name}-audit.json")[:: 1 - 2 * d]
                for p in g
                for q in p
            ]
            measures = {}
            original = None
            for kind in kinds:
                f = load(root / f"{kind}-{name}-{d}.json")
                assert (
                    f["inputs"] == key([data, prompts])
                    and f["meta"]["model"] == locks["native"]["meta"]["model"]
                )
                if kind != "legacy":
                    assert f["lock"] == key(locks[kind])
                    expected = {"primary", "fixed", "pin", "no_anchor", "replay"}
                    expected = (
                        {"typed_" + i for i in expected}
                        if kind == "typed"
                        else expected
                        | {"open", "pairs", "unprojected_pairs", "uncalibrated"}
                    )
                    assert set(f["runs"]) == expected
                else:
                    assert set(f["runs"]) == {"distill", "invariant"}
                for mode, r in f["runs"].items():
                    if kind != "legacy":
                        lock = locks[kind]
                        objective = lock["winner"]
                        options = {
                            "uncalibrated": (
                                "plain" if objective == "elastic" else "replay"
                            ),
                            "fixed": "rigid",
                            "replay": "replay",
                        }
                        stem = mode.removeprefix("typed_")
                        fit = options.get(stem, objective)
                        guard = (
                            "off"
                            if stem == "open"
                            else "pairs" if stem.endswith("pairs") else "strict"
                        )
                        anchor = (
                            "none"
                            if stem in ("no_anchor", "unprojected_pairs", "open")
                            else "pin" if stem in ("pin", "fixed") else "cone"
                        )
                        assert r["config"] == [
                            fit,
                            anchor,
                            guard,
                            lock["rates"][
                                fit if stem in ("fixed", "replay") else objective
                            ],
                        ]
                    if kind == "legacy":
                        validate(r, mode)
                        # Two recorded evaluations of the same checkpoints.
                        # Use matched padding for cross-family comparisons.
                        r = dict(
                            r,
                            audit=dict(margins=r["matched_margins"]),
                            audit_seconds=r["matched_seconds"],
                        )
                    validate(r, mode)
                    initial = np.asarray(r["audit"]["margins"][0])
                    if original is None:
                        original = initial
                    assert np.array_equal(correct(original), correct(initial))
                    measures[mode] = tally(r, [a["source"] for a in data])
            raw[f"{name}-{d}"] = {k: v[0] for k, v in measures.items()}
            if name != "stall":
                a, b = measures["primary"], measures[rival]
                both = a[1] & b[1]
                common.update(
                    dict(
                        correct=int(both.sum()),
                        lost_a=int((a[2] & both).sum()),
                        lost_b=int((b[2] & both).sum()),
                    )
                )
    groups = []
    for name in [f"{s}{i}" for s in ("intent", "mixed") for i in range(1, 5)]:
        group = {}
        for mode in raw[name + "-0"]:
            joint = Counter(raw[name + "-0"][mode])
            joint.update(raw[name + "-1"][mode])
            group[mode] = joint
        groups.append(group)

    def report(which):
        totals = {}
        for mode in which[0]:
            totals[mode] = Counter()
            for g in which:
                totals[mode].update(g[mode])
        return dict(
            totals=totals,
            intervals={
                m: paired(which, "primary", m) for m in totals if m != "primary"
            },
        )

    return dict(
        model=locks["native"]["meta"],
        rival=rival,
        common=common,
        all=report(groups),
        intent=report(groups[:4]),
        mixed=report(groups[4:]),
        courses=raw,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    panels, root = map(Path, sys.argv[1:3])
    inspect_inputs(panels)
    print(
        json.dumps(
            {m: summarize(panels, root / m) for m in ("qwen", "smol")},
            allow_nan=False,
            sort_keys=True,
        )
    )
