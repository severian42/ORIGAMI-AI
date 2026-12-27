"""Offline paired analysis. Never fits, trains or runs a language model."""

from pathlib import Path
import sys
from functools import lru_cache
import numpy as np
from origami.evolve.correction import (
    parse_record,
    CorrectionPolicy,
    _request,
    _choose,
    _ACTIONS,
    _CHECKED,
    _read,
    _atomic,
    digest,
)
from origami.evolve.nexus import _file

JOBS = [f"{m}-{s}-ce" for m in ("qwen", "smol") for s in (829, 1553)]
REFERENCES = (
    "forced",
    "pool",
    "direct",
    "ridge_name",
    "guard_direct",
    "invalid_forced",
)


def decisions(prompts, records, policy, external=False):
    pairs = [parse_record(p)[0] for p in prompts]
    if not len(prompts) == len(records) or any(
        digest(p) in policy.seen for p in prompts
    ):
        raise ValueError("Calibration or prediction mismatch")
    out = {k: [] for k in (*_ACTIONS, *REFERENCES)}
    steps = {k: [] for k in _ACTIONS}
    table = policy.signals([v["features"] for v in records])
    for i, (p, row, names) in enumerate(zip(prompts, records, pairs, strict=True)):
        if row["prompt"] != digest(p):
            raise ValueError("Changed prompt")
        values = {k: float(z[i]) for k, z in table.items()}
        bank = row["bank"]
        original = bank["0"]
        for tag in _ACTIONS:
            req = _request(
                tag, names, values, policy, original if tag in _CHECKED else None
            )
            entry = row["actions"][tag]
            d, score, choice = entry["request"]
            if (
                req[0] != d
                or req[2] != choice
                or not np.isclose(score, req[1], atol=1.0e-8)
            ):
                raise ValueError("Policy action mismatch")
            key = tag if d and tag in ("rotate", "score") else str(d)
            result, op = _choose(tag, req, original, bank[key])
            if entry["action"] != op or result != bank[entry["branch"]]:
                raise ValueError("Candidate selection mismatch")
            if not 0 <= result["relative"] <= 0.129:
                raise ValueError("Excessive intervention")
            out[tag].append(result["text"])
            steps[tag].append(
                [int(d != 0), int(op == "intervene"), int(d != 0 and tag in _CHECKED)]
            )
        for tag, rule in (("direct", "paired"), ("guard_direct", "guarded")):
            d, _, choice = row["actions"][rule]["request"]
            out[tag].append(choice if d else original["text"])
        out["ridge_name"].append(names[int(values["ridge"] < 0)])
        first, second = original["scores"]
        forced = names[int(first < second)]
        out["forced"].append(forced)
        out["invalid_forced"].append(
            forced if original["text"] not in names else original["text"]
        )
        opposite = i ^ (1 if external else 4)
        if pairs[opposite] != names[::-1]:
            raise ValueError("Missing swapped display")
        a, b = records[opposite]["bank"]["0"]["scores"]
        opposite_gap = a - b
        # Compare the same names on role prompts, same positions for ordinal.
        z = (
            first
            - second
            + (opposite_gap if not external and i % 16 >= 8 else -opposite_gap)
        )
        out["pool"].append(names[int(z < 0)] if z != 0 else min(names))
    return out, {k: np.sum(v, axis=0).tolist() for k, v in steps.items()}


def evaluate(rows, answers, baseline, kind):
    target = [r["answer"] for r in rows]
    eligible = [parse_record(r["prompt"])[0] for r in rows]
    ar = np.array(answers, dtype=object)
    y = np.array(target)
    old = np.array(baseline, dtype=object)
    legal = np.array([p in names for p, names in zip(ar, eligible)])
    before = np.array([p in names for p, names in zip(old, eligible)])
    right = ar == y
    ref = old == y
    q = 4 if kind == "external" else 16

    def total(x):
        return x.reshape(-1, q).sum(1).astype(int).tolist()

    u = 1 if q == 4 else 4
    idx = np.arange(len(y))
    role = (idx % q) < (4 if q == 4 else 8)
    index = idx[(idx & u == 0) & role]
    reverse = index ^ u
    assert np.array_equal(y[index], y[reverse])
    flip = (ar[index] != ar[reverse]) & legal[index] & legal[reverse]
    initial = (old[index] != old[reverse]) & before[index] & before[reverse]

    def pair_count(x):
        return x.reshape(-1, 2 if q == 4 else 4).sum(1).astype(int).tolist()

    return dict(
        role=total(right & role),
        order=total(right & ~role),
        invalid=total(~legal & role),
        invalid_all=total(~legal),
        solved=total(right | ~role),
        complete=total(right),
        gains=total(right & ~ref),
        losses=total(ref & ~right),
        repaired_valid=total(role & right & ~ref & before),
        broken_role=total(role & ref & ~right),
        broken_order=total(~role & ref & ~right),
        changed=total(ar != old),
        flips=pair_count(flip),
        both=pair_count(right[index] & right[reverse]),
        fixed=pair_count(initial & right[index] & right[reverse]),
        new_flips=pair_count(flip & ~initial),
        lost_pairs=pair_count(
            ref[index] & ref[reverse] & (~right[index] | ~right[reverse])
        ),
    )


def aggregate(raw, n):
    return {
        k: sum(int(x == n) if k in ("solved", "complete") else x for x in v)
        for k, v in raw.items()
    }


@lru_cache(maxsize=3)
def samples(n):
    return np.random.default_rng(15031).choice(n, size=(20000, n), replace=True)


def paired(x):
    # input shape: seed × item. The 3 synthetic formulations are grouped before resampling.
    x = np.asarray(x, dtype=float)
    means = x.mean(0)
    draw = means[samples(len(means))].mean(1)
    return dict(
        seeds=(x.mean(1) * 100).tolist(),
        ci=(100 * np.r_[means.mean(), np.quantile(draw, [0.025, 0.975])]).tolist(),
    )


def replay(root, *, stock=False):
    panels = _read(root / "inputs.json")
    summary = {}
    time = {}
    for name in ["qwen-stock", "smol-stock"] if stock else JOBS:
        base = root / "calibrate" / name
        folder = root / "audit" / name
        lock = _read(folder / "receipt.json")
        path = base / "control.json"
        policy = CorrectionPolicy.load(path)
        expected, grid = CorrectionPolicy.calibrate(
            _read(base / "fit.json"), _read(base / "dev.json")
        )
        if (
            expected._record != policy._record
            or grid != _read(base / "selection.json")["selection"]
        ):
            raise ValueError("Selection changed")
        if (
            lock["state"] != policy.state
            or lock["policy"] != _file(path)
            or lock["inputs"] != digest(panels)
            or lock["guard"] != lock["repeat"]
        ):
            raise ValueError("Audit mismatch")
        res = {}
        for key in ("main", "explicit", "external"):
            doc = _read(folder / (key + ".json"))
            if any(doc[k] != lock[k] for k in ("state", "inputs", "policy")):
                raise ValueError("Inconsistent capture")
            rows = panels[key]
            answers, steps = decisions(
                [r["prompt"] for r in rows],
                doc["predictions"],
                policy,
                key == "external",
            )
            res[key] = {}
            for mode, pred in answers.items():
                raw = evaluate(rows, pred, answers["native"], key)
                res[key][mode] = dict(
                    raw=raw,
                    totals=aggregate(raw, 4 if key == "external" else 16),
                    cost=steps.get(mode),
                    answers=pred,
                )
            if res[key]["validity"]["totals"]["losses"]:
                raise ValueError("Validity contract broken")
        res["guard_hits"] = sum(
            v == r["answer"]
            for v, r in zip(lock["guard"], panels["guards"], strict=True)
        )
        summary[name] = res
        live = _read(folder / "live.json")["rows"]
        if not len(live) == 144 or not all(z["identical"] for z in live):
            raise ValueError("Standalone mismatch")
        timing = {}
        for tag in sorted({v["method"] for v in live}):
            vals = [v["seconds"] for v in live if v["method"] == tag]
            timing[tag] = [
                float(np.median(vals)),
                float(np.quantile(vals, 0.95)),
                len(vals),
            ]
        time[name] = dict(
            seconds=lock["seconds"],
            peak=lock["peak"],
            live=timing,
            calibration=sum(
                _read(base / (k + ".json"))["seconds"]
                for k in ("fit", "dev", "selection")
            ),
        )
    differences = {}
    bases = {}
    for m in ("qwen", "smol"):
        base = _read(root / "audit" / (m + "-base") / "base.json")
        if base["inputs"] != digest(panels):
            raise ValueError("Base inputs")
        bases[m] = aggregate(
            evaluate(panels["main"], base["answers"], base["answers"], "main"), 16
        )
        jobs = [summary[j] for j in summary if j.startswith(m)]
        for key in ("main", "explicit", "external"):
            width = 4 if key == "external" else 16
            for k in (
                "paired",
                "guarded",
                "checked",
                "validity",
                "consensus",
                "ridge",
                "cost",
                "ridge_guarded",
                "group",
                "rotate",
                "score",
                "shuffle",
                "direct",
                "guard_direct",
                "semantic",
                "lexical",
                "pool",
            ):
                contrasts = ["native"]
                if k == "paired":
                    contrasts += [
                        "cost",
                        "ridge",
                        "group",
                        "shuffle",
                        "rotate",
                        "score",
                        "direct",
                    ]
                if k == "guarded":
                    contrasts += ["ridge_guarded", "guard_direct", "validity"]
                for other in contrasts:

                    def delta(metric, den):
                        def arr(mode):
                            v = np.array(
                                [s[key][mode]["raw"][metric] for s in jobs], float
                            )
                            if metric in ("solved", "complete"):
                                v = (v == width).astype(float)
                            if key == "main":
                                v = v.reshape(len(jobs), 3, 16).mean(1)
                            return v

                        return paired((arr(k) - arr(other)) / den)

                    differences["/".join((m, key, k, other))] = {
                        field: delta(field, den)
                        for field, den in (
                            ("role", 4 if width == 4 else 8),
                            ("flips", 2 if width == 4 else 4),
                            ("invalid", 4 if width == 4 else 8),
                            ("order", 8),
                            ("solved", 1),
                        )
                    }
    return dict(
        inputs=digest(panels),
        runs=summary,
        times=time,
        differences=differences,
        base=bases,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    stock = len(sys.argv) > 2 and sys.argv[2] == "--stock"
    s = replay(root, stock=stock)
    path = root / ("stock.json" if stock else "results.json")
    if path.exists():
        if _read(path) != s:
            raise ValueError("Existing scores disagree")
    else:
        _atomic(path, s)
    for m in ("qwen", "smol"):
        for key in ("paired", "guarded", "validity", "ridge"):
            a = s["differences"][m + "/main/" + key + "/native"]
            print(
                m,
                key,
                "role and flips pp",
                np.round(a["role"]["ci"], 2),
                np.round(a["flips"]["ci"], 2),
            )
