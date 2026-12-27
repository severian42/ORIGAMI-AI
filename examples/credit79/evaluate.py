"""Counterfactual surfaces for a fully authorized synthetic lab. Prediction precedes grading."""

from pathlib import Path
import sys, hashlib, json, time
import numpy as np
from fit import SKILLS, PANELS, assignments, read
from origami import CreditPolicy, repair_credit
from origami.evolve.credit79 import _minimal, _audit
from origami.evolve.scope78 import _consensus

NAMES = ("selector", "veto", "restore", "readout")
DEPS = [(), (), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
FEATURES = ["same", "same_action"]
for j in range(2):
    FEATURES.extend(
        [
            f"view{j}_{k}"
            for k in [
                "margin",
                "agreement",
                "clause_margin",
                "veto",
                "count",
                "unavailable",
                "recoverable",
            ]
            + [f"route{i}" for i in range(8)]
        ]
    )
FEATURES += ["observed", "abstained", "min_gap", "max_gap", "weak", "conflict"]


def policy(m):
    return CreditPolicy(
        NAMES,
        features=FEATURES,
        receiver=hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest(),
    )


def trace(plans, old, ready, raw):
    # No labels, account ID, candidate tokens, replacement read scores or feedback.
    a, b = plans
    x = [a[0] == b[0], len(DEPS[a[0]]) == len(DEPS[b[0]])]
    for p, g, t, h, v in plans:
        roles = DEPS[p]
        x += [
            g,
            p == t,
            h,
            v,
            len(roles),
            sum(not old[i] for i in roles),
            sum(ready[i] and not old[i] for i in roles),
            *[p == i for i in range(8)],
        ]
    roles = DEPS[a[0]]
    actual = (
        []
        if a[4] or any(not old[i] for i in roles)
        else [raw[SKILLS[i]] for i in roles]
    )
    gaps = [abs(r["gap"]) for pair in actual for r in pair]
    x += [
        len(actual),
        any(_consensus(pair, 1.0) is None for pair in actual),
        min(gaps, default=0),
        max(gaps, default=0),
        sum(u < 1.0 for u in gaps),
        sum(pair[0]["answer"] != pair[1]["answer"] for pair in actual),
    ]
    return x


def hint(plans, x):
    a, b = plans
    # Simple alternative selector, then repair the first visible block.
    if a[0] != b[0] and (b[1] > a[1] or a[0] < 2):
        return 1
    if a[4]:
        return 2
    if x[7]:
        return 4
    if x[-5]:
        return 8
    return 0


def output(plans, old, values, k):
    p, _, _, _, v = plans[k & 1]
    if v and not k & 2:
        return 1, None
    need = DEPS[p]
    if not need:
        return p, None
    if not k & 4 and any(not old[i] for i in need):
        return p, None
    reads = values[int(bool(k & 8))]
    if any(reads[i] is None for i in need):
        return p, None
    return p, reads[need[0]] if p < 5 else reads[need[0]] == reads[need[1]]


def required(y, truth):
    a, b, c = truth
    return y, [None, None, a, b, c, a == b, a == c, b == c][y]


def build(folder, panel, split, cohorts, missing, *, grade=True):
    data = read(folder / "native.json")
    m = read(folder / "manifest.json")
    if (
        hashlib.sha256((panel / f"{split}-text.json").read_bytes()).hexdigest()
        != data["inputs"][split]
    ):
        raise ValueError("Input mismatch")
    pairs = list(zip(*data["branches"][split], strict=True))
    keys = read(panel / f"{split}-key.json") if grade else None
    xs = []
    ys = []
    info = []
    heur = []
    for c in cohorts:
        available = [a["original"] is not None for a in m["assets"] if a["cohort"] == c]
        ready = [a["approved"] is not None for a in m["assets"] if a["cohort"] == c]
        labels = assignments(c)[1] if grade else None
        for who in PANELS[c]:
            raw = data["probes"][who]
            values = [
                [_consensus(probe.get(k, []), 1.0) for k in SKILLS] for probe in raw
            ]
            for off in missing:
                old = [v and i != off for i, v in enumerate(available)]
                for j, plans in enumerate(pairs):
                    x = trace(plans, old, ready, raw[0])
                    xs.append(x)
                    heur.append(hint(plans, x))
                    info.append((j, c, who, off))
                    if grade:
                        expect = required(keys[j][2], labels[who])
                        ys.append(
                            [output(plans, old, values, k) == expect for k in range(16)]
                        )
    return np.array(xs, float), np.array(ys, bool), np.array(heur, int), info


def split_dev(folder, panel):
    x, y, h, k = build(folder, panel, "check", [0, 1], [-1, 0, 1, 2])
    keys = read(panel / "check-key.json")
    use = np.array([keys[j][0] < 4 for j, *_ in k])
    return (x[use], y[use], h[use]), (x[~use], y[~use], h[~use])


def description(y, pred):
    a = _audit(y, pred)
    least = _minimal(y)
    fail = ~y[:, 0]
    any_ok = y.any(1)
    joint = fail & any_ok & ~y[:, [1, 2, 4, 8]].any(1)
    correct = y[np.arange(len(y)), pred]
    size = np.array([i.bit_count() for i in range(16)])
    return dict(
        a,
        net=a["gained"] - a["lost"],
        repairable=int((fail & any_ok).sum()),
        unresolved=int((~any_ok).sum()),
        joint=int(joint.sum()),
        joint_solved=int((correct & joint).sum()),
        minimal=int((least[np.arange(len(y)), pred] & fail).sum()),
        ambiguous=int((least.sum(1) > 1).sum()),
        attempts_after_failure=int((fail & (pred != 0)).sum()),
        changes=int(size[pred].sum()),
        blocked=int((~any_ok & (pred == 0)).sum()),
        profiles=np.bincount(pred, minlength=16).tolist(),
    )


def rank(y, p):
    s = _audit(y, p)
    return s["gained"] - 4 * s["lost"], -s["lost"], -sum(int(k).bit_count() for k in p)


def fit(folder, panel):
    record = {}
    m = read(folder / "manifest.json")
    x, y, h, info = build(folder, panel, "learn", [0, 1], [-1, 0, 1, 2])
    (z, t, dev_h), (w, u, gate_h) = split_dev(folder, panel)
    learned = {}
    for name in ["credit", "flat", "shuffle"]:
        now = time.perf_counter()
        p = policy(m)
        target = (
            y
            if name != "shuffle"
            else y[np.random.default_rng(7901).permutation(len(y))]
        )
        report = p.fit(
            x,
            target,
            groups=["learn"] * len(x),
            checks=(z, t, ["check"] * len(z)),
            structured=name != "flat",
        )
        digest = p.save(folder / (name + ".json"))
        other = policy(m)
        other.load(folder / (name + ".json"), sha256=digest)
        assert np.array_equal(p.predict(z), other.predict(z))
        learned[name] = other
        record[name] = dict(
            sha=digest,
            fit=report,
            admission=other.audit(w, u),
            seconds=time.perf_counter() - now,
        )
    fixed = max(range(16), key=lambda k: rank(t, np.full(len(t), k)))
    first = max([1, 2, 4, 8], key=lambda k: rank(t, np.full(len(t), k)))
    options = {
        "fixed": np.full(len(t), fixed),
        "heuristic": dev_h,
        "flat": learned["flat"].predict(z),
        "preserve": np.zeros(len(t), int),
    }
    record.update(
        fixed=fixed,
        first=first,
        rival=max(options, key=lambda k: rank(t, options[k])),
        dev={k: description(t, v) for k, v in options.items()},
        gate_rows=len(u),
    )
    with (folder / "selection.json").open("x") as f:
        json.dump(record, f, indent=2)
    print(
        folder.name,
        "dev",
        fixed,
        record["rival"],
        record["credit"]["fit"],
        record["credit"]["admission"],
    )


def conditional(folder, panel):
    """When the verifier already reports a failure, fit on failures only."""
    m = read(folder / "manifest.json")
    x, y, _, _ = build(folder, panel, "learn", [0, 1], [-1, 0, 1, 2])
    (z, t, h), (w, u, _) = split_dev(folder, panel)
    x, y = x[~y[:, 0]], y[~y[:, 0]]
    z, h, t = z[~t[:, 0]], h[~t[:, 0]], t[~t[:, 0]]
    output = {}
    fixed = max(range(1, 16), key=lambda i: rank(t, np.full(len(t), i)))
    options = {"fixed_failed": np.full(len(t), fixed), "heuristic": h}
    for method in ("failed", "flat_failed"):
        t0 = time.perf_counter()
        p = policy(m)
        report = p.fit(
            x,
            y,
            groups=["learn"] * len(x),
            checks=(z, t, ["check"] * len(z)),
            structured=method == "failed",
        )
        actions = p.predict(z)
        if method != "failed":
            options[method] = actions
        digest = p.save(folder / (method + ".json"))
        restored = policy(m)
        restored.load(folder / (method + ".json"), sha256=digest)
        assert np.array_equal(actions, restored.predict(z))
        output[method] = dict(
            sha=digest,
            fit=report,
            gate_on_failures=p.audit(w[~u[:, 0]], u[~u[:, 0]]),
            seconds=time.perf_counter() - t0,
        )
    output.update(
        fixed_failed=fixed, rival_failed=max(options, key=lambda k: rank(t, options[k]))
    )
    with (folder / "conditional.json").open("x") as f:
        json.dump(output, f, indent=2)
    print(folder.name, output["rival_failed"], fixed, output["failed"]["fit"])


def cases():
    return [("new", [2], [-1]), ("old", [0, 1], [-1]), ("outage", [2], [0, 1, 2])]


def predict(folder, panel):
    m = read(folder / "manifest.json")
    settings = read(folder / "selection.json") | read(folder / "conditional.json")
    heads = {}
    for name in ("credit", "flat", "shuffle", "failed", "flat_failed"):
        p = policy(m)
        p.load(folder / (name + ".json"), sha256=settings[name]["sha"])
        heads[name] = p
    out = {}
    for tag, cs, off in cases():
        x, _, h, info = build(folder, panel, "test", cs, off, grade=False)
        arms = {name: p.predict(x) for name, p in heads.items()}
        arms.update(
            preserve=np.zeros(len(x), int),
            singles=heads["credit"].predict(x, singles=True),
            singles_failed=heads["failed"].predict(x, singles=True),
            fixed_failed=np.full(len(x), settings["fixed_failed"]),
            heuristic=h,
            all=np.full(len(x), 15),
            fixed=np.full(len(x), settings["fixed"]),
            single_fixed=np.full(len(x), settings["first"]),
        )
        out[tag] = dict(rows=info, arms={k: v.tolist() for k, v in arms.items()})
    with (folder / "prediction.json").open("x") as f:
        json.dump(out, f)


def score(folder, panel):
    from panel import held

    if list(map(list, zip(*held())))[0] != read(panel / "test-text.json") or [
        list(k) for _, k in held()
    ] != read(panel / "test-key.json"):
        raise ValueError("Incorrect key")
    settings = read(folder / "selection.json") | read(folder / "conditional.json")
    out = read(folder / "prediction.json")
    scores = {}
    for tag, cs, off in cases():
        _, y, _, info = build(folder, panel, "test", cs, off)
        if out[tag]["rows"] != [list(k) for k in info]:
            raise ValueError("Unpaired rows")
        pred = {k: np.asarray(p) for k, p in out[tag]["arms"].items()}
        valid = {k: y[np.arange(len(y)), v] for k, v in pred.items()}
        keys = read(panel / "test-key.json")
        groups = np.array([keys[j][0] for j, *_ in info])
        draws = np.random.default_rng(7901).integers(0, 16, (10000, 16))
        arms = {}
        for k, v in pred.items():
            diff = valid["credit"].astype(float) - valid[k]
            delta = np.array([diff[groups == g].mean() for g in range(16)])
            ci = np.quantile(delta[draws].mean(1), [0.025, 0.975])
            compared = (valid["failed"].astype(float) - valid[k]) * (~y[:, 0])
            df = np.array([compared[groups == g].mean() for g in range(16)])
            arms[k] = dict(
                description(y, v),
                failed_ci=np.quantile(df[draws].mean(1), [0.025, 0.975]).tolist(),
                interval=ci.tolist(),
                fraction=float(diff.mean()),
            )
        curves, counts = np.unique(y, return_counts=True, axis=0)
        labels = []
        for a, n in zip(curves, counts):
            d = repair_credit(NAMES, a.tolist())
            labels.append(
                dict(
                    pattern="".join("1" if v else "0" for v in a),
                    n=int(n),
                    status=d.status,
                    alternatives=d.alternatives,
                    necessary=d.necessary,
                )
            )
        scores[tag] = dict(arms=arms, labels=labels, profile_counts=y.sum(0).tolist())
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    {"fit": fit, "predict": predict, "score": score, "conditional": conditional}[
        sys.argv[1]
    ](*map(Path, sys.argv[2:]))
