"""Paired transfer audit on frozen candidates, including failed attempts."""

from collections import Counter, defaultdict
import math, sys, time
from pathlib import Path
import numpy as np
from learn17 import join, options
from origami.evolve.adaptive_verify import (
    _sample,
    _predict,
    _load_route,
    _new,
    _NAMES,
    _estimate,
)
from origami.evolve.nexus import _read, _atomic, digest
from origami.evolve.intrinsic_verify import _restriction, _views, _scores, _core, _vote

TARGET = ("copa", "paws", "squad")
PRIOR = ("intrinsic", "pooled", "ridge")
EXTRA = (
    "preserve",
    "single",
    "trigger80",
    "stack_raw",
    "vote_raw",
    "rotation",
    "direct",
)


def one(u, r, cfg, ctrl):
    """All decisions except gold and case identifiers are computed here."""
    p = u["prompt"]
    plan = _views(p)
    native = r["native"]["text"]
    _new(cfg, p)
    pair = plan["pair"]
    valid = native in pair
    reason = _restriction(p, plan, "transfer")
    if not reason and not valid:
        reason = "malformed_native"
    params = ctrl["params"]
    prior = ctrl["prior"]
    calls = {k: False for k in list(params["cuts"]) + list(PRIOR) + list(EXTRA)}
    val = {}
    school = None
    score = None
    name = None
    readings = None
    certainty = None
    count = 0
    work = 0
    if not reason:
        t = _sample(p, r)
        b = t["base"]
        alt = pair[int(b > 0)]
        if (
            r["base"] != native
            or r["dose"] != -18 * b
            or abs(r["edited"]["relative"]) > 0.129
        ):
            raise ValueError("Invalid alternative")
        z = options(t, params)
        out = _predict(cfg, t)
        calls.update({k: v > params["cuts"][k] for k, v in z.items()})
        assert calls["adaptive"] == bool(out["sign"]) and out["score"] == z["adaptive"]
        calls.update(
            single=calls[params["single"]],
            trigger80=z["adaptive"] > 0.8,
            stack_raw=z["stack"] > 0.5,
            vote_raw=z["vote"] > 0.5,
            rotation=calls["adaptive"],
            direct=calls["adaptive"],
        )
        raw = _scores(plan, r, prior)
        short = _scores(_views(_core(p)), r["short"], prior) if r["short"] else None
        for k in PRIOR:
            sign, _ = _vote(k, raw, short, prior)
            calls[k] = bool(sign * b < 0)
        val = z
        score = out["score"]
        name = out["channel"]
        reason = out["reason"]
        readings = out["readings"]
        certainty = {k: float(s) for k, s in zip(_NAMES, params["global"])}
        if cfg["threshold"] < 1:
            count = 44 if r["short"] else 22
            work = r["tokens"] + (r["short"] or {}).get("tokens", 0)
    answer = dict.fromkeys(calls, native)
    for k, challenge in calls.items():
        if not challenge:
            continue
        candidate = (
            alt
            if k == "direct"
            else r["rotation" if k == "rotation" else "edited"]["text"]
        )
        if candidate == alt:
            answer[k] = candidate
    return dict(
        valid=valid,
        native=native,
        score=score,
        channel=name,
        readings=readings,
        global_trust=certainty,
        flags=calls,
        output=answer,
        cues=val,
        reason=reason,
        probes=count,
        probe_tokens=work,
    )


def roc(scores, wrong):
    # Rank statistic with half credit for matching scores.
    s = np.asarray(scores)
    m = np.asarray(wrong, dtype=bool)
    if not (m.any() and (~m).any()):
        return None
    delta = s[m, None] - s[~m]
    return float(np.mean((delta > 0) + 0.5 * (delta == 0)))


def totals(data, method):
    n = len(data)
    labeled = [r for r in data if r["gold"] is not None]

    def hit(r):
        return r["gold"] == r["output"][method]

    def old(r):
        return r["gold"] == r["native"]

    gains = [r for r in labeled if hit(r) and not old(r)]
    costs = [r for r in labeled if not hit(r) and old(r)]
    done = {r["case"] for r in gains}
    lost = {r["case"] for r in costs}
    cases = defaultdict(list)
    for r in labeled:
        cases[r["case"]].append(r)
    exposed = sum(any(map(old, v)) for v in cases.values())
    return dict(
        n=n,
        groups=len({r["case"] for r in data}),
        invalid=sum(not r["valid"] for r in data),
        before=sum(map(old, labeled)),
        wrong=sum(r["valid"] and not old(r) for r in labeled),
        flagged=sum(r["flags"][method] for r in data),
        changes=sum(r["output"][method] != r["native"] for r in data),
        false=sum(r["flags"][method] and old(r) for r in labeled),
        fixes=len(gains),
        harm=len(costs),
        net=len(gains) - len(costs),
        after=sum(map(hit, labeled)),
        gained_groups=len(done),
        lost_groups=len(lost),
        mixed=len(done & lost),
        exposed=exposed,
        intact_before=sum(all(map(old, v)) for v in cases.values()),
        intact_after=sum(all(map(hit, v)) for v in cases.values()),
        upper_if_zero=1 - 0.05 ** (1 / exposed) if not costs and exposed else None,
    )


def difference(data, a, b, draws=10000):
    diff = defaultdict(Counter)
    for r in data:
        if r["gold"] is None:
            continue
        diff[r["task"]][r["case"]] += int(r["output"][a] == r["gold"]) - int(
            r["output"][b] == r["gold"]
        )
    rng = np.random.default_rng(17071)
    boot = np.zeros(draws)
    up = down = delta = 0
    for task, counts in sorted(diff.items()):
        vals = np.array(list(counts.values()))
        up += int(sum(vals > 0))
        down += int(sum(vals < 0))
        delta += int(vals.sum())
        boot += rng.choice(vals, size=(draws, len(vals))).sum(1)
    sign = min(
        1,
        2
        * sum(math.comb(up + down, i) for i in range(min(up, down) + 1))
        / 2 ** (up + down),
    )
    return dict(
        pp=100 * delta / len(data),
        ci=np.percentile(100 * boot / len(data), [2.5, 97.5]).tolist(),
        group_wins=up,
        group_losses=down,
        sign_p=sign,
    )


def calibration(data):
    active = [r for r in data if r["gold"] is not None and r["readings"]]
    if not active:
        return {}
    rep = {}
    for k in _NAMES:
        subset = [r for r in active if r["readings"][k]["trust"] is not None]
        if not subset:
            continue
        brier = []
        prior = []
        correct = 0
        for r in subset:
            z = r["readings"][k]
            hit = int(r["pair"][int(z["evidence"] < 0)] == r["gold"])
            correct += hit
            brier.append((hit - z["trust"]) ** 2)
            prior.append((hit - r["global_trust"][k]) ** 2)
        rep[k] = dict(
            n=len(subset),
            correct=correct,
            conditional=float(np.mean(brier)),
            global_loss=float(np.mean(prior)),
        )
    rank = {
        k: roc(
            [r["cues"][k] for r in active], [r["native"] != r["gold"] for r in active]
        )
        for k in (
            "adaptive",
            "stack",
            "confidence",
            "surface",
            "vote",
            "global",
            "strength",
            "one_source",
        )
    }
    chosen = Counter(r["channel"] for r in active if r["flags"]["adaptive"])
    return dict(active=len(active), readouts=rep, auc=rank, selected=dict(chosen))


def evaluate(root, key, warm):
    start = time.monotonic()
    tag = key + ("-warm" if warm else "")
    path = root / f"{tag}-results.json"
    if path.exists():
        raise FileExistsError(path)
    rows = _read(root / "test.json")["rows"]
    bank = _read(root / f"{key}-test-bank.json")
    cfg = _load_route(root / f"{tag}-adaptive.json", bank["state"])
    ctrl = _read(root / f"{tag}-controls.json")
    if ctrl["prior"]["state"] != bank["state"] or ctrl["params"]["full"] != cfg["beta"]:
        raise ValueError("Unpaired controls")
    data = []
    for u, r in join(rows, bank):
        res = one({"prompt": u["prompt"]}, r, cfg, ctrl)
        data.append(
            dict(
                **res,
                case=u["case"],
                task=u["task"],
                gold=u["answer"],
                pair=_views(u["prompt"])["pair"],
            )
        )
    summary = {}
    for name in ("new", *TARGET, "wino", "position", "ambiguous"):
        part = [r for r in data if r["task"] in (TARGET if name == "new" else (name,))]
        groups = Counter(r["case"] for r in part)
        if set(groups.values()) != {4}:
            raise ValueError("Incomplete case")
        totals_by_method = {k: totals(part, k) for k in part[0]["output"]}
        stats = (
            {
                k: difference(part, "adaptive", k)
                for k in ("preserve", "single", "stack", "intrinsic")
            }
            if name != "ambiguous"
            else {}
        )
        summary[name] = dict(
            totals=totals_by_method, effects=stats, calibration=calibration(part)
        )
        print(
            tag,
            name,
            *(
                f'{k} +{z["fixes"]}/-{z["harm"]} ({z["flagged"]})'
                for k, z in totals_by_method.items()
                if k in ("adaptive", "intrinsic", "single")
            ),
        )
    _atomic(
        path,
        dict(
            predictions=data,
            summary=summary,
            state=bank["state"],
            inputs=digest(rows),
            policy=digest(cfg),
            controls=digest(ctrl),
            single=ctrl["params"]["single"],
            elapsed=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    for key in ("qwen", "smol"):
        for warm in (False, True):
            evaluate(Path(sys.argv[1]), key, warm)
