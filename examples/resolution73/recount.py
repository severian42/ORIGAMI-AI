"""Count native outputs, with the cost of independent checks reported separately."""

from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import json, sys
from study import read, rows, layout, TAGS, ARMS, NAMES


def unpack(rec, tag, n):
    assert np.array_equal(rec["layout"], layout(tag)) and rec["names"] == NAMES
    decoded = []
    for order, calls in zip(rec["layout"], rec["batches"], strict=True):
        tokens = []
        for batch in calls:
            for t, tied in zip(batch["answers"], batch["tied"], strict=True):
                tokens.append(order[NAMES.index(t)] if t in NAMES and not tied else -1)
        assert len(tokens) == n
        decoded.append(tokens)
    return np.array(decoded)


def sample(root, be, model, tag, part):
    d = root / be / model / tag
    i, j, _ = rows(part)
    target = np.array(read(root / "data" / tag[0] / (tag[1] + "-truth.json")))[i, j]
    truth = np.tile(target, (2, 1))
    assert np.all(
        np.sort(target.reshape(-1, 4, 4), axis=1) == np.arange(4)[None, :, None]
    )
    assert np.all(
        np.sort(target.reshape(-1, 4, 4), axis=2) == np.arange(4)[None, None, :]
    )
    records = read(d / (part + "-native.json"))
    out = {k: unpack(records[k], tag, len(i)) for k in ARMS}
    questions = read(d / (part + "-queries.json"))
    with np.load(d / (part + ".npz")) as data:
        matched = (
            (out["active"] >= 0)
            & (out["active"] == data["active_rank"])
            & (out["active"] == data["active_table"])
        )
    asked = np.array([r is not None for r in questions["active"]])
    verified = matched & asked & (out["active"] == truth)
    out["reviewed"] = np.where(verified, out["active"], out["operator"])
    out["agreement"] = np.where(matched & asked, out["active"], out["operator"])
    return (
        out,
        truth,
        questions,
        verified,
        matched & asked,
        {k: r["seconds"] for k, r in records.items()},
    )


def result(b, a, y, group):
    delta = (a == y).astype(float) - (b == y)
    v = np.asarray([delta[:, group == n].mean() for n in range(8)])
    boot = v[np.random.default_rng(7339).integers(0, 8, (10000, 8))].mean(axis=1)
    return dict(
        n=int(y.size),
        correct=int((a == y).sum()),
        invalid=int((a < 0).sum()),
        both=int((a == y).all(0).sum()),
        fix=int((delta == 1).sum()),
        loss=int((delta == -1).sum()),
        wrong_change=int(((a != b) & (a != y)).sum()),
        gain=float(delta.mean()),
        ci=np.quantile(boot, [0.025, 0.975]).tolist(),
        groups=v.tolist(),
    )


def score(root, be, model):
    panel = {}
    for part in ("dev", "confirm", "protect", "new", "practiced"):
        bucket = defaultdict(list)
        clock = Counter()
        spent = Counter()
        counts = Counter()
        roles = Counter()
        query = defaultdict(list)
        for tag in TAGS:
            out, y, questions, verified, attempted, timing = sample(
                root, be, model, tag, part
            )
            clock.update(timing)
            counts.update(
                dict(
                    reviews=int(attempted.sum()),
                    passes=int(verified.sum()),
                    sources_to_recheck=int(verified.sum()),
                )
            )
            group = rows(part)[0] // 4 + 4 * int(tag[0])
            for arm in ("active", "entropy", "random", "ridge", "wrong"):
                rows_q = questions[arm]
                price = np.array([q["cost"] if q else 0 for q in rows_q])
                spent[arm] += int(price.sum()) * 2
                if arm == "active":
                    roles.update(
                        (
                            "none"
                            if q is None
                            else ["left", "right", "outcome"][min(q["slot"], 2)]
                        )
                        for q in rows_q
                    )
                    for index, q in enumerate(rows_q):
                        if q is None:
                            continue
                        query["gain"].extend([q["value"]] * 2)
                        query["effect"].extend(
                            (
                                (out[arm][:, index] == y[:, index]).astype(int)
                                - (out["passive"][:, index] == y[:, index])
                            ).tolist()
                        )
                if arm not in ("active", "entropy", "random"):
                    continue
                # Counterfactual batch allocation. Score depends on the question only.
                rank = np.array(
                    [
                        (
                            (
                                min(r["mass"], 1 - r["mass"])
                                if arm == "entropy"
                                else r["value"]
                            )
                            if r
                            else -1
                        )
                        for r in rows_q
                    ]
                )
                if arm == "random":
                    rank = np.random.default_rng(73070 + int(tag)).random(len(price))
                include = np.zeros(len(rank), bool)
                include[np.argsort(-rank, kind="stable")[: len(rank) // 4]] = True
                out[arm + "_quarter"] = np.where(include, out[arm], out["passive"])
                spent[arm + "_quarter"] += int(price[include].sum()) * 2
                if arm == "active":
                    out["online"] = np.where(rank >= 0.05, out[arm], out["passive"])
                    spent["online"] += int(price[rank >= 0.05].sum()) * 2
            for k, value in dict(out, truth=y, group=group).items():
                bucket[k].append(value)
        arrays = {k: np.concatenate(v, axis=-1) for k, v in bucket.items()}
        y, group = arrays.pop("truth"), arrays.pop("group")
        stats = {k: result(arrays["passive"], v, y, group) for k, v in arrays.items()}
        for method in ("operator", "entropy", "random", "ridge"):
            stats["vs_" + method] = result(arrays[method], arrays["active"], y, group)
        stats["review_vs_original"] = result(
            arrays["operator"], arrays["reviewed"], y, group
        )
        stats["quarter_vs_entropy"] = result(
            arrays["entropy_quarter"], arrays["active_quarter"], y, group
        )
        bins = []
        for lo, hi in zip([0, 0.01, 0.05, 0.2], [0.01, 0.05, 0.2, 1.1]):
            val = np.array(query["gain"])
            effect = np.array(query["effect"])
            mask = (val >= lo) & (val < hi)
            if mask.any():
                bins.append(
                    [
                        lo,
                        int(mask.sum()),
                        float(val[mask].mean()),
                        float(effect[mask].mean()),
                    ]
                )
        panel[part] = dict(
            scores=stats,
            seconds=clock,
            observation_units=spent,
            review=counts,
            role_per_case=roles,
            value_bins=bins,
        )
    return panel


if __name__ == "__main__":
    print(
        json.dumps(
            {
                name: score(Path(sys.argv[1]), sys.argv[2], name)
                for name in ("qwen", "smol")
            },
            sort_keys=True,
            indent=1,
        )
    )
