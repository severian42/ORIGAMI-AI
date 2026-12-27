"""Read stored geometry, logits and decisions. Models are unnecessary for a recount."""

import sys, json
from pathlib import Path
import numpy as np
from design import labels, read, check
from data import norm


def collect(root, folder, tag):
    truth = labels(root, tag, "test")
    rec = read(folder / "native", tag)
    z = {}
    times = {}
    with np.load(folder / (tag + "-pred.npz"), allow_pickle=False) as data:
        keys = data["keys"]
        assert len(keys) == len(truth)
        for name in data.files:
            if name == "keys":
                continue
            a = data[name].astype("d")
            assert np.isfinite(a).all()
            scores = (keys.astype("d") * a[:, None]).sum(-1) / np.linalg.norm(
                keys.astype("d"), axis=-1
            )
            ids = np.argmax(scores, axis=1)
            ids[np.sum(scores == np.max(scores, 1, keepdims=True), axis=1) != 1] = -1
            z[name] = np.tile(ids, [2, 1])
    assert np.array_equal(z["selected"], z[read(folder, tag + "-fit")["rival"]])
    work = set()
    for method, arm in rec.items():
        names = arm["names"]
        first, second = arm["order"]
        assert sorted(first) == sorted(second) == list(range(len(names)))
        assert all(i != j for i, j in zip(first, second))
        slots = []
        positions = 0
        for row, batches in zip(arm["order"], arm["batches"]):
            values = []
            for batch in batches:
                assert batch["max_key"] <= 55 and batch["max_query"] <= 6.6
                assert np.isfinite(batch["candidate_logits"]).all()
                positions += batch["positions"]
                for token, tie, scores in zip(
                    batch["answers"],
                    batch["tied"],
                    batch["candidate_logits"],
                    strict=True,
                ):
                    if token in names:
                        idx = names.index(token)
                        assert not tie and idx == int(np.argmax(scores))
                        values.append(row[idx])
                    else:
                        values.append(-1)
            slots.append(values)
        z["native_" + method] = np.array(slots)
        work.add(positions)
        times[method] = arm["seconds"]
    assert len(work) == 1
    h = np.load(folder / "native" / (tag + "-hidden.npy"), allow_pickle=False)
    assert np.isfinite(h).all() and len(h) == len(truth) * 2
    assert all(v.shape == (2, len(truth)) for v in z.values())
    return truth, z, dict(seconds=times, positions=work.pop())


def compute(root, folder, tags):
    rows = [collect(root, folder, tag) for tag in tags]
    gold = np.concatenate([a for a, b, c in rows])
    pred = {k: np.concatenate([b[k] for a, b, c in rows], axis=1) for k in rows[0][1]}
    n = len(gold)
    grid = tags[0] != "wic"
    if grid:
        clusters = np.tile(np.repeat(np.arange(6), 128), 4) + np.repeat([0, 6], n // 2)
        assert len(gold) == 3072
        paired = np.arange(n).reshape(2, 2, -1)[:, ::-1].flatten()
        other = gold[paired]
        changed = other != gold
        pred["wrong_operator"] = pred["operator"][:, paired]
        pred["native_wrong_operator"] = pred["native_operator"][:, paired]
    else:
        words = [norm(row[2]) for row in read(root, "wictest")]
        clusters = np.unique(words, return_inverse=True)[1]
        prior = np.bincount(labels(root, "wic", "train")).argmax()
        pred["train_majority"] = np.full((2, n), prior)
    groups = int(clusters.max() + 1)
    rng = np.random.default_rng(71511)
    counts = rng.multinomial(groups, np.full(groups, 1 / groups), 10000)
    denom = counts @ np.bincount(clusters)

    def interval(d):
        obs = np.bincount(clusters, weights=d.mean(0))
        return (100 * np.percentile(counts @ obs / denom, [2.5, 97.5])).tolist()

    result = {}
    for k, v in pred.items():
        hit = v == gold
        b = dict(
            correct=int(hit.sum()),
            n=2 * n,
            both=int(hit.all(0).sum()),
            offlist=int((v < 0).sum()),
            pct=100 * float(hit.mean()),
            ci=interval(hit),
            versus={},
        )
        if grid:
            cross = hit.reshape(2, -1, 4, 4)
            b.update(
                rows=int(cross.all(3).sum()),
                columns=int(cross.all(2).sum()),
                complete=int(cross.all((2, 3)).sum()),
                changed=int(changed.sum()),
                both_policies=int((hit[:, changed] & hit[:, paired][:, changed]).sum())
                // 2,
            )
        for base in (
            "selected",
            "native_selected",
            "operator",
            "native_operator",
            "additive",
            "pca",
            "shuffled",
            "no_interaction",
        ):
            ref = pred[base] == gold
            b["versus"][base] = dict(
                delta=100 * float(hit.mean() - ref.mean()),
                ci=interval(hit.astype(float) - ref),
                wins=int((hit & ~ref).sum()),
                losses=int((ref & ~hit).sum()),
            )
        result[k] = b
    return dict(cases=n, groups=groups, arms=result, costs=[r[2] for r in rows])


def report(root, output):
    return {
        model: {
            key: compute(root, output / model, tags)
            for key, tags in [("grid", ["00", "01", "10", "11"]), ("wic", ["wic"])]
        }
        for model in ["qwen", "smol"]
    }


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run with assertions")
    print(
        json.dumps(
            report(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, allow_nan=False
        )
    )
