"""Score stored token predictions and paired, role-changing counterfactuals."""

import json, sys
from pathlib import Path
import numpy as np


def stats(pred, gold):
    # group, repeat, output-name permutation, requested combination
    hit = pred == gold
    return dict(
        correct=int(hit.sum()),
        n=int(hit.size),
        complete=int(hit.all(-1).sum()),
        quartets=int(hit.size // 4),
        both_names=int(hit.all(-2).sum()),
        offlist=int((pred < 0).sum()),
        by_group=hit.mean((1, 2, 3)).tolist(),
    )


def read_one(path, phase):
    raw = json.loads((path / (phase + ".json")).read_text())
    order = np.asarray(raw["order"])
    g = len(order)
    assert (
        order.shape == (g, 8, 2, 4)
        and np.all(np.sort(order, axis=-1) == np.arange(4))
        and (order[:, :, 0] != order[:, :, 1]).all()
    )
    gold = order.argsort(axis=-1)

    def labels(batches):
        return np.array(
            [
                b["names"].index(t) if t in b["names"] else -1
                for b in batches
                for t in b["answers"]
            ]
        ).reshape(gold.shape)

    arms = {}
    seconds = {}
    first = None
    for key, rec in raw["native"].items():
        batch = rec["batches"]
        assert len(batch) == g * 2
        positions = sum(b["positions"] for b in batch)
        if first is None:
            first = positions
        assert positions == first
        for b in batch:
            assert (
                len(b["ids"]) == len(b["answers"]) == 32 and len(set(b["names"])) == 4
            )
            assert b["max_key"] <= 55 and b["max_query"] <= 6.6
            assert np.isfinite(b["candidate_logits"]).all()
        arms[key] = labels(batch)
        seconds[key] = rec["seconds"]
    for key, rec in raw["reference"].items():
        arms["direct_" + key] = np.array(rec["predictions"]).reshape(gold.shape)
        seconds["direct_" + key] = rec["seconds"]
    if "prompt" in raw:
        prompt = raw["prompt"]
        arms["prompt"] = labels(prompt["batches"])
        arms["constrained_prompt"] = np.array(
            [j for batch in prompt["batches"] for j in batch["best"]]
        ).reshape(gold.shape)
        seconds["prompt"] = prompt["seconds"]
    # Reconstruct the continuous scores without importing the library.
    archive = path / (phase + ".npz")
    with np.load(archive, allow_pickle=False) as h:
        left = h["bank"]
        right = h["clinc"]
        assert np.isfinite(h["final"]).all()
        cols = []
        for x in (left, right):
            assert x.shape == (g, 2, 2, 8, 31) and np.allclose(
                np.linalg.norm(x, axis=-1), 1, atol=1e-5
            )
            u = x[:, :, 1].reshape(-1, 31)
            s = np.linalg.svd(u - u.mean(0), compute_uv=False)
            cols.append(
                dict(
                    rank=int(np.sum(s > 1e-5 * s[0])),
                    participation=float(np.sum(s * s) ** 2 / np.sum(s**4)),
                )
            )
        for idx in np.ndindex(*gold.shape):
            i, j, variant, query = idx
            scores = [
                sum(
                    np.dot(x[i, a, 1, j], x[i, b, 0, j])
                    for x, a, b in zip(
                        (left, right), divmod(query, 2), divmod(int(opt), 2)
                    )
                )
                for opt in order[i, j, variant]
            ]
            a = arms["direct_linked"][idx]
            assert max(scores) - scores[a] < 1e-5
    for site, indices in (("no_bank", [2, 3, 0, 1]), ("no_clinc", [1, 0, 3, 2])):
        assert np.array_equal(arms[site], arms[site][..., indices])
    rng = np.random.default_rng(70127)
    draws = rng.integers(g, size=(10000, g))
    results = {}
    ref = arms["linked"] == gold
    for k, a in arms.items():
        r = stats(a, gold)
        gap = (ref * 1.0 - (a == gold)).mean((1, 2, 3))
        r.update(
            delta_points=float(gap.mean() * 100),
            ci=np.percentile(100 * gap[draws].mean(1), [2.5, 97.5]).tolist(),
            fixed=int((ref & (a != gold)).sum()),
            broken=int((~ref & (a == gold)).sum()),
            agreement=int((a == arms["linked"]).sum()),
        )
        results[k] = r
    return dict(
        arms=results,
        seconds=seconds,
        positions=first,
        full_prompt_positions=sum(
            b["positions"] for b in raw.get("prompt", {}).get("batches", [])
        ),
        spectrum=cols,
        source=raw["costs"],
    )


def main(folder):
    return {
        key: {
            split: read_one(Path(folder) / key, split)
            for split in ("new_pair", "new_intent")
        }
        for key in ("qwen", "smol")
    }


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    print(json.dumps(main(sys.argv[1]), indent=2, allow_nan=False))
