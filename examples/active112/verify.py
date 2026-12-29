"""Independent evidence check. No acquisition classes or rank-one update equations."""

from pathlib import Path
import argparse
import numpy as np
from evidence import check, open_study, load, verify_file, write, MODELS, get


def vector(policy, n):
    return np.r_[policy.offset, policy.direction or (0.0,) * n]


def verify(source, fresh, policies, results, out):
    summary = {}
    verify_file(results / "metrics.json", load(results / "results.lock"))
    metrics = load(results / "metrics.json")
    for name in MODELS:
        model, make, prompts, answers, reader, _, _ = open_study(source, fresh, name)
        p = policies / (name + ".json")
        verify_file(p, load(policies / "fit.lock"))
        fit = load(p)
        w = model.weights
        prior = vector(model._isolation, len(w))

        def point(p):
            x, s, _ = reader(p)
            x = x.astype(float)
            x = x / np.sqrt(sum(x * x))
            return np.r_[1.0, x], float(s[1]) - float(s[0])

        rows = []
        for r in model._anchors:
            for x, b in zip(r.x, r.base, strict=True):
                if np.sign(b) != np.sign(b + x @ w):
                    rows.append(np.r_[1.0, x])
        n = len(rows)
        target = [0.0] * n
        primary = fit["arms"]["8"]["consequence"]
        events = primary["queries"]
        check(len({item["index"] for item in events}) == len(events) <= 8)
        for r in events:
            prompt = prompts[r["index"]]
            h, b = point(prompt)
            motion = h[1:] @ w
            check(answers[prompt] == r["outcome"] and b * (b + motion) < 0)
            full_right = (b + motion > 0) == (answers[prompt] == "yes")
            check(full_right == (r["action"] == "apply"))
            cut = -b / motion
            check(abs(cut - r["threshold"]) < 1e-8)
            rows.append(h)
            target.append(cut + (0.45 if full_right else -0.45) - h @ prior)
        # Constrained least norm in the original coordinates using a rectangular SVD.
        delta = np.linalg.lstsq(np.stack(rows), target, rcond=None)[0]
        recorded = np.r_[primary["policy"]["offset"], primary["policy"]["direction"]]
        err = float(np.max(np.abs(recorded - prior - delta)))
        check(err < 1e-7)
        verify_file(results / (name + ".npz"), load(results / "results.lock"))
        raw = np.load(results / (name + ".npz"), allow_pickle=False)
        test = get(fresh, "sealed")
        labels = {}
        for g in test:
            for c in g["cases"]:
                labels[c["prompt"]] = c["answer"]
        check(not set(labels) & set(prompts) and len(labels) == 844)
        derived = []
        for prompt in labels:
            h, b = point(prompt)
            derived.append(b + np.clip(h @ (prior + delta), 0.0, 1.0) * (h[1:] @ w))
        np.testing.assert_array_equal(np.sign(raw["8_consequence"]), np.sign(derived))
        check(np.max(abs(raw["8_consequence"] - derived)) < 1e-7)
        y = np.array([1 if s == "yes" else -1 for s in labels.values()])
        np.testing.assert_array_equal(y, raw["y"])
        frozen = raw["8_frozen"] * y > 0
        full = raw["8_full"] * y > 0
        static = raw["8_static"] * y > 0
        for budget, records in metrics[name]["budgets"].items():
            for arm, table in records.items():
                scores = raw[budget + "_" + arm]
                ok = y * scores > 0
                for g, expected in table.items():
                    j = raw["family"] == g
                    counts = [
                        sum(j),
                        sum(j & ok),
                        sum(ok[j][::2] & ok[j][1::2]),
                        sum(j & ok & ~frozen),
                        sum(j & ~ok & frozen),
                        sum(j & ~ok & static),
                        sum(j & ~ok & full),
                        sum(j & (scores == 0)),
                    ]
                    check(counts == expected, (name, g, budget, arm))
        summary[name] = dict(
            old_constraints=n,
            reviews=len(events),
            max_coefficient_error=err,
            tested=len(labels),
            total_arrays=len(raw.files),
            verified_choices=sum(r["action"] == "apply" for r in events),
            moved_others=[r["moved_others"] for r in events],
            possible_switches=[r["other_switches"] for r in events],
        )
        print(name, summary[name])
    write(out, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "fresh", "policies", "results", "out"):
        p.add_argument(k, type=Path)
    verify(**vars(p.parse_args()))
