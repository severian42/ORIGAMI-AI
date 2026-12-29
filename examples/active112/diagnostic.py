"""Paired wording intervention and reachable switches with frozen review identities."""

import argparse, hashlib, itertools
from pathlib import Path
import numpy as np
from evidence import (
    get,
    check,
    file_hash,
    write,
    open_study,
    measure,
    predict,
    load,
    read_bank,
    MODELS,
    verify_file,
)


def reformulate(item, panel):
    if panel == "tasks":
        check(item.startswith("Check ") and item.endswith(" Give just yes or no."))
        return (
            "Item "
            + item[6:].removesuffix(" Give just yes or no.")
            + " Answer yes or no."
        )
    check(
        item.startswith('Customer wrote "') and item.endswith("? Reply only yes or no.")
    )
    p, q = (
        item.removeprefix('Customer wrote "')
        .removesuffix("? Reply only yes or no.")
        .rsplit('"\nIs the topic ', 1)
    )
    return f"Request: {p}\nIs this about {q}? Answer yes or no."


def variants(fresh):
    return [
        (
            reformulate(c["prompt"], g["panel"]),
            g["skill"],
            1 if c["answer"] == "yes" else -1,
        )
        for g in get(fresh, "sealed")
        if g["panel"] in ("tasks", "language")
        for c in g["cases"]
    ]


def prepare(fresh, folder):
    folder.mkdir(mode=0o700)
    bank = [p for p, g, label in variants(fresh)]
    check(len(set(bank) - set(get(fresh, "bank"))) == len(bank) == 432)
    write(
        folder / "bank.json",
        sorted(bank, key=lambda s: hashlib.sha256(s.encode()).hexdigest()),
    )
    write(folder / "inputs.lock", {"bank.json": file_hash(folder / "bank.json")})


def count(m, y, b, prior):
    p = m * y > 0
    base = b * y > 0
    prev = prior * y > 0
    return dict(
        correct=int(p.sum()),
        pairs=int(p.reshape(-1, 2).all(1).sum()),
        fix=int(sum(p & ~base)),
        loss=int(sum(~p & base)),
        gained_vs_prior=int(sum(p & ~prev)),
        lost_vs_prior=int(sum(~p & prev)),
        changed=int(sum(np.sign(m) != np.sign(prior))),
    )


def diagnose(source, fresh, policies, results, folder, out):
    details = {}
    for name in MODELS:
        model, _, pool, answers, reader, _, _ = open_study(source, fresh, name)
        w = model.weights
        verify_file(policies / (name + ".json"), load(policies / "fit.lock"))
        verify_file(results / (name + ".npz"), load(results / "results.lock"))
        arms = load(policies / (name + ".json"))["arms"]["8"]
        m = arms["consequence"]
        events = m["queries"]
        prompts = [pool[r["index"]] for r in events]
        rows = []
        for p in model._anchors:
            for h, b in zip(p.x, p.base, strict=True):
                if np.sign(b) != np.sign(b + h @ w):
                    rows.append(np.r_[1, h])
        u, b, d = measure(prompts, reader, w)
        H = np.column_stack([np.ones(len(u)), u])
        A = np.vstack([rows, H])
        theta = np.r_[model._isolation.offset, model._isolation.direction]
        rhs = np.vstack([np.zeros((len(rows), len(u))), np.eye(len(u))])
        B = np.linalg.lstsq(A, rhs, rcond=None)[0]
        center = theta + B @ (-b / d - H @ theta)
        all_signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(u))))
        derived = center[:, None] + 0.45 * B @ all_signs.T
        actual = np.array([1 if r["action"] == "apply" else -1 for r in events])
        np.testing.assert_allclose(
            center + 0.45 * B @ actual,
            np.r_[m["policy"]["offset"], m["policy"]["direction"]],
            atol=1e-7,
            rtol=0,
        )
        original = [
            (c["prompt"], g["skill"], 1 if c["answer"] == "yes" else -1)
            for g in get(fresh, "sealed")
            for c in g["cases"]
        ]
        controls, meta = read_bank(folder / name / "features.npz")
        check(
            meta["bank"] == file_hash(folder / "bank.json")
            and meta["model"] == model.identity
        )
        data = details[name] = dict(runs=meta["runs"])
        raw = np.load(results / (name + ".npz"), allow_pickle=False)
        for title, part, read in [
            ("original", original, reader),
            ("rematched", variants(fresh), controls),
        ]:
            ps, skills, labels = zip(*part, strict=True)
            y = np.array(labels)
            bank = measure(ps, read, w)
            x, z, motion = bank
            chosen = predict(m, bank)
            prior = predict(arms["static"], bank)
            mat = np.column_stack([np.ones(len(x)), x])
            grades = z[:, None] + motion[:, None] * np.clip(mat @ derived, 0, 1)
            low = mat @ center - 0.45 * np.abs(mat @ B).sum(1)
            high = mat @ center + 0.45 * np.abs(mat @ B).sum(1)
            reachable = np.sign(z + np.clip(low, 0, 1) * motion) != np.sign(
                z + np.clip(high, 0, 1) * motion
            )
            check(
                np.array_equal(
                    reachable, np.sign(grades.min(1)) != np.sign(grades.max(1))
                )
            )
            if title == "original":
                np.testing.assert_array_equal(chosen, raw["8_consequence"])
                strata = {s: raw["split"] == s for s in ("protected", "cold")}
                strata["eligible"] = ~(strata["cold"] | strata["protected"])
            else:
                strata = {"rematched": np.ones(len(ps), bool)}
            for j, mask in strata.items():
                change = mask & (np.sign(z) != np.sign(z + motion))
                data[j] = dict(
                    n=int(mask.sum()),
                    switches=int(change.sum()),
                    reachable=int(sum(reachable & mask)),
                    moved_margins=int(sum(mask & (abs(prior - chosen) > 1e-7))),
                    strategies={
                        a: count(
                            predict(arm, bank)[mask], y[mask], z[mask], prior[mask]
                        )
                        for a, arm in arms.items()
                        if not a.startswith("seed")
                    },
                )
                print(
                    name,
                    j,
                    {k: v for k, v in data[j].items() if k != "strategies"},
                    data[j]["strategies"]["consequence"],
                )
    write(out, details)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    s = a.study
    if a.prepare:
        prepare(s / "fresh", s / "format")
    else:
        diagnose(
            a.source,
            s / "fresh",
            s / "policies",
            s / "results",
            s / "format",
            s / "diagnostic.json",
        )
