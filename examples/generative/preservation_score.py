"""Independent scoring from saved generated strings and per-step minimum path margins."""

import numpy as np
from pathlib import Path
import argparse, json
from collections import Counter
from preserve_cases import independent, protection
from cases import tests

POLICIES = ("plain", "observe", "backtrack", "predictive", "oracle")


def confusion(warned, outcome, eligible):
    return dict(
        tp=int(np.sum(eligible & warned & outcome)),
        fp=int(np.sum(eligible & warned & ~outcome)),
        fn=int(np.sum(eligible & ~warned & outcome)),
        tn=int(np.sum(eligible & ~warned & ~outcome)),
    )


def path_scores(steps, p):
    m, x, q, y, a = (
        np.asarray([s[k] for s in steps])
        for k in ("current", "forecast", "preview", "full", "alternative")
    )
    assert all(np.isfinite(v).all() for v in [m, x, q, y, a])
    active = m > 0
    truth = y <= 0
    warnings = dict(
        forecast=x <= 0, quarter=q <= 0, near=m < 0.05, drift=(m - q) > 0.05
    )
    estimates = {k: confusion(w, truth, active) for k, w in warnings.items()}
    actions = [s["action"] for s in steps]
    chosen = np.stack(
        [
            dict(full=y, repair=a, half=a, preview=q, skip=m)[action][i]
            for i, action in enumerate(actions)
        ]
    )
    assert np.array_equal(chosen[:-1], m[1:])
    if p != "observe":
        assert np.all(chosen > 0)
    return dict(
        atrisk=int(active.sum()),
        predictions=estimates,
        distinct_dangerous_paths=int(((y <= 0) & active).any(0).sum()),
        dangerous_steps=int(((y <= 0) & active).any(1).sum()),
        forecast_steps=confusion(
            ((x <= 0) & active).any(1),
            ((y <= 0) & active).any(1),
            np.ones(len(m), dtype=bool),
        ),
        path_flips=int((active & (chosen <= 0)).sum()),
        actions=dict(Counter(actions)),
        forecast_mae=float(abs(y[active] - x[active]).mean()),
        margin_unchanged_mae=float(abs(y[active] - m[active]).mean()),
    )


def panel(rows, before, after):
    assert rows.keys() == before.keys() == after.keys()
    result = {}
    for key, v in rows.items():
        assert len(v) == len(before[key]) == len(after[key])
        a, b = [
            np.array([s == row["answer"].strip() for row, s in zip(v, r[key])])
            for r in (before, after)
        ]
        result[key] = dict(
            n=len(a),
            initial=int(a.sum()),
            correct=int(b.sum()),
            lost=int((a & ~b).sum()),
            gained=int((~a & b).sum()),
        )
    return result


def arithmetic_code(rows, doc):
    """Secondary functional check. A restricted grammar and eight numerical probes."""
    from transfer import signature
    import re

    status = []
    for i, row in enumerate(rows, 32):
        name = re.search(r"[(]([a-z]+)[)]", row["prompt"]).group(1)
        expected = signature(row["answer"].strip(), name)
        assert expected is not None
        status.append(
            [
                signature(doc[k]["coding"][i], name) == expected
                for k in ("base", "final")
            ]
        )
    a, b = np.array(status).T
    return dict(
        n=len(a),
        initial=int(a.sum()),
        correct=int(b.sum()),
        lost=int((a & ~b).sum()),
        gained=int((b & ~a).sum()),
    )


def losses(stats):
    return sum(r["lost"] for k, r in stats.items() if k != "target")


def analyze(root, seeds):
    audit = tests()
    fresh = independent()
    for k, r in fresh.items():
        audit[k] += r
    check = protection()
    saved = {}
    output = {}
    old = None
    pos = {}
    for policy in POLICIES:
        rows = []
        hits = []
        for seed in seeds:
            doc = json.loads((root / f"{seed}-{policy}.json").read_text())
            cfg = doc["settings"]
            if old is None:
                old = (doc["profile"], doc["base"], doc["old_base"])
            assert old == (doc["profile"], doc["base"], doc["old_base"])
            assert cfg["steps"] == 32 and cfg["tokens"] == 10 and cfg["seed"] == seed
            verified = panel(check, doc["old_base"], doc["old_after"])
            external = panel(audit, doc["base"], doc["final"])
            unseen = panel(
                fresh,
                *[{k: d[k][32:] for k in fresh} for d in (doc["base"], doc["final"])],
            )
            for key, obs in [
                ("held", unseen),
                ("audit", external),
                ("checks", verified),
            ]:
                assert all(
                    all(doc[key][k][stat] == v for stat, v in m.items())
                    for k, m in obs.items()
                )
            outcome = np.array(
                [
                    a == r["answer"].strip()
                    for a, r in zip(doc["final"]["target"], audit["target"])
                ]
            ).reshape(2, 64, 2)
            hits.append(outcome)
            detail = None
            if policy != "plain":
                guard = doc["preservation"]
                assert guard["policy"] == policy and guard["passes"] == 97
                assert all(
                    v[0] == verified[k]["initial"] for k, v in guard["coverage"].items()
                )
                work = [
                    doc["work"][k]
                    for k in ("fit_positions", "vocab_rows", "decode_positions")
                ] + [guard["positions"], guard["path_tokens"]]
                assert pos.setdefault(seed, work) == work
                detail = path_scores(guard["steps"], policy)
            rows.append(
                dict(
                    seed=seed,
                    selected=doc["selected"],
                    seconds=doc["seconds"],
                    audit_seconds=doc["evaluation_seconds"],
                    accuracy=float(outcome.mean()),
                    dispatch=float(outcome[0].mean()),
                    inventory=float(outcome[1].mean()),
                    paired=float(outcome.all(-1).mean()),
                    known=verified,
                    external=external,
                    fresh=unseen,
                    code_signature=arithmetic_code(fresh["coding"], doc),
                    known_lost=losses(verified),
                    external_lost=losses(external),
                    fresh_lost=losses(unseen),
                    detail=detail,
                )
            )
        saved[policy] = np.stack(hits)
        output[policy] = dict(
            runs=rows,
            command=float(saved[policy].mean()),
            fit_seconds=float(np.mean([r["seconds"] for r in rows])),
        )
    for policy, o in output.items():
        gaps = (saved["predictive"].astype(float) - saved[policy]).mean((0, 3))
        rng = np.random.default_rng(745)
        sims = np.mean(
            [v[rng.integers(len(v), size=(5000, len(v)))].mean(1) for v in gaps], axis=0
        )
        o.update(
            gap=float(gaps.mean()), interval=np.quantile(sims, [0.025, 0.975]).tolist()
        )
        for r, c in zip(o["runs"], output["observe"]["runs"]):
            r["passes"] = bool(
                r["selected"] > 0
                and r["known_lost"] == 0
                and r["detail"] is not None
                and r["detail"]["path_flips"] == 0
                and r["paired"] >= 0.70
                and min(r["dispatch"], r["inventory"]) >= 0.8
                and r["accuracy"] >= c["accuracy"] - 0.02
            )
        print(
            policy,
            round(o["command"] * 100, 2),
            round(o["fit_seconds"], 2),
            [
                (
                    r["selected"],
                    r["known_lost"],
                    r["fresh_lost"],
                    r["external_lost"],
                    r["passes"],
                )
                for r in o["runs"]
            ],
        )
    return dict(
        methods=output,
        positions=pos,
        setup_seconds=doc["setup_seconds"],
        parameters=doc["parameters"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 73])
    a = p.parse_args()
    result = analyze(a.folder, a.seeds)
    (a.folder / "results.json").write_text(json.dumps(result, indent=2) + "\n")
