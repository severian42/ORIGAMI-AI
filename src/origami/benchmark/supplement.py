"""Supplementary paired comparisons. Descriptive only. They never select a policy."""

import numpy as np
from .convergence import read_json, digest
from .panel import TASKS, PRIMARY, rows
from .trial import verify_run, locked, effects, cluster_ids
from .science import SCIENCE_PINS, science_rows, prepare_science


def secondary(inputs, output):
    root, out, cfg, _ = verify_run(inputs, output)
    lock = locked(out)
    report = read_json(out / "report.json")
    if (
        report["decisions"] != digest(out / "decisions.json")
        or report["predictions"] != digest(out / "predictions.json")
        or read_json(out / "transfer.json")["predictions"]
        != digest(out / "transfer-predictions.json")
    ):
        raise ValueError("Stale predictions")
    votes = read_json(out / "predictions.json")["predictions"]
    cross = read_json(out / "transfer-predictions.json")
    paired = {}
    for a in ("small", "frozen"):
        panel = {}
        samples = {}
        for i, t in enumerate(TASKS):
            info = rows(root, t, True)
            y = np.array([r["label"] for r in info])
            groups = cluster_ids(t, info)
            p = votes[a][t]
            b = cross[a][t]
            simple = lock["scores"][a][t]["simple"]
            # Post-run diagnostic only. A constant guess can mimic a biased teacher.
            hist = {
                name: np.bincount(v, minlength=(3 if t == "cb" else 2)).tolist()
                for name, v in {**b, "teacher": votes["joint"][t]["mean"]}.items()
            }
            panel[t] = dict(histograms=hist)
            for k, x, z in [
                ("selected_vs_first", p["selected"], p["first"]),
                ("selected_vs_simple", p["selected"], p[simple]),
                ("contrast_feature", p["mix"], p["simple_mix"]),
                ("map_vs_source", b["bridge"], b["native"]),
                ("map_vs_direct", b["bridge"], b["direct"]),
                ("map_vs_mispaired", b["bridge"], b["mispaired"]),
            ]:
                stats, draw = effects(y, x, z, groups, cfg["seed"] + 30 + i)
                panel[t][k] = stats
                if t in PRIMARY:
                    samples.setdefault(k, []).append(draw)
        panel["primary"] = {
            key: dict(
                delta=float(np.mean([panel[t][key]["delta"] for t in PRIMARY])),
                interval=np.quantile(np.mean(boot, axis=0), [0.025, 0.975]).tolist(),
            )
            for key, boot in samples.items()
        }
        paired[a] = panel
    prepare_science(root)
    start = 0
    records = {
        arm: read_json(out / "science" / (arm + ".json"))
        for arm in ("ce", "joint", "consistency", "frozen")
    }
    if any(v["lock"] != report["decisions"] for v in records.values()):
        raise ValueError("Stale science records")
    summary = read_json(out / "science.json")
    for i, t in enumerate(SCIENCE_PINS):
        info = science_rows(root, t, blind=False)
        y = np.array([r["choices"]["label"].index(r["answerKey"]) for r in info])
        groups = np.unique(
            [" ".join(r["question"].casefold().split()) for r in info],
            return_inverse=True,
        )[1]
        end = start + len(info)

        def get(a, m="mean"):
            pred = records[a]["predictions"][m][start:end]
            if np.sum(y == pred) != summary["scores"][t][a][m]:
                raise ValueError("Stored accuracy does not match")
            return pred

        paired[t] = {}
        for k, x, z in [
            ("mean_vs_frozen", get("joint"), get("frozen")),
            ("mean_vs_ce", get("joint"), get("ce")),
            ("mean_vs_consistency", get("joint"), get("consistency")),
            ("probe_vs_mean", get("joint", "transferred"), get("joint")),
            ("blend_vs_mean", get("joint", "blend"), get("joint")),
            ("probe_vs_shuffle", get("joint", "transferred"), get("joint", "shuffled")),
        ]:
            paired[t][k] = effects(y, x, z, groups, cfg["seed"] + 74 + i)[0]
        start = end
    return paired
