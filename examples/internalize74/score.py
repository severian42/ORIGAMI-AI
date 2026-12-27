"""Open answer keys only after the blind restart. Count mistakes and fixes, including failed courses."""

import sys, json, hashlib
from pathlib import Path
import numpy as np


def measure(root, panel):
    root = Path(root)
    panel = Path(panel)
    raw = json.loads((root / "predictions.json").read_text())
    logs = json.loads((root / "audit.json").read_text())
    rows = []
    acquisition = []
    for i, d in enumerate(raw["panels"]):
        path = panel / f"prompts{i}.json"
        assert d["prompt_sha"] == hashlib.sha256(path.read_bytes()).hexdigest()
        keys = json.loads((panel / f"grading{i}.json").read_text())
        assert all(len(z) == len(keys) for z in d["rows"].values())
        a = {s: y for tag, s, y in keys if tag == "new"}
        traces = logs[i]["traces"]
        cases = [r for r in traces if r["subject"] in a]
        extra = [r for r in traces if r["subject"] not in a]
        events = [
            (p, a[r["subject"]], j) for r in cases for j, p in enumerate(r["events"])
        ]

        def grade(t):
            return sum(
                p[t] == (" Alice" if y == (" store", " home")[j] else " Bob")
                for p, y, j in events
            )

        acquisition.append(
            dict(
                eligible=sum(r["eligible"] for r in cases),
                checks=len(events),
                hits=grade("proposal"),
                original=grade("original"),
                stored=sum(p["stored"] for p, _, _ in events),
                reused=sum(p["reused"] for p, _, _ in events),
                negative_admitted=sum(r["eligible"] for r in extra),
                negative_supported=sum(
                    r["discovery"] is not None and r["discovery"]["answer"] is not None
                    for r in extra
                ),
                spent=sum(r["discovery"]["spent"] for r in cases if r["discovery"]),
                stress_spent=sum(
                    r["discovery"]["spent"] for r in extra if r["discovery"]
                ),
            )
        )
        for n, (tag, s, y) in enumerate(keys):
            rows.append((i, n, tag, s, y, {k: v[n] for k, v in d["rows"].items()}))
    arms = list(rows[0][5])
    summary = {}
    for arm in arms:
        results = {}
        for tag in ["new", "seen", "override", "reverse", "guard", "unrelated"]:
            keep = [r for r in rows if r[2] == tag]
            if not keep:
                continue
            v = [r[5][arm] for r in keep]
            b = [r[5]["base"] for r in keep]
            out = dict(
                n=len(keep),
                changed=sum(z["top_id"] != p["top_id"] for z, p in zip(v, b)),
                pair_changes=sum(z["answer"] != p["answer"] for z, p in zip(v, b)),
            )
            if keep[0][4] is not None:
                y = [r[4] for r in keep]
                pair = np.array([a["answer"] == t for a, t in zip(v, y)])
                old = np.array([a["answer"] == t for a, t in zip(b, y)])
                top = np.array([a["top"] == t for a, t in zip(v, y)])
                auto = np.array(
                    [a["answer"] == a["top"] and abs(a["gap"]) >= 5 for a in v]
                )
                out.update(
                    correct=int(pair.sum()),
                    fixed=int((pair & ~old).sum()),
                    broke=int((~pair & old).sum()),
                    first=int(top.sum()),
                    auto=int(auto.sum()),
                    auto_wrong=int((auto & ~pair).sum()),
                )
                if tag == "new":
                    mat = pair.reshape(3, 8, 16)
                    out.update(
                        courses=mat.sum((1, 2)).tolist(),
                        formats=mat.sum((0, 2)).tolist(),
                        all_formats=int(mat.all(1).sum()),
                    )
                    rng = np.random.default_rng(740)
                    ix = rng.integers(16, size=(10000, 3, 16))
                    for rival in ("base", "plain", "replay", "permuted"):
                        delta = pair.astype(float) - np.array(
                            [r[5][rival]["answer"] == r[4] for r in keep]
                        )
                        per = delta.reshape(3, 8, 16).mean(1)
                        boot = per[np.arange(3)[None, :, None], ix].mean((1, 2))
                        out[rival] = np.round(
                            100
                            * np.array(
                                [delta.mean(), *np.quantile(boot, [0.025, 0.975])]
                            ),
                            2,
                        ).tolist()
            results[tag] = out
        summary[arm] = results
    return dict(
        acquisition=acquisition,
        gates=[r["gate"] for r in logs],
        metrics=summary,
        timing=dict(
            acquire=sum(r["seconds"] for r in logs) + logs[0]["setup"],
            train=sum(r["seconds_fit"] for r in logs) + logs[0]["load"],
            fit_tokens=sum(r["tokens"] for r in logs),
            control=sum(r["control_seconds"] for r in logs),
            cold=raw["total"],
            cold_tokens=raw["tokens"],
        ),
    )


if __name__ == "__main__":
    print(json.dumps(measure(*sys.argv[1:]), indent=1))
