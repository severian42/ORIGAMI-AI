"""Collect aggregate study metrics. Run after scoring and both native checks."""

from pathlib import Path
import argparse, hashlib, json


def summarize(work, hardware):
    data = dict(
        models={},
        protocol=dict(
            seeds=[42, 73],
            lr=2e-5,
            steps=32,
            hardware=hardware,
            positions_order=[
                "fit_positions",
                "vocab_rows",
                "decode_positions",
                "guard_positions",
                "guard_path_tokens_per_read",
            ],
            sources="Synthetic commands and protected completions. Secondary analysis on ARC validation.",
            passed="Local criterion only, excludes held-out retention. See docs/PRESERVATION.md.",
        ),
    )
    for name, label in [("small", "135M"), ("model", "360M")]:
        root = work / name
        read = lambda s: json.loads((root / (s + ".json")).read_text())
        r = read("results")
        d = read("direct")
        d["sampled"] = len(d["checks"])
        d["disagreements"] = sum(
            (x["full"] <= 0) != (x["proposal"] != x["original"])
            for x in d.pop("checks")
        )
        native = read("predictive-native")
        d.update(
            native_outputs=sum(len(t) for t in native["actual"].values()),
            native_mismatches=sum(len(t) for t in native["mismatches"].values()),
        )

        r["direct_42"] = d
        for seed in (42, 73):
            ref = read(str(seed) + "-predictive")
            r.setdefault("comparisons", {})[seed] = dict(
                oracle_identical=read(str(seed) + "-oracle")["final"] == ref["final"],
                observe_equals_plain=read(str(seed) + "-observe")["final"]
                == read(str(seed) + "-plain")["final"],
            )

            for pol in ("plain", "predictive", "observe", "oracle", "backtrack"):
                x = read(str(seed) + "-" + pol)
                rr = next(
                    run for run in r["methods"][pol]["runs"] if run["seed"] == seed
                )
                rr["audit_sha256"] = hashlib.sha256(
                    json.dumps(x["final"], sort_keys=True).encode()
                ).hexdigest()
        if (root / "arc.json").exists():
            arc = read("arc")
            repeat = json.loads((work / ("plain-" + name) / "run.json").read_text())
            if repeat["settings"] != read("42-plain")["settings"]:
                raise ValueError("Unmatched ARC control")
            r["arc_control_selection"] = [
                read("42-plain")["selected"],
                repeat["selected"],
            ]
            r["arc_control_commands"] = [
                read("42-plain")["audit"]["target"]["correct"],
                repeat["audit"]["target"]["correct"],
            ]
            r["arc_42"] = arc
            a = [read("arc-" + k) for k in ("base", "plain", "predictive")]
            assert len(set(y["positions"] for y in a)) == 1
            r["arc_work"] = [{k: y[k] for k in ("positions", "seconds")} for y in a]
            for method in ("first", "mean"):
                print(
                    label,
                    method,
                    [
                        [
                            sum(v[method][k][m] for v in arc.values())
                            for m in ("initial", "correct", "lost", "gained")
                        ]
                        for k in ("plain", "predictive")
                    ],
                    [
                        sum(v[method][k] for v in arc.values())
                        for k in ("rescued", "additional_losses")
                    ],
                )
        data["models"][label] = r

    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--hardware", default="unspecified")
    args = p.parse_args()
    summary = summarize(args.work, args.hardware)
    with args.output.open("x") as out:
        json.dump(summary, out, indent=1, allow_nan=False)
        out.write("\n")
