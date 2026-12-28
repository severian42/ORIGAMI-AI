"""Count entire pairs, coverage failures and lost answers from saved, private responses."""

from pathlib import Path
import json, argparse, hashlib
import numpy as np
from course import compare
from evaluate import ARMS, load


def count(flags):
    return dict(
        correct=sum(flags),
        pairs=sum(x and y for x, y in zip(flags[::2], flags[1::2], strict=True)),
        n=len(flags),
    )


def score(root):
    for name, digest in load(root / "inputs.json").items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Study inputs changed")
    ext = load(root / "outside.json")
    original = load(root / "course.json")["data"]
    names = list(dict.fromkeys(r["skill"] for r in ext))
    if len(names) != 7:
        raise ValueError("Wrong course")
    summaries = {}
    for arm in ARMS:
        d = load(root / (arm + "-outside.json"))
        study = load(root / (arm + ".json"))
        if set(study["active"]) != set(study["replayed"]):
            raise ValueError("Missing live checks")
        records = {}
        state = load(root / arm / "runtime.json")
        if state["active"] != study["active"]:
            raise ValueError("Changed revisions")
        for code in state["records"]:
            f = root / arm / (code + ".json")
            if hashlib.sha256(f.read_bytes()).hexdigest() != code:
                raise ValueError("Changed event")
            event = load(f)
            records[event["skill"]] = event
        if list(records) != names or len(names) != len(state["records"]):
            raise ValueError("Missing or out-of-order lesson")
        if set(d["rows"]) != set(names) or any(
            x["matched"] != 12 for x in study["replayed"].values()
        ):
            raise ValueError("Incomplete scoring or replay")
        if set(study["active"]) != {k for k, v in records.items() if v["approved"]}:
            raise ValueError("Approval history mismatch")
        expected_checks = [
            (k, prior)
            for i, k in enumerate(names)
            if records[k]["approved"] and records[k]["method"] == "native"
            for prior in names[:i]
            if records[prior]["approved"]
        ]
        if [(x["skill"], x["earlier"]) for x in d["checks"]] != expected_checks:
            raise ValueError("Missing earlier-skill comparisons")
        tasks = {}
        for name in names:
            event = records[name]
            rows = [c for r in ext if r["skill"] == name for c in r["cases"]]
            v = d["rows"][name]
            if v["active"] != event["approved"]:
                raise ValueError("Unexpected selection")
            if not len(rows) == len(v["route"]) == len(v["base"]) == 24:
                raise ValueError("Incomplete outside panel")

            def flags(pred):
                return [
                    compare(name, r["answer"], y)
                    for r, y in zip(rows, pred, strict=True)
                ]

            b = flags(v["base"])
            a = flags(v["route"])
            rounds = event["training"]["rounds"]
            tasks[name] = dict(
                base=count(b),
                deployed=count(a),
                fallback=count(a if v["active"] else b),
                lost=sum(x and not y for x, y in zip(b, a)),
                gained=sum(y and not x for x, y in zip(b, a)),
                new_wording=count(a[12:]),
                familiar=count(a[:12]),
                unanswered=v["route"].count(None),
                active=v["active"],
                method=event["method"],
                parent=event["parent"] is not None,
                reasons=event["reasons"],
                forced=event["forced_loss"],
                protected=event["qualification"]["protected_flags"].count(True),
                qualification=event["candidate"]["correct"],
                initial=event["training"]["initial_dev"]["both"],
                dev=event["training"]["dev"]["both"],
                practice=[x["review"]["first"] for x in rounds if x["review"]],
                archived=rounds[-1]["archive_pairs"],
                promoted=sum(x["promoted"] for x in rounds),
                updates=event["work"]["updates"],
                step_seconds=event["seconds"],
            )
        earlier = []
        for check in d["checks"]:
            old = check["earlier"]
            gold = [
                c["answer"]
                for r in original
                if r["skill"] == old and r["role"] == "test"
                for c in r["cases"]
            ]
            if check["restored"] != records[old]["candidate"]["outputs"]:
                raise ValueError("Lost earlier responses after restoration")
            prior = records[old]["candidate"]["flags"]
            forced = [
                compare(old, a, b) for a, b in zip(gold, check["forced"], strict=True)
            ]
            earlier.append(
                dict(
                    earlier=old,
                    skill=check["skill"],
                    old=sum(prior),
                    lost=sum(x and not y for x, y in zip(prior, forced, strict=True)),
                )
            )
        summaries[arm] = dict(
            tasks=tasks,
            earlier=earlier,
            elapsed=study["elapsed"],
            eval_seconds=d["seconds"],
            costs=study["costs"],
            peak_gpu=study.get("peak_gpu_bytes"),
            replayed=sum(v["matched"] for v in study["replayed"].values()),
        )

    def count_pairs(arm, key):
        return np.array([summaries[arm]["tasks"][s][key]["pairs"] for s in names[1:]])

    contrasts = {}
    for arm in ARMS[1:]:
        diff = count_pairs("evolve", "deployed") - count_pairs(arm, "deployed")
        g = np.random.default_rng(811).choice(diff, (20000, len(diff))).sum(axis=1)
        contrasts[arm] = dict(
            gain=int(sum(diff)),
            early=int(sum(diff[:3])),
            late=int(sum(diff[3:])),
            skills=int(sum(diff > 0)),
            interval=np.quantile(g, [0.025, 0.975]).tolist(),
        )
    return dict(
        names=names,
        arms=summaries,
        contrasts=contrasts,
        useful=all(
            x["gain"] >= 6 and x["skills"] >= 3 and x["late"] >= x["early"]
            for x in contrasts.values()
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    a = p.parse_args()
    print(json.dumps(score(a.study), indent=2, allow_nan=False))
