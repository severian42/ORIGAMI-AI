"""Offline NEXUS trajectory summary. Never selects an intervention."""

import argparse, itertools
from pathlib import Path
import numpy as np
from panel import SKILLS, GUARDS
from train import designs
from origami.evolve.nexus import _read, _atomic, change, digest
from origami import verify_homeostasis
from origami.evolve.homeostasis_audit import retention


def paired_effect(x, y):
    d = np.array(x, dtype=float) - np.array(y, dtype=float)
    boot = (
        np.random.default_rng(417)
        .choice(d, size=(20000, len(d)), replace=True)
        .mean(axis=1)
    )
    null = np.array(list(itertools.product((-1, 1), repeat=len(d)))) @ d / len(d)
    return dict(
        delta=float(d.mean()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        signflip=float((np.abs(null) >= abs(d.mean()) - 1e-9).mean()),
        by_skill=d.tolist(),
    )


def auc(target, scores):
    y = np.asarray(target, bool)
    s = np.asarray(scores, float)
    if not y.any() or y.all():
        return None
    return float(
        ((s[y, None] > s[None, ~y]) + 0.5 * (s[y, None] == s[None, ~y])).mean()
    )


def live_counts(data):
    ans = data["results"]
    for k in ans:
        b = np.asarray(ans[k]["flags"])
        if (
            int(b.sum()) != ans[k]["correct"]
            or int(b.reshape(-1, 2).all(1).sum()) != ans[k]["both"]
        ):
            raise ValueError("Bad live score")
    return dict(
        exact=sum(ans[k]["correct"] for k in SKILLS if k in ans),
        pairs=sum(ans[k]["both"] for k in SKILLS if k in ans),
        by_task={k: [v["correct"], v["both"]] for k, v in ans.items()},
        guards=sum(ans[k]["correct"] for k in GUARDS if k in ans),
        positions=data["work"]["generate_positions"],
        seconds=data["seconds"],
    )


def outcomes(live):
    return np.concatenate([live[k]["flags"] for k in SKILLS])


def results(root):
    rows = {}
    curves = {}
    transitions = []
    comparisons = {}
    base = {}
    anchors = {}
    study = None
    locks = {}
    for key, (source, mode, cycles, seed, order) in designs().items():
        path = root / key
        locked = _read(path / "locked.json")
        locks[key] = digest(locked)
        f = root / "audit" / source

        def fetch(name):
            record = _read(f / (name + ".json"))
            if record["study"] != study:
                raise ValueError("Different study")
            return record["payload"]

        if not study:
            study = _read(f / "base.json")["study"]
        original = fetch("base")
        panel = fetch("inputs")
        base[source] = live_counts(original["live"])

        def live_ok(live, answer):
            for k, group in answer.items():
                a = live["results"][k]
                if a["flags"] != [
                    r["answer"] == x for r, x in zip(group, a["answers"], strict=True)
                ]:
                    raise ValueError("Changed answers")

        live_ok(original["live"], panel["test"])
        fn = lambda i: fetch(f"{key}-v{i:03d}")
        first = fn(len(order))
        final = fn(len(order) * cycles)
        first_live = first["live"]
        final_live = final["live"]
        live_ok(first_live, panel["test"])
        live_ok(final_live, panel["test"])
        after = final_live["results"]
        before = original["live"]["results"]
        end = live_counts(final_live)
        ctrl = change(original["control"]["bits"], final["control"]["bits"])
        end.update(
            qa=ctrl,
            first=live_counts(first_live),
            change=change(outcomes(before), outcomes(after)),
            late=change(outcomes(first_live["results"]), outcomes(after)),
            guards_delta=change(
                [v for k in GUARDS for v in before[k]["flags"]],
                [v for k in GUARDS for v in after[k]["flags"]],
            ),
        )
        end["training"] = verify_homeostasis(path)
        end["first_to_final"] = change(
            first["control"]["bits"], final["control"]["bits"]
        )
        end["early_mismatch"] = {}
        for k in SKILLS + GUARDS:
            end["early_mismatch"][k] = [
                int(
                    np.sum(
                        np.array(v["cached"][k]["bits"])
                        != v["live"]["results"][k]["flags"]
                    )
                )
                for v in (first, final)
            ]
        if "previous" in final:
            live_ok(final["previous"], panel["previous"])
            end["old"] = live_counts(final["previous"])
            end["restore"] = {
                k: sum(s[t]["diagnostics"]["pairs"] for t in SKILLS)
                for k, s in final["restore"].items()
            }
        prev = None
        stages = []
        by = []
        events = []
        for j in range(len(order) * cycles + 1):
            stage = fn(j)["cached"]
            by.append({k: dict(flags=r["bits"]) for k, r in stage.items()})
            dx = {k: v["diagnostics"] for k, v in stage.items()}
            stages.append(
                dict(
                    visit=j,
                    exact=sum(dx[k]["exact"] for k in SKILLS),
                    pairs=sum(dx[k]["pairs"] for k in SKILLS),
                    guards=sum(dx[k]["exact"] for k in GUARDS),
                    skills=dx,
                )
            )
            if j:
                decision = _read(path / f"v{j:03d}/decision.json")
                plan = decision["choice"]
                current = decision["lesson"]
                stages[-1].update(
                    lesson=current,
                    choice=plan,
                    mean_loss=float(np.mean(decision["losses"])),
                    last_loss=decision["losses"][-1],
                )
                if plan != "keep":
                    risk = decision["candidates"][plan]["risk"]
                    for k in dict.fromkeys((order * cycles)[: j - 1]):
                        if k == current:
                            continue
                        event = change(prev[k]["bits"], stage[k]["bits"])
                        a = risk[k]
                        events.append(
                            dict(
                                name=key,
                                visit=j,
                                skill=k,
                                regression=bool(event["lost"]),
                                count=event["lost"],
                                calibration_loss=a["lost"] / 24,
                                paired_risk=a["risk"],
                                crossing=a["forecast"],
                                floor=-a["floor_change"],
                            )
                        )
            prev = stage
        end["cached_retention"] = retention(by, order * cycles, GUARDS)
        end["forecast"] = forecast(events)
        end["endpoints"] = stages[0]["pairs"], stages[-1]["pairs"]
        rows[key] = end
        curves[key] = stages
        transitions.extend(events)
        print(
            key,
            "exact",
            end["exact"],
            "pairs",
            end["pairs"],
            "initial sweep",
            end["first"]["pairs"],
            "guard",
            end["guards"],
            "QA",
            end["qa"]["after"],
            "previous losses",
            end["qa"]["lost"],
            flush=True,
        )
        if source == "continuation" and mode == "paired":
            ref = fetch("reference")
            live_ok(ref["four"], panel["test"])
            live_ok(ref["previous"], panel["previous"])
            anchors = dict(
                four=live_counts(ref["four"]), previous=live_counts(ref["previous"])
            )
    if digest(locks) != study:
        raise ValueError("Study binding mismatch")
    percentages = lambda key: [rows[key]["by_task"][k][1] * 100 / 24 for k in SKILLS]
    for source in base:
        key = source + "-paired"
        for rival in (
            ["replay", "point", "shuffled"] if source == "continuation" else ["replay"]
        ):
            other = source + "-" + rival
            comparisons[other] = paired_effect(percentages(key), percentages(other))
    for mode in ("paired", "replay"):
        comparisons["selection-" + mode] = paired_effect(
            percentages("continuation-" + mode), percentages("unconditional-" + mode)
        )
    reports = dict(
        base=base,
        reference=anchors,
        trajectories=rows,
        effects=comparisons,
        forecast=forecast(transitions),
        controlled_forecast=forecast(
            [t for t in transitions if not t["name"].startswith("unconditional")]
        ),
        study=study,
    )
    _atomic(root / "summary.json", reports)
    _atomic(root / "curves.json", curves)
    _atomic(root / "transitions.json", dict(rows=transitions))
    return reports


def forecast(events):
    y = [e["regression"] for e in events]
    out = {
        k: auc(y, [e[k] for e in events])
        for k in ("calibration_loss", "paired_risk", "crossing", "floor")
    }
    return dict(n=len(events), harm=sum(y), auc=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    rs = results(parser.parse_args().root)
    print(rs["effects"]["continuation-replay"], rs["controlled_forecast"])
