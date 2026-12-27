"""Exploratory two-code fallback. Compare to the same constrained baseline."""

from pathlib import Path
import sys
from learn17 import samples, controls, join
from score17 import one, totals, difference, calibration, TARGET
from origami.evolve.adaptive_verify import _fit, _formatted, _sample, _load_route
from origami.evolve.intrinsic_verify import _views
from origami.evolve.nexus import _read, _atomic, digest


def save(path, data):
    if path.exists():
        raise FileExistsError(path)
    _atomic(path, data)


def train(root, prev, key, warm):
    tag = key + ("-warm" if warm else "")
    rows, views, state, prior, cached = samples(root, prev, key, warm)
    constrained = []
    for t, y, g, s in rows:
        p, z = cached[id(t)]
        plan = _views(p)
        u = _sample(p, dict(z, native=_formatted(plan, z["native"])))
        constrained.append((u, y, g, s))
    cfg = dict(_fit(constrained, state, views), restrict_invalid=True)
    params = controls(constrained, cfg, cached, prior)
    save(root / (tag + "-codes.json"), cfg)
    save(root / (tag + "-codes-controls.json"), dict(params=params, prior=prior))
    print(tag, cfg["threshold"], cfg["guard_support"], params["single"], flush=True)


def measure(root, key, warm):
    tag = key + ("-warm" if warm else "")
    raw = _read(root / (tag + "-results.json"))["predictions"]
    bank = _read(root / (key + "-test-bank.json"))
    rows = _read(root / "test.json")["rows"]
    policy = _load_route(root / (tag + "-codes.json"), bank["state"])
    if not policy["restrict_invalid"]:
        raise ValueError("Expected constrained policy")
    ctrl = _read(root / (tag + "-codes-controls.json"))
    original = _read(root / (tag + "-adaptive.json"))
    oldctrl = _read(root / (tag + "-controls.json"))
    predictions = []
    for (r, z), before in zip(join(rows, bank), raw, strict=True):
        p = r["prompt"]
        plan = _views(p)
        prior = one(dict(prompt=p), z, original, oldctrl)
        if any(prior[k] != before[k] for k in prior):
            raise ValueError("Original text arm changed")
        record = dict(z)
        for field in ("native", "edited", "rotation"):
            record[field] = _formatted(plan, z[field])
        if record["native"]["text"] != z["base"]:
            raise ArithmeticError("Different starting code")
        res = one(dict(prompt=p), record, policy, ctrl)
        tie = z["native"]["scores"][0] == z["native"]["scores"][1]
        predictions.append(
            dict(
                **res,
                case=r["case"],
                task=r["task"],
                gold=r["answer"],
                pair=plan["pair"],
                original=z["native"]["text"],
                native_tie=tie,
                constrained=not before["valid"],
                candidate_text=z["edited"]["text"],
            )
        )
    summary = {}
    for group in (
        "new",
        *TARGET,
        "wino",
        "position",
        "ambiguous",
        "repaired_format",
        "native_valid",
        "exclude_ties",
    ):
        if group in ("repaired_format", "native_valid", "exclude_ties"):
            selected = [
                p
                for p in predictions
                if p["task"] in TARGET
                and (
                    not p["native_tie"]
                    if group == "exclude_ties"
                    else p["constrained"] == (group == "repaired_format")
                )
            ]
        else:
            selected = [
                p
                for p in predictions
                if p["task"] in (TARGET if group == "new" else (group,))
            ]
        table = {k: totals(selected, k) for k in selected[0]["output"]}
        summary[group] = dict(
            totals=table,
            calibration=calibration(selected),
            effects=(
                {
                    k: difference(selected, "adaptive", k)
                    for k in ("preserve", "intrinsic", "single")
                }
                if group != "ambiguous"
                else {}
            ),
        )
        if group in ("new", "wino", "ambiguous", "native_valid", "repaired_format"):
            print(
                tag,
                group,
                table["adaptive"]["before"],
                *(
                    f'{k} +{v["fixes"]}/-{v["harm"]} ({v["flagged"]})'
                    for k, v in table.items()
                    if k in ("adaptive", "intrinsic", "single")
                ),
            )
    save(
        root / (tag + "-codes-results.json"),
        dict(
            predictions=predictions,
            summary=summary,
            policy=digest(policy),
            inputs=digest(rows),
            state=bank["state"],
            single=ctrl["params"]["single"],
        ),
    )


if __name__ == "__main__":
    root, prev = map(Path, sys.argv[1:3])
    for k in ("qwen", "smol"):
        for warm in (False, True):
            if sys.argv[3] == "fit":
                train(root, prev, k, warm)
            elif sys.argv[3] == "audit":
                measure(root, k, warm)
            else:
                raise ValueError("Choose fit or audit")
