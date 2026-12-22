"""Calibrate on development prompts, then score a separate challenge file."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from origami import from_pretrained
from shelf import (
    HERE,
    check_model,
    measured_layers,
    request_key,
    digest,
    inventory,
    lexical,
    read_csv,
    semantic,
    shortlist,
)


def outcomes(items, cases, matrix, cutoff):
    rows = []
    for case, scores in zip(cases, matrix, strict=True):
        ids = [r["id"] for r in shortlist(items, scores, cutoff)]
        raw = [r["id"] for r in shortlist(items, scores, 0.0)]
        key = case["expected"]
        rows.append(
            dict(
                **case,
                ids=ids,
                best=float(max(scores)),
                raw=raw,
                top3=int(key in ids),
                top1=int(key in ids[:1]),
                false=int(key == "-" and bool(ids)),
            )
        )
    return rows


def summary(rows):
    return dict(
        supported=sum(r["expected"] != "-" for r in rows),
        outside=sum(r["expected"] == "-" for r in rows),
        raw3=sum(r["expected"] in r["raw"] for r in rows),
        **{k: sum(r[k] for r in rows) for k in ("top3", "top1", "false")},
    )


def choose(candidates, items, cases):
    winner = None
    cap = sum(c["expected"] == "-" for c in cases) // 6
    for param, matrix in candidates:
        best = None
        for threshold in sorted(set(matrix.max(axis=1)) | {1.01}):
            ss = summary(outcomes(items, cases, matrix, float(threshold)))
            key = (ss["top3"], ss["top1"], -ss["false"])
            if ss["false"] <= cap and (best is None or key >= best[0]):
                best = key, dict(cutoff=float(threshold), dev=ss)
        if winner is None or best[0] > winner[0]:
            winner = best[0], param, best[1], matrix
    return winner


def fit(items, cases, words, chars, layers):
    lk, w, lex, lm = choose(
        ((w, (1 - w) * words + w * chars) for w in (0.5, 1.0, 0.0)), items, cases
    )
    sk, block, sem, sm = choose(layers, items, cases)
    hk, alpha, hybrid, _ = choose(
        ((a, (1 - a) * lm + a * sm) for a in (0.25, 0.5, 0.75)), items, cases
    )
    default = "lexical" if lk >= max(sk, hk) else "hybrid" if hk >= sk else "semantic"
    return dict(
        catalog=digest(items),
        char_weight=w,
        layer=block,
        default=default,
        lexical=dict(**lex, semantic_weight=0),
        semantic=dict(**sem, semantic_weight=1),
        hybrid=dict(**hybrid, semantic_weight=alpha),
        reserved=[request_key(c["request"]) for c in cases],
    )


def test(items, cases, words, chars, sm, cfg):
    w = cfg["char_weight"]
    lm = (1 - w) * words + w * chars
    a = cfg["hybrid"]["semantic_weight"]
    outputs = {}
    for name, matrix in [
        ("lexical", lm),
        ("semantic", sm),
        ("hybrid", (1 - a) * lm + a * sm),
        ("permuted", (1 - a) * lm + a * np.roll(sm, 1, axis=1)),
    ]:
        rows = outcomes(
            items,
            cases,
            matrix,
            cfg["hybrid" if name == "permuted" else name]["cutoff"],
        )
        outputs[name] = dict(
            totals=summary(rows),
            rows=rows,
            groups={
                k: summary([r for r in rows if r["kind"] == k])
                for k in sorted(set(c["kind"] for c in cases))
            },
        )
    for name in ("hybrid", "semantic"):
        delta = {}
        for r, control in zip(
            outputs[name]["rows"], outputs["lexical"]["rows"], strict=True
        ):
            if r["expected"] != "-":
                delta.setdefault(r["expected"], []).append(r["top3"] - control["top3"])
        values = np.array([np.mean(v) for v in delta.values()])
        sample = (
            np.random.default_rng(42).choice(values, (10000, len(values))).mean(axis=1)
        )
        outputs[name]["paired_item_mean_and_interval"] = [
            float(values.mean()),
            *np.quantile(sample, [0.025, 0.975]).tolist(),
        ]
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "test"])
    p.add_argument("--catalog", default=HERE / "catalog.csv")
    p.add_argument("--cases")
    p.add_argument(
        "--model",
        required=True,
        help="Local dense checkpoint folder or cached HF alias",
    )
    p.add_argument(
        "--download", action="store_true", help="Allow a Hub download for --model"
    )
    p.add_argument("--policy", default=HERE / "policy.json")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--layers",
        nargs="+",
        type=int,
        help="Fit on a subset of the model’s measured layers",
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output file")
    if args.layers and args.mode != "fit":
        p.error("The policy fixes the layer at test time")
    train = args.mode == "fit"
    items = inventory(args.catalog)
    cases = read_csv(
        args.cases or HERE / ("dev.csv" if train else "holdout.csv"),
        "expected request" if train else "expected request kind",
    )
    qs = [r["request"] for r in cases]
    keys = {request_key(q) for q in qs}
    labels = {r["expected"] for r in cases}
    if (
        len(keys) != len(qs)
        or not "-" in labels
        or len(labels) < 2
        or labels - {"-"} - {r["id"] for r in items}
    ):
        p.error(
            "Check for duplicate prompts, unknown IDs or missing positive/negative cases"
        )
    if not train:
        cfg = json.loads(Path(args.policy).read_text())
        if cfg["catalog"] != digest(items) or keys.intersection(cfg["reserved"]):
            p.error("Mismatched catalog or reused prompts")
    t = perf_counter()
    words, chars = [lexical(items, qs, flag) for flag in (False, True)]
    t1 = perf_counter()
    with from_pretrained(
        str(args.model), backend="hf", device="cpu", download=args.download
    ) as session:
        t2 = perf_counter()
        if train:
            result = fit(
                items,
                cases,
                words,
                chars,
                (
                    (i, semantic(session, items, qs, i))
                    for i in measured_layers(session, args.layers)
                ),
            )
            result["profile"] = session.profile
        else:
            check_model(session, cfg)
            sm = semantic(session, items, qs, cfg["layer"])
            result = test(items, cases, words, chars, sm, cfg)
    result["seconds"] = dict(
        lexical=t1 - t, model_setup=t2 - t1, model_and_scoring=perf_counter() - t2
    )
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
    print(
        json.dumps(
            (
                {k: v for k, v in result.items() if k != "reserved"}
                if train
                else {k: v.get("totals", v) for k, v in result.items()}
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, ImportError, RuntimeError) as exc:
        raise SystemExit(f"Evaluation stopped. {exc}")
