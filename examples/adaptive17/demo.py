"""Fit a local receiver router and audit it on independently labeled examples."""

import argparse, json, sys
from pathlib import Path
from time import monotonic
from origami import AdaptiveVerifier


def example():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify16"))
    from study_data import challenge, calibration

    fit = []
    guard = []
    audit = []
    seen = {}
    for u in challenge():
        if u["task"] != "simple":
            continue
        i = u["family"]
        index = seen.get(i, 0)
        seen[i] = index + 1
        if index in (0, 1, 4, 5):
            (fit if i < 18 else guard).append(
                dict(group="dev" + str(i), prompt=u["prompt"], answer=u["answer"])
            )
    for r in calibration():
        if r["task"] == "position" or r["case"].startswith("dev1"):
            continue
        case = "audit" + str(r["family"])
        if not any(t["group"] == case for t in audit):
            audit.append(dict(group=case, prompt=r["prompt"], answer=r["answer"]))
    return fit, guard, audit


def read_file(path):
    if path.stat().st_size > 10 * 2**20:
        raise ValueError("Keep each split under 10 MiB")
    return [
        json.loads(s)
        for s in path.read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]


def inspect(model, tests):
    if not 1 <= len(tests) <= 4096:
        raise ValueError("Use 1 to 4096 untouched audit examples")
    first = monotonic()
    report = dict(
        n=len(tests),
        valid=0,
        format_fallbacks=0,
        correct=0,
        wrong=0,
        flagged=0,
        false_flags=0,
        repairs=0,
        damage=0,
        rejected=0,
        probe_tokens=0,
    )
    seen = set()
    for t in tests:
        p = t["prompt"]
        gold = t["answer"]
        from origami.evolve.correction import parse_record

        rec = parse_record(p)
        if not rec or gold not in rec[0] or p in seen:
            raise ValueError("Invalid or repeated audit question")
        if monotonic() - first >= 1800:
            raise TimeoutError("Audit time limit")
        seen.add(p)
        result = model.answer(p, apply=True)
        old = result["base"]
        report["format_fallbacks"] += result["format_repaired"]
        new = result["answer"]
        valid = old in rec[0]
        flagged = result["proposed"] is not None
        report["valid"] += valid
        report["correct"] += gold == old
        report["wrong"] += valid and old != gold
        report["flagged"] += flagged
        report["false_flags"] += flagged and old == gold
        report["repairs"] += old != gold and new == gold
        report["damage"] += old == gold and new != gold
        report["rejected"] += result["reason"] == "decoder_rejected"
        report["probe_tokens"] += result["probe_tokens"]
        print(
            json.dumps(
                dict(
                    group=t["group"],
                    native=result["native"],
                    base=old,
                    answer=new,
                    gold=gold,
                    proposed=result["proposed"],
                    channel=result["channel"],
                    reason=result["reason"],
                    score=result.get("score"),
                ),
                ensure_ascii=False,
            )
        )
    report["seconds"] = round(monotonic() - first, 3)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument(
        "--restrict-invalid",
        action="store_true",
        help="Keep valid codes and compare to a visible-logit fallback for invalids",
    )
    ap.add_argument(
        "policy",
        type=Path,
        help="New private policy file. It contains no model weights.",
    )
    ap.add_argument(
        "--splits",
        nargs=3,
        type=Path,
        metavar=("FIT", "GUARD", "AUDIT"),
        help="Three disjoint JSONL files",
    )
    args = ap.parse_args()
    fit, guard, audit = map(read_file, args.splits) if args.splits else example()
    groups = {r["group"] for r in fit + guard}
    if groups & {r["group"] for r in audit}:
        raise ValueError("Overlapping audit groups")
    with AdaptiveVerifier(args.model, restrict_invalid=args.restrict_invalid) as v:
        print(json.dumps(v.calibrate(fit, guard, save_to=args.policy)))
    # Reload as in a second process, then audit the actual decoder. No auto-deploy.
    with AdaptiveVerifier(
        args.model, policy=args.policy, restrict_invalid=args.restrict_invalid
    ) as v:
        print(json.dumps(inspect(v, audit)))


if __name__ == "__main__":
    main()
