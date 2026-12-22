"""Discover correct orders through local verification and distill them into a portable fold."""

from pathlib import Path
import argparse, json
from origami import Evolve, EvolveConfig
from cases import inventory, probes
from invariant_cases import challenge, code

# These illustrative demonstrations never contain a self-play or test question.
DEMO = "".join(r["prompt"] + r["answer"] + "\n" for r in inventory(2)[:8])


def workload():
    questions = inventory(0)[:48]
    expected = {r["prompt"]: r["answer"].strip() for r in questions}

    def verify(prompt, response):
        return response == expected[prompt]

    anchors = []
    for i in range(6):
        for j in [0, 1]:
            anchors.append(
                dict(
                    prompt=f"Add.\n1 + 2 = 3\n{i+2} + {j+3} =",
                    answer=f" {i+j+5}",
                    pair=f"a{i}",
                )
            )
    for i, x in enumerate(["value", "number", "n", "key", "item", "base"]):
        for cube in [False, True]:
            anchors.append(dict(code(x, cube, False), pair=f"c{i}"))
    val = dict(target=inventory(1), **probes(1))
    return dict(
        questions=list(expected),
        validation=val,
        anchors=anchors,
        verify=verify,
        scaffold=DEMO,
        calibration=inventory(2)[8:],
    )


def final():
    tests = dict(target=inventory(3), **probes(3))
    for key, extra in challenge().items():
        tests[key] += extra
    return tests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--policy", choices=["invariant", "replay"], default="invariant")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--pilot", action="store_true", help="Development only, skip audit and export"
    )
    p.add_argument(
        "--save-answers",
        action="store_true",
        help="Also save private test completions, without prompts",
    )
    p.add_argument(
        "--fixed-reference",
        action="store_true",
        help="Reproduce the initial inventory trial with fixed calibration and original switch",
    )
    p.add_argument("--data", type=Path, help="Optional local JSON workflow")
    args = p.parse_args()
    config = dict(tokens=10, lr=0.001, rounds=3, steps=24, scoped=True)
    if args.data:
        data = json.loads(args.data.read_text())
        config = data.get("settings", {})
        answers = {r["prompt"]: r["answer"].strip() for r in data["discover"]}
        for item in data.get("lessons", []):
            answers[item["prompt"]] = item["answer"].strip()
        run = dict(
            lessons=data.get("lessons"),
            questions=[r["prompt"] for r in data["discover"]],
            verify=lambda q, x: answers[q] == x,
            scaffold=data.get("scaffold", ""),
            anchors=data["anchors"],
            calibration=data.get("calibration"),
            validation=data["validation"],
        )
    else:
        run = workload()
    if args.fixed_reference:
        config.update(refresh=False, support=0)
    cfg = EvolveConfig(**dict(config, policy=args.policy, seed=args.seed))
    args.out.mkdir()
    with Evolve(args.model, config=cfg, device=args.device) as model:
        result = model.fit(**run)
        for step in result["rounds"]:
            print(
                "Round",
                step["round"],
                step["search"],
                step["candidate"]["target"]["correct"],
                step["reasons"],
                flush=True,
            )
        if args.pilot:
            model.save_report(args.out / "pilot.json")
            return 0
        result, base, after = model.audit(
            data["test"] if args.data else final(), predictions=True
        )
        if args.save_answers:
            with (args.out / "private-answers.json").open("x") as f:
                json.dump(dict(before=base, after=after), f)
        model.save_report(args.out / "report.json")
        print(result["audit"], result["reasons"], flush=True)
        if result["accepted"]:
            print(model.export(args.out / "orders.safetensors"))
            return 0
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
