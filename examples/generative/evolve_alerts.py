"""Learn a synthetic two-action incident policy. Does not send messages or call services."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

from origami import Evolve, EvolveConfig
from cases import probes
from evolve_local import workload


def alerts(start, n, stress=False):
    rows = []
    for i in range(start, start + n):
        # Keep the context identical within each pair. Only severity changes.
        location = ["storage", "billing", "frontend", "mail"][i % 4]
        line = f"Alert {i} on {location}."
        if stress:
            line = [
                line,
                f"Monitor #{i} in the search cluster.",
                f"Background job {i} restarted.",
                f"Alert {i}. Previous severity: {['LOW','HIGH'][(i//4)%2]}.",
            ][i % 4]
        for flag, label in [("HIGH", "page now"), ("LOW", "log only")]:
            rows.append(
                dict(
                    prompt=f"{line}\nSeverity: {flag}\nAction:",
                    answer=" " + label,
                    pair=str(i),
                )
            )
    return rows


def verify(prompt, answer):
    # A trusted external policy that checks the proposed text. No execution.
    fields = [x for x in prompt.splitlines() if x.startswith("Severity: ")]
    if len(fields) != 1:
        return False
    severity = fields[0]
    if severity == "Severity: HIGH":
        return answer == "page now"
    return severity == "Severity: LOW" and answer == "log only"


def copies(start, n):
    rows = []
    for i in range(start, start + n):
        for j in range(2):
            value = str(2 * i + j)
            rows.append(
                dict(
                    prompt="Alert 21.\nTicket: 21\n" + f"Alert {value}.\nTicket:",
                    answer=" " + value,
                    pair=str(i),
                )
            )
    return rows


def setup():
    lesson = workload()
    reference = probes(0)["knowledge"]
    extra = [dict(row, pair="k" + str(i // 2)) for i, row in enumerate(reference)]
    extra.extend(dict(row, pair="t" + row["pair"]) for row in copies(11, 4))
    return dict(
        questions=[r["prompt"] for r in alerts(100, 24)],
        verify=verify,
        anchors=lesson["anchors"] + extra,
        calibration=alerts(300, 8),
        scaffold="".join(r["prompt"] + r["answer"] + "\n" for r in alerts(200, 4)),
        validation=dict(target=alerts(400, 12), ticket=copies(20, 6), **probes(1)),
    )


def transfer_panel():
    # Another shift. Use different IDs, new contexts and a location after the status.
    rows = alerts(800, 64)
    for row in rows:
        i = int(row["pair"])
        head, status, action = row["prompt"].splitlines()
        prefix = [
            f"Service {i} in Sydney.",
            f"Queue {i}. Last check: OK.",
            f"Page {i}. Last severity was {['HIGH','LOW'][i//4%2]}.",
            f"Outage {i} in Berlin.",
        ][i % 4]
        row["prompt"] = (
            f"{prefix}\n{status}\n" + ("Region: east.\n" if i % 4 == 3 else "") + action
        )
    return dict(target=rows, ticket=copies(100, 24), **probes(3))


def test_panel():
    return dict(target=alerts(500, 64, True), ticket=copies(50, 24), **probes(3))


def flatten(d):
    return [x for vs in d.values() for x in vs]


def run(args):
    started = perf_counter()
    panel = transfer_panel if args.lessons else test_panel
    if args.only and not args.lessons:
        raise ValueError("Use --lessons with --only")
    if args.check:
        report = json.loads((args.out / "report.json").read_text())
        if bool(report.get("lesson_pairs")) != args.lessons:
            raise ValueError("Match the --lessons flag to the training run")
        cfg = replace(EvolveConfig(**report["settings"]), seed=599)
        answers = json.loads((args.out / "private.json").read_text())
        prompts = [r["prompt"] for r in flatten(panel())]
        result = dict(accepted=report["accepted"])
        with Evolve(args.model, config=cfg, device=args.device) as model:
            if report["accepted"]:
                artifact = args.out / "alerts.safetensors"
                if model.mount(artifact) != report["identifier"]:
                    raise ValueError("Unexpected fold ID")
                result["bytes"] = artifact.stat().st_size
                for k, original in [("before", True), ("after", False)]:
                    pred = model.generate(prompts, original=original)
                    if flatten(answers[k]) != pred:
                        raise ValueError("Reload mismatch on " + k)
                result["reproduced"] = len(prompts)
            q = panel()["target"]
            scaffold = setup()["scaffold"]
            start = perf_counter()
            demo = model.generate([scaffold + r["prompt"] for r in q], original=True)
            hits = [a == r["answer"].strip() for a, r in zip(demo, q, strict=True)]
            result["demo"] = dict(
                correct=sum(hits),
                both=sum(a and b for a, b in zip(hits[::2], hits[1::2])),
                seconds=perf_counter() - start,
            )
            result["seconds"] = perf_counter() - started
        print(result)
        with (args.out / "check.json").open("x") as f:
            json.dump(result, f)
        return 0
    args.out.mkdir()
    cfg = EvolveConfig(
        tokens=6,
        lr=0.001,
        steps=24,
        seed=args.seed,
        scoped=True,
        policy=args.policy,
        refresh=not args.fixed,
        candidates=0 if args.only else 3,
    )
    with Evolve(args.model, config=cfg, device=args.device) as model:
        run = setup()
        if args.lessons:
            run["lessons"] = alerts(200, 4)
        result = model.fit(**run)
        for r in result["rounds"]:
            print(
                r["round"],
                r["search"],
                r["reasons"],
                r["candidate"]["target"]["correct"],
                flush=True,
            )
        result, base, final = model.audit(panel(), predictions=True)
        model.save_report(args.out / "report.json")
        print(result["audit"], result["reasons"], flush=True)
        if args.save_answers:
            with (args.out / "private.json").open("x") as f:
                json.dump(dict(before=base, after=final), f)
        if result["accepted"]:
            print(model.export(args.out / "alerts.safetensors"))
            return 0
        return 2


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--policy", default="invariant", choices=["invariant", "replay"])
    p.add_argument(
        "--lessons",
        action="store_true",
        help="Train on verified demo pairs and use the separate transfer panel",
    )
    p.add_argument(
        "--only",
        action="store_true",
        help="Supervised paired lessons without self-search",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--fixed", action="store_true", help="Freeze the original geometric reference"
    )
    p.add_argument(
        "--save-answers",
        action="store_true",
        help="Save local private completions for the reload check",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Run a separate reload and prompting check on a finished run with saved answers",
    )
    raise SystemExit(run(p.parse_args()))
