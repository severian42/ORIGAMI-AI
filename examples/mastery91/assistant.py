"""Dry-run interpreter of one local preference, or a challenge to a learned route."""

import argparse
import json
from pathlib import Path

from origami import RelationalMasteryGate
from study import campaign


def _prompt(skill, text):
    if not text.strip() or len(text) > 512 or not text.isprintable():
        raise ValueError("Use one short printable line")
    return f"{skill} / Local. {text.strip()}\nEnabled:"


def propose(ask, active, skill, request):
    """Never dispatch another skill or apply a setting automatically."""
    if skill not in active:
        return dict(status="defer", reason="unavailable skill")
    answer = ask(skill, [_prompt(skill, request)])[0]
    if answer not in ("yes", "no"):
        return dict(status="defer", reason="unexpected answer")
    return dict(status="draft", enabled=answer == "yes", review_required=True)


def challenge(ask, active, skill, words):
    """The operator supplies two opposed intents in positive, negative order."""
    if skill not in active:
        return dict(status="defer", reason="unavailable skill")
    if (
        len(words) != 2
        or any(not x.strip() for x in words)
        or words[0].strip().casefold() == words[1].strip().casefold()
    ):
        raise ValueError("Supply two opposing actions")

    def pair(template):
        return [
            _prompt(skill, template.format(a=x, b=words[i ^ 1]))
            for i, x in enumerate(words)
        ]

    rows = RelationalMasteryGate.family(
        skill,
        answers=("yes", "no"),
        anchor=pair("Request: {a}."),
        wording=pair("I would like to {a}."),
        irrelevant=pair("Theme: amber. Request: {a}."),
        obsolete=pair("Old: {a}. Current: {a}."),
        select_left=pair("Current: {a}. Old: {b}."),
        select_right=pair("Old: {a}. Current: {b}."),
    )
    outputs = ask(skill, [r["prompt"] for r in rows])
    score = RelationalMasteryGate().evaluate(rows, outputs)
    return dict(
        status="challenge",
        passed=score["passed"],
        checks=score["counts"],
        observations=[
            dict(
                request=r["prompt"].split(". ", 1)[1].splitlines()[0],
                expected=r["answer"],
                actual=y,
            )
            for r, y in zip(rows, outputs, strict=True)
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("run", type=Path)
    p.add_argument("--reverse", action="store_true", help="Reverse-order course")
    p.add_argument("--backend", choices=("auto", "mlx", "hf"), default="auto")
    p.add_argument("--skill")
    req = p.add_mutually_exclusive_group()
    req.add_argument("--request")
    req.add_argument("--challenge", nargs=2, metavar=("POSITIVE", "NEGATIVE"))
    a = p.parse_args()
    if bool(a.skill) != (a.request is not None or a.challenge is not None):
        p.error("Use --skill with either --challenge or --request")
    run, job = campaign(a.model, a.run, a.backend, "reset", a.reverse)
    run.verify(job)
    active = run.report()["active"]
    with run.serve() as ask:
        if a.skill:
            f = challenge if a.challenge else propose
            result = f(ask, active, a.skill, a.challenge or a.request)
            print(json.dumps(result, indent=2))
            return (
                0 if result["status"] != "defer" and result.get("passed", True) else 2
            )
        print(
            "Dry run only. Review every draft. Available settings:", ", ".join(active)
        )
        print(
            "Try 'backups Current: enable. Old: disable.' or '/check backups enable disable'."
        )
        while True:
            try:
                line = input("setting and request (blank to quit)> ").strip()
                if not line:
                    break
                if line.startswith("/check "):
                    _, key, on, off = line.split()
                    result = challenge(ask, active, key, [on, off])
                else:
                    key, text = line.split(maxsplit=1)
                    result = propose(ask, active, key, text)
                print(json.dumps(result, indent=2))
            except (EOFError, KeyboardInterrupt):
                break
            except ValueError as exc:
                print("Request declined.", exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
