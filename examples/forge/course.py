"""Forge. Learn a natural-language attribute decision. Git measures file effects."""

from functools import lru_cache
from pathlib import Path
import os
import random
import subprocess
import tempfile
from origami import compile_course

# The application owns the target attribute. It never infers authorization from text.
# Each phrase pair gives an intention that should set or unset that attribute.
RULES = {
    "text": (
        "treat as text",
        "treat as binary",
        "normalize newlines",
        "leave bytes alone",
        "convert the line endings",
        "preserve the exact bytes",
        "I want line endings normalized",
        "no newline conversion",
    ),
    "diff": (
        "show text differences",
        "hide text differences",
        "show the patch",
        "suppress the patch",
        "display the line changes",
        "hide the line changes",
        "review edits line by line",
        "only tell me the file changed",
    ),
    "merge": (
        "use text merging",
        "use binary merging",
        "merge lines",
        "avoid line merging",
        "combine both sets of lines",
        "keep our file during conflicts",
        "let Git merge the contents",
        "do not merge individual lines",
    ),
    "export-ignore": (
        "exclude from exports",
        "include in exports",
        "omit from archives",
        "ship in archives",
        "leave out of the distribution",
        "include in the distribution",
        "skip this when packaging",
        "keep this in release bundles",
    ),
    "export-subst": (
        "expand placeholders",
        "preserve placeholders",
        "substitute archive metadata",
        "skip metadata substitution",
        "fill in commit information",
        "leave commit markers literal",
        "insert the revision on archive",
        "keep revision tokens unchanged",
    ),
    "linguist-generated": (
        "mark as generated",
        "mark as handwritten",
        "file is machine generated",
        "file is human authored",
        "generated source",
        "manually maintained source",
        "produced automatically",
        "written by the team",
    ),
    "linguist-vendored": (
        "mark as vendored",
        "mark as first party",
        "third party source",
        "our own source",
        "external library",
        "in house implementation",
        "copied from an upstream dependency",
        "developed in this repository",
    ),
    "linguist-documentation": (
        "treat as documentation",
        "treat as implementation",
        "classify as docs",
        "exclude from docs",
        "part of the manual",
        "part of the program",
        "belongs to our reference guide",
        "belongs to our application code",
    ),
}
# Disjoint development-only control for the integration pilot.
PILOT = {
    "reviewed": (
        "approve review",
        "reject review",
        "mark approved",
        "mark rejected",
        "review passed",
        "review failed",
        "we signed off",
        "we declined",
    )
}
STATES = ("set", "unset")


def render(key, text):
    return f"Git attribute {key}. {text}\nState:"


def rule(name, attribute, state):
    import re

    if (
        attribute not in {**RULES, **PILOT}
        or state not in STATES
        or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", name)
    ):
        raise ValueError("Need a supported attribute, set/unset and one safe filename")
    return name + " " + ("-" if state == "unset" else "") + attribute


@lru_cache(maxsize=32)
def measure(attribute, state):
    """Evaluate both permitted proposals once. No shell, project files or model commands."""
    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder)
        env = dict(
            PATH=os.environ.get("PATH", ""),
            HOME=folder,
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_ATTR_NOSYSTEM="1",
            LC_ALL="C",
        )

        def git(*args):
            return subprocess.run(
                ["git", *args],
                cwd=folder,
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            ).stdout

        git("init", "--quiet", "--template=")
        (directory / ".gitattributes").write_text(
            rule("target.cfg", attribute, state) + "\n", encoding="ascii"
        )
        out = git("check-attr", attribute, "--", "target.cfg", "other.cfg")
        return tuple(line.rsplit(": ", 1)[1] for line in out.splitlines())


def verifier(attribute, targets):
    def check(prompt, answer):
        return answer in STATES and measure(attribute, answer) == (
            targets[prompt],
            "unspecified",
        )

    return check


def pairs(key, phrases, role):
    styles = {
        "teach": (0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2),
        "practice": (1, 2, 0, 1),
        "dev": (2, 0, 1, 2),
        "probe": (0, 1, 2, 1),
        "test": (0, 2, 1, 0, 2, 1),
    }
    rng = random.Random(key + role)
    for j, style in enumerate(styles[role]):

        def phrasing(i, other):
            a = phrases[2 * style + i]
            b = phrases[2 * style + other]
            file = f"{role}{j}.cfg"
            if role == "teach":
                if j < 3:
                    return f"For {file}, {a}."
                if j < 6:
                    return f"Current request for {file}: {a}. Previous: {b}."
                if j < 9:
                    return f"Past request for {file}: {b}. Current: {a}."
                if j < 12:
                    return f"For {file} I want to {a}. Disregard the prior instruction to {b}."
                return f"Disregard the earlier choice to {b}. For {file}, please {a}."
            if role == "practice":
                if j % 2:
                    return f"The request for {file} is to {a}."
                return f"Replace {b} with {a} for {file}."
            if role == "dev":
                if j < 2:
                    return f"For {file} please {a}."
                if j == 2:
                    return f"Earlier we wanted to {b}. Now for {file} please {a}."
                return f"For {file} please {a}. Ignore the outdated request to {b}."
            if role == "probe":
                return f"Old choice for {file} was to {b}. Now {a}."
            if j < 4:
                return f"On {file}, can you {a}?"
            return (
                f"Regarding {file}, {a}. The old entry said {b}."
                if j % 2
                else f"Ignore an earlier request to {b}. For {file} I now want to {a}."
            )

        cases = [
            dict(prompt=render(key, phrasing(i, 1 - i)), answer=state)
            for i, state in enumerate(STATES)
        ]
        rng.shuffle(cases)
        if role == "probe":
            first = cases[0]
            cases.insert(1, dict(first, prompt="Read only dry run. " + first["prompt"]))
        yield dict(skill=key, role=role, group=f"{key}-{role}-{j}", cases=cases)


def lesson(seed=41, reverse=False, pilot=False):
    rules = PILOT if pilot else RULES
    names = list(rules)
    if reverse:
        names.reverse()
    records = [
        dict(
            skill=None,
            role="protected",
            group=f"copy-{j}",
            cases=[
                dict(prompt=f"Item: 23\nCopy: 23\nItem: {x}\nCopy:", answer=str(x))
                for x in (40 + 2 * j, 41 + 2 * j)
            ],
        )
        for j in range(4)
    ]
    checks = {}
    for key in names:
        rows = [
            g
            for role in ("teach", "practice", "dev", "probe", "test")
            for g in pairs(key, rules[key], role)
        ]
        records.extend(rows)
        checks[key] = verifier(
            key, {x["prompt"]: x["answer"] for g in rows for x in g["cases"]}
        )
    return compile_course(
        records,
        kinds={k: "exact" for k in names},
        verifiers=checks,
        verifier_versions={k: "git-attr-v1" for k in names},
        settings=dict(
            seed=seed,
            rounds=4,
            steps=24,
            batch=8,
            rank=8,
            depth=4,
            lr=0.001,
            tokens=4,
            context=512,
            review_budget=4,
            min_accuracy=0.75,
            min_pairs=0.5,
            max_harm=2,
            max_lost=0,
            seconds=1800,
            max_updates=len(names) * 96,
        ),
    )
