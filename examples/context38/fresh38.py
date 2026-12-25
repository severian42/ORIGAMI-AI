"""New order-by-question study. Only teaching and development data are shared."""

import random, shutil, argparse
from pathlib import Path
from itertools import combinations
from data38 import (
    read,
    write,
    sha,
    TASKS,
    SPLITS,
    NAMES,
    FRESH,
    VERBS,
    PLACES,
    COLORS,
    render,
    turns,
    grams,
)

PEOPLE = "Alex Andrew Beth Brian Clara Colin Daniel Emma Edgar Ella Felix Fred Gina Harry Hugo Ian James Jenny Jordan Joseph Josh Julie Kim Laura Leo Logan Louis Maria Mason Maya Mia Noah Oscar Pam Rachel Rick Robin Rosa Ruby Scott Sean Sofia Stan Steve Ted Tina Victor Wendy Zoe".split()
PEOPLE = [v for v in PEOPLE if v not in NAMES + FRESH]


def fresh_prompt(t, w, j, q, fmt):
    _, label = render(t, w, j, q, 0)
    if fmt == "protect":
        return render(t, w, j, q, 0)
    verify = fmt == "verify"
    if t == "turns":
        commands = [dict(F="forward", L="left", R="right")[k] for k in w["paths"][j]]
        direction = ["east", "west"][q]
        prefix = (
            "Face north at the origin. Steps: "
            if verify
            else "You start facing north. Instructions: "
        )
        body = prefix + (" ; " if verify else " followed by ").join(commands) + "."
        query = (
            f"Did the walk end {direction} of the origin?"
            if verify
            else f"Are you {direction} of where you began?"
        )
    else:
        a, b = w["names"][:: 1 - 2 * j]
        person = w["names"][q]
        if t == "roles":
            verb, place = w["verb"], w["place"]
            body = (
                f"Outside the {place}, {a} {verb} {b}."
                if verify
                else f"A witness says {a} {verb} {b} inside the {place}."
            )
            query = (
                f"Was {person} {verb} by someone?"
                if verify
                else f"Is {person} the person who was {verb}?"
            )
        if t == "records":
            entries = []
            changes = set()
            for k in w["order"]:
                name = w["names"][k]
                v = ("closed", "open")[k ^ j ^ (k in changes)]
                changes.add(k)
                entries.append(
                    f"Record for {name} is {v}."
                    if verify
                    else f"Set the account of {name} to {v}."
                )
            body = (
                "From oldest to newest: " if verify else "Apply in sequence: "
            ) + " ".join(entries)
            query = (
                f"Is the entry for {person} open?"
                if verify
                else f"Is the account of {person} now open?"
            )
        if t == "keys":
            entries = []
            for k in w["owners"]:
                owner, c = w["names"][k], w["colors"][k]
                entries.append(
                    f"Officer {owner} has the {c} key."
                    if verify
                    else f"Today {owner} picked up the {c} key."
                )
            for k in w["doors"]:
                c, side = w["colors"][k], ("east", "west")[k ^ j]
                entries.append(
                    f"The {c} key is for the {side} door."
                    if verify
                    else f"A {c} key opens the {side} gate."
                )
            body = " ".join(entries)
            query = (
                f"Can {person} enter through the east door?"
                if verify
                else f"Can {person} use that key to open the east gate?"
            )
    return (
        body + "\n" + query + (" Yes or no?" if verify else " Answer yes or no:"),
        label,
    )


def build(old, root):
    for task in TASKS:
        folder = root / task
        folder.mkdir(parents=True, exist_ok=False)
        for s in ("teach", "dev"):
            for ext in (".truth", ".worlds", ".json"):
                shutil.copyfile(old / task / (s + ext), folder / (s + ext))
        rng = random.Random(3911 + TASKS.index(task))
        pairs = list(combinations(PEOPLE, 2))
        rng.shuffle(pairs)
        used = set()
        if task == "turns":
            for f in (old / task).glob("*.worlds"):
                for _, w, _ in read(f):
                    a = w["paths"][0]
                    used.add((tuple(sorted(grams(a, 3).items())), a[:2]))
        for s in ("verify", "protect", "test"):
            worlds = []
            rows = []
            truth = []
            for i in range(SPLITS[s]):
                if task == "turns":
                    w = turns(rng, dict(verify=15, protect=14, test=17)[s], used)
                else:
                    w = dict(names=rng.sample(pairs.pop(), 2))
                    if task == "roles":
                        w.update(verb=rng.choice(VERBS), place=rng.choice(PLACES))
                    if task == "records":
                        w.update(order=rng.sample([0, 0, 1, 1], 4))
                    if task == "keys":
                        w.update(
                            colors=rng.sample(COLORS, 2),
                            owners=rng.sample([0, 1], 2),
                            doors=rng.sample([0, 1], 2),
                        )
                group = "second-" + s + str(i)
                j = rng.randrange(2)
                worlds.append((group, w, j))
                for q in (0, 1):
                    a, y = fresh_prompt(task, w, j, q, s)
                    b, rev = fresh_prompt(task, w, 1 - j, q, s)
                    if y == rev:
                        raise ValueError("Broken reversal")
                    key = group + "-" + str(q)
                    rows.append(dict(id=key, group=group, x=[a, b]))
                    truth.append((key, y))
            write(folder / (s + ".json"), rows)
            write(folder / (s + ".truth"), truth)
            write(folder / (s + ".worlds"), worlds)
    write(
        root / "manifest.json",
        {str(f.relative_to(root)): sha(f) for f in root.glob("*/*")},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    build(args.old, args.root)
