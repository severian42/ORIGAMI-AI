"""Deterministic counterfactual worlds. No model input contains a key or solution."""

from pathlib import Path
from itertools import combinations
from collections import Counter
import argparse, hashlib, json, random, re

TASKS = ("turns", "roles", "records", "keys")
SPLITS = {"teach": 64, "dev": 32, "verify": 96, "protect": 32, "test": 128}
NAMES = "Amy Alice Adam Ben Carl David Eli Eva Finn Gary Grace Hank Henry Jack Jane John Joe Julia Kate Leo Lily Lucy Mark Mary Max Mike Paul Peter Ray Rose Ryan Sam Sara Tom Tony Will".split()
FRESH = "Anna Bob Chris Dan Emma Eric Frank Helen James Jill Kim Linda Lisa Matt Nick Nina Owen Rob Sue Zoe".split()
VERBS = "called helped hired invited thanked warned followed visited".split()
PLACES = "station library theater market park office airport museum".split()
COLORS = "red blue black white yellow green".split()


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def write(f, x):
    with f.open("x") as stream:
        json.dump(x, stream, sort_keys=True, allow_nan=False)


def read(f):
    return json.loads(f.read_text())


def travel(s):
    facing = 0
    x = 0
    for c in s:
        if c == "F":
            x += (0, 1, 0, -1)[facing]
        else:
            facing = (facing + (1 if c == "R" else -1)) % 4
    return x


def grams(s, n):
    return Counter(tuple(s[j : j + n]) for j in range(len(s) + 1 - n))


def turns(rng, n, used):
    # Interchange closed walks at a repeated bigram. Preserve every command trigram.
    for _ in range(100000):
        tag = "".join(rng.choices("LRF", k=2))
        k = rng.randrange(n - 5)
        first = "".join(rng.choices("LRFF", k=k))
        rest = "".join(rng.choices("LRFF", k=n - 6 - k))
        a, b = tag + first + tag + rest + tag, tag + rest + tag + first + tag
        signature = tuple(sorted(grams(a, 3).items())), tag
        if signature in used or travel(a) * travel(b) >= 0:
            continue
        if any(grams(a, z) != grams(b, z) for z in (1, 2, 3)):
            raise AssertionError()
        used.add(signature)
        return dict(paths=[a, b])
    raise ValueError("Exhausted orbit pool")


def render(task, w, j, q, f):
    if task == "turns":
        cmds = [dict(L="left", R="right", F="forward")[c] for c in w["paths"][j]]
        direction = ["east", "west"][q]
        z = [" ".join(cmds), " then ".join(cmds), " / ".join(cmds), " , ".join(cmds)][f]
        x = (
            [
                "Route from here facing north: ",
                "Start facing north. Instructions: ",
                "Point north. Travel log: ",
                "From the origin, face north and execute: ",
            ][f]
            + z
            + "."
        )
        question = [
            f"Did you finish {direction} of the start?",
            f"Are you now {direction} of the origin?",
            f"Is the endpoint {direction} of your starting point?",
            f"Is your final position {direction} of the starting location?",
        ][f]
        y = travel(w["paths"][j]) * (1 - 2 * q) > 0
    else:
        a, b = w["names"]
        person = w["names"][q]
        if task == "roles":
            actor, patient = (a, b) if j == 0 else (b, a)
            v = w["verb"]
            place = w["place"]
            x = [
                f"At the {place}, {actor} {v} {patient}.",
                f"Yesterday {actor} {v} {patient} at the {place}.",
                f"According to the report, {actor} {v} {patient} near the {place}.",
                f"Notes from the {place} confirm that {actor} {v} {patient} yesterday.",
            ][f]
            question = [
                f"Was {person} {v}?",
                f"Did the other person act on {person}?",
                f"Was {person} the one who was {v}?",
                f"Is it true that someone {v} {person}?",
            ][f]
            y = person == patient
        if task == "records":
            state = {}
            log = []
            for k in w["order"]:
                name = w["names"][k]
                status = ("closed", "open")[(k ^ j ^ int(name in state))]
                state[name] = status
                log.append(
                    [
                        f"For {name} the status is {status}.",
                        f"Case for {name} was marked {status}.",
                        f"File for {name} is now {status}.",
                        f"Update for {name} sets status to {status}.",
                    ][f]
                )
            x = ["History: ", "Events: ", "Change log: ", "Earliest to latest: "][
                f
            ] + " ".join(log)
            question = [
                f"Is the case for {person} open now?",
                f"Is the latest status for {person} open?",
                f"Is the file for {person} still open?",
                f"After all updates, is the case for {person} open?",
            ][f]
            y = state[person] == "open"
        if task == "keys":
            colors = w["colors"]
            facts = []
            for k in w["owners"]:
                name = w["names"][k]
                color = colors[k]
                facts.append(
                    [
                        f"Now {name} holds the {color} key.",
                        f"Give {name} the {color} key.",
                        f"Today {name} received the {color} key.",
                        f"The key issued to {name} is {color}.",
                    ][f]
                )
            for k in w["doors"]:
                color = colors[k]
                side = ("east", "west")[k ^ j]
                facts.append(
                    [
                        f"The {color} key opens the {side} door.",
                        f"The {color} key fits the {side} lock.",
                        f"Use the {color} key for the {side} door.",
                        f"Only the {color} key unlocks the {side} entrance.",
                    ][f]
                )
            x = " ".join(facts)
            question = [
                f"Can {person} open the east door?",
                f"Can {person} unlock the east lock?",
                f"Does {person} have access to the east door?",
                f"Does the key held by {person} unlock the east entrance?",
            ][f]
            y = w["names"][j] == person
    return x + "\n" + question + [" Answer:", " Yes or no:", " Response:", " Reply:"][
        f
    ], int(y)


def build(root):
    root.mkdir(exist_ok=False)
    for task in TASKS:
        path = root / task
        path.mkdir()
        rng = random.Random(3801 + TASKS.index(task))
        pairs = list(combinations(NAMES, 2))
        later = list(combinations(FRESH, 2))
        rng.shuffle(pairs)
        rng.shuffle(later)
        seen = set()
        for split, num in SPLITS.items():
            rows = []
            truth = []
            worlds = []
            for i in range(num):
                if task == "turns":
                    w = turns(
                        rng,
                        dict(teach=13, dev=14, verify=16, protect=14, test=18)[split],
                        seen,
                    )
                else:
                    names = rng.sample((later if split == "test" else pairs).pop(), 2)
                    w = dict(names=names)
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
                group = split + str(i)
                j = rng.randrange(2)
                worlds.append([group, w, j])
                for q in (0, 1):
                    k = group + "-" + str(q)
                    row = dict(id=k, group=group)
                    for field, f in dict(
                        teach=[("x", 0), ("alt", 1)],
                        dev=[("x", 0), ("alt", 1)],
                        protect=[("x", 0)],
                        verify=[("x", 2)],
                        test=[("x", 3)],
                    )[split]:
                        left, y = render(task, w, j, q, f)
                        right, r = render(task, w, 1 - j, q, f)
                        if (
                            left == right
                            or r == y
                            or Counter(left.split()) != Counter(right.split())
                        ):
                            # Count words and punctuation separately when a name borders a period.
                            if (
                                left == right
                                or r == y
                                or Counter(re.findall(r"\w+|[^\w\s]", left))
                                != Counter(re.findall(r"\w+|[^\w\s]", right))
                            ):
                                raise ValueError("Counterfactual mismatch")
                        row[field] = [left, right]
                    rows.append(row)
                    truth.append([k, y])
            if len(
                {s for r in rows for k in ("x", "alt") for s in r.get(k, [])}
            ) != sum(len(r.get(k, [])) for r in rows for k in ("x", "alt")):
                raise ValueError("Duplicate source")
            write(path / (split + ".json"), rows)
            write(path / (split + ".truth"), truth)
            write(path / (split + ".worlds"), worlds)
    write(
        root / "manifest.json",
        {str(f.relative_to(root)): sha(f) for f in root.glob("*/*")},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
