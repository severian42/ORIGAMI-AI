"""Synthetic paired lessons and local benchmark adapters. No network access."""

from __future__ import annotations
from pathlib import Path
import random

NAMES = ("dispatch", "sentiment", "revision", "python", "duplicate", "handoff")
LETTERS = "ABCDEFGH"


def record(text, answer):
    return {"prompt": text, "answer": answer}


def synthetic(skill, i, style, rng):
    a, b = rng.sample(LETTERS, 2)
    x, y = rng.sample(range(10, 98), 2)
    x, y = sorted((x, y))
    gid = rng.randrange(3000, 9900)
    rows = []

    def emit(question, answer):
        rows.append(record(f"Case {gid}. " + question + "\nReply:", answer))

    if skill == "dispatch":
        for positive in [True, False]:
            verb = ("reserve", "cancel") if positive else ("cancel", "reserve")
            cmd = "book" if positive else "drop"
            q = [
                f"For client {a}, {verb[0]} a pickup.",
                f"Please {verb[0]} the pickup for {a}.",
                f"Client {a} requests a pickup {'reservation' if positive else 'cancellation'}.",
                f"Pickup desk: {verb[0]} for {a}, do not {verb[1]}.",
                f"The pickup for {a} should be {'scheduled' if positive else 'cancelled'}.",
            ]
            emit(q[style], cmd + " " + a)
    elif skill == "revision":
        action, cmd = rng.choice([("reserve", "book"), ("cancel", "drop")])
        for l, r in [(a, b), (b, a)]:
            q = [
                f"Originally {l}. Correction: {action} pickup for {r}.",
                f"{action.title()} for {l}. Change customer to {r}.",
                f"Final client {r}, not {l}. Please {action} the pickup.",
                f"Revised pickup for {r} replaces {l}. Request: {action}.",
                f"Replace client {l} with {r} and {action} the pickup.",
            ]
            emit(q[style], cmd + " " + r)
    elif skill == "python":
        op = rng.choice(["<", ">"])
        for l, r in [(x, y), (y, x)]:
            test = l < r if op == "<" else l > r
            q = [
                f"Python output? print('{a}' if {l} {op} {r} else '{b}')",
                f"Run Python: u={l}; v={r}; print('{a}' if u {op} v else '{b}')",
                f"Python: ok = ({l} {op} {r}); print('{a}' if ok else '{b}')",
                f"Output only: value = '{a}' if {l} {op} {r} else '{b}'; print(value)",
                f"What does this print? i,j={l},{r}; print('{a}' if i {op} j else '{b}')",
            ]
            emit(q[style], a if test else b)
    elif skill == "handoff":
        for l, r in [(a, b), (b, a)]:
            q = [
                f"Transfer pickup from {l} to {r}.",
                f"Cancel {l}'s pickup and reserve for {r}.",
                f"New client: {r}. Previous client: {l}. Transfer pickup.",
                f"{r} replaces {l} on this pickup. Make both changes.",
                f"Reassign the pickup held by {l} to {r}.",
            ]
            emit(q[style], f"drop {l};book {r}")
    else:
        raise ValueError(skill)
    rng.shuffle(rows)
    return rows


def data_file(root, which, split):
    import pyarrow.parquet as pq

    path = Path(root) / f"{which}-{split}.parquet"
    return pq.read_table(path).to_pylist()


def curriculum(root, seed=20261, pilot=False, test=False):
    # Independent forms. No repeated source record within a real dataset.
    out = []
    for i, name in enumerate(NAMES):
        rng = random.Random(seed + 100 * i + int(pilot) * 99)
        part = {"test": 16} if test else {"teach": 24, "dev": 8}
        cat = {"sentiment": "sst2", "duplicate": "mrpc"}.get(name)
        if cat:
            file = data_file(root, cat, "validation" if test else "train")
            random.Random(seed + i).shuffle(file)
            bins = [[], []]
            seen = set()
            for row in file:
                t = row.get("sentence") or (row["sentence1"] + " / " + row["sentence2"])
                if len(t) > 320 or len(t) < 25 or t.casefold().strip() in seen:
                    continue
                seen.add(t.casefold().strip())
                bins[row["label"]].append(row)
                if min(map(len, bins)) >= 100:
                    break
            if pilot:
                bins = [b[:32] for b in bins]
            else:
                bins = [b[32:] for b in bins]
        skill = dict(name=name)
        for role, n in part.items():
            rows = []
            for k in range(n):
                style = (
                    [0, 1, 2] if role == "teach" else [0, 3] if role == "dev" else [4]
                )[k % (3 if role == "teach" else 2 if role == "dev" else 1)]
                if not cat:
                    pair = synthetic(name, k, style, rng)
                else:
                    pair = []
                    for label in (0, 1):
                        r = bins[label].pop()
                        if cat == "sst2":
                            head = [
                                "Review sentiment",
                                "Classify the review",
                                "Movie review",
                                "Review tone",
                                "Audience feedback",
                            ][style]
                            q = (
                                head
                                + ": "
                                + r["sentence"].strip()
                                + "\nSentiment (positive or negative):"
                            )
                            y = ["negative", "positive"][label]
                        else:
                            head = [
                                "Compare",
                                "Compare meaning",
                                "Paraphrase test",
                                "Check equivalence",
                                "Sentence comparison",
                            ][style]
                            q = (
                                head
                                + ": "
                                + r["sentence1"].strip()
                                + "\n"
                                + r["sentence2"].strip()
                                + "\nMeaning (same or different):"
                            )
                            y = ["different", "same"][label]
                        pair.append(record(q, y))
                    rng.shuffle(pair)
                rows.extend(pair)
            skill[role] = rows
        out.append(skill)
    return out


def protect(root, test=False):
    rows = []
    for k, cat in enumerate(["ARC-Easy", "ARC-Challenge", "copa"]):
        data = data_file(root, cat, "validation")
        random.Random(4700 + k).shuffle(data)
        group = []
        for r in data:
            if cat == "copa":
                stem = r["premise"] + " What is the " + r["question"] + "?"
                values = [r["choice1"], r["choice2"]]
                y = r["label"]
            else:
                stem = r["question"]
                values = r["choices"]["text"]
                if len(values) != 4:
                    continue
                y = r["choices"]["label"].index(r["answerKey"])
            prompt = (
                stem
                + "\n"
                + "\n".join(f"{chr(65+j)}. {v}" for j, v in enumerate(values))
                + "\nAnswer:"
            )
            if len(prompt) <= 435:
                group.append(
                    dict(
                        prompt=prompt,
                        answer=chr(65 + y),
                        options="ABCD"[: len(values)],
                        source=cat,
                    )
                )
        rows.extend(group[12:44] if test else group[:12])
    return rows
