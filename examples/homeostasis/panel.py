"""Parallel skill and preservation panels for the NEXUS longitudinal example."""

from itertools import chain
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nexus"))
from lessons import data_file, curriculum
from origami.evolve.nexus import validate

SKILLS = (
    "dispatch",
    "sentiment",
    "revision",
    "python",
    "duplicate",
    "handoff",
    "inventory",
    "move",
)
COUNTS = {"teach": 64, "dev": 12, "audit": 24}
GUARDS = ("copy", "addition")


def row(q, a):
    return {"prompt": q, "answer": str(a)}


def public(root, role, name, count):
    # Remove earlier NEXUS public examples even when the label instruction changed.
    col = "sst2" if name == "sentiment" else "mrpc"
    src = data_file(root, col, "validation" if role == "audit" else "train")
    past = []
    for test in (True, False):
        for cat in curriculum(root, test=test):
            if cat["name"] == name:
                past.extend(
                    r["prompt"]
                    for r in list(cat.get("teach", []))
                    + cat.get("dev", [])
                    + cat.get("test", [])
                )
    pool = "\n".join(past).casefold()
    rng = random.Random(310 + int(role == "audit"))
    rng.shuffle(src)
    seen = set()
    buckets = [[], []]
    for r in src:
        text = (
            r["sentence"].strip()
            if col == "sst2"
            else r["sentence1"].strip() + "\n" + r["sentence2"].strip()
        )
        norm = " ".join(text.casefold().split())
        if not 28 <= len(text) <= 305 or norm in seen or text.casefold() in pool:
            continue
        seen.add(norm)
        buckets[r["label"]].append(text)
        if min(map(len, buckets)) >= 100:
            break
    start = COUNTS["teach"] if role == "dev" else 0
    out = []
    for i in range(start, start + count):
        q = []
        for y in (0, 1):
            text = buckets[y][i]
            if col == "sst2":
                tag = {
                    "teach": ["Review", "Critic", "Film review"][i % 3],
                    "dev": "Opinion",
                    "audit": "Moviegoer reaction",
                }[role]
                prompt = f"{tag}: {text}\nSentiment (positive or negative):"
                ans = ("negative", "positive")[y]
            else:
                tag = {
                    "teach": ["Statements", "Paraphrases", "Compare meaning"][i % 3],
                    "dev": "Compare two sentences",
                    "audit": "Check if these reports agree",
                }[role]
                prompt = f"{tag}: {text}\nMeaning (same or different):"
                ans = ("different", "same")[y]
            q.append(row(prompt, ans))
        rng.shuffle(q)
        out.extend(q)
    return out


def create(name, role, k, rng):
    a, b = rng.sample("ABCDEFGH", 2)
    x, y = sorted(rng.sample(range(11, 99), 2))
    tpl = {"teach": k % 5, "dev": 5 + k % 2, "audit": 7 + k % 3}[role]
    pair = []
    s = rng.randrange(110000, 999999)
    op = rng.choice(("<", ">"))
    book = rng.choice((True, False))
    for turn in range(2):
        i, j = ((a, b), (b, a))[turn]
        l, r = ((x, y), (y, x))[turn]
        positive = book if name == "revision" else turn == 0
        act, neg = ("reserve", "cancel") if positive else ("cancel", "reserve")
        cmd = "book" if positive else "drop"
        noun = "reservation" if positive else "cancellation"
        if name == "dispatch":
            verb = "schedule" if positive else "cancel"
            q = [
                f"For client {a}, {act} a pickup.",
                f"Please {verb} the pickup for {a}.",
                f"Client {a} needs a pickup {noun}.",
                f"Pickup desk: {act} for {a}, do not {neg}.",
                f"{act.title()} a ride under {a}.",
                f"Client {a} wants to {act} a ride.",
                f"Can you {verb} a pickup for {a}?",
                f"Pickup request under {a}: {noun}.",
                f"The ride for {a} must be {'reserved' if positive else 'cancelled'}.",
                f"Please {act} today's pickup. Client is {a}.",
            ]
            ans = f"{cmd} {a}"
        elif name == "revision":
            q = [
                f"Originally {i}. Correction: {act} pickup for {j}.",
                f"{act.title()} for {i}. Change customer to {j}.",
                f"Final client {j}, not {i}. Please {act} the pickup.",
                f"Revised customer {j} replaces {i}. Please {act}.",
                f"Use {j} instead of {i} to {act} the ride.",
                f"Wrong customer {i}. Please {act} for {j}.",
                f"{act.title()} the ride under {j}, not {i}.",
                f"Ignore the old client {i} and {act} a pickup under {j}.",
                f"Pickup {noun} for {j}. The name {i} was a mistake.",
                f"Replace client {i} with {j} and {act} the ride.",
            ]
            ans = f"{cmd} {j}"
        elif name == "python":
            code = f"'{a}' if {l} {op} {r} else '{b}'"
            q = [
                f"Python output? print({code})",
                f"Run Python: u={l}; v={r}; print('{a}' if u {op} v else '{b}')",
                f"Python: ok=({l} {op} {r}); print('{a}' if ok else '{b}')",
                f"Output only: value={code}; print(value)",
                f"Python result: {code}",
                f"Evaluate: print({code})",
                f"What prints? val = {code}; print(val)",
                f"Python stdout for print({code})",
                f"Run this snippet: i,j={l},{r}; print('{a}' if i {op} j else '{b}')",
                f"Python REPL: choose = {code}; print(choose)",
            ]
            ans = a if (l < r if op == "<" else l > r) else b
        elif name == "handoff":
            q = [
                f"Transfer pickup from {i} to {j}.",
                f"Cancel {i}'s pickup and reserve for {j}.",
                f"New client: {j}. Previous client: {i}. Transfer pickup.",
                f"{j} replaces {i} on this pickup. Make both changes.",
                f"Change rider from {i} to {j}.",
                f"Give {i}'s pickup to {j}.",
                f"New rider {j} takes over from {i}.",
                f"The pickup held by {i} is reassigned to {j}.",
                f"Release the ride for {i} and book it for {j}.",
                f"Transfer ride to {j} from {i}.",
            ]
            ans = f"drop {i};book {j}"
        elif name == "inventory":
            verb = "add" if positive else "remove"
            q = [
                f"{verb.title()} one unit. Bin {a}.",
                f"Bin {a} {'receives' if positive else 'loses'} one item.",
                f"Stock {a}: {'increase' if positive else 'decrease'} by one.",
                f"{'Put a box in' if positive else 'Take a box from'} {a}.",
                f"Please {verb} a parcel for bin {a}.",
                f"Warehouse bin {a}: {verb} one.",
                f"{'Deposit' if positive else 'Withdraw'} an item at {a}.",
                f"Stock in bin {a} went {'up' if positive else 'down'} by one.",
                f"At {a}, {verb} one item from inventory.",
                f"Bin {a} has one {'more' if positive else 'fewer'} unit.",
            ]
            ans = ("inc " if positive else "dec ") + a
        elif name == "move":
            q = [
                f"Move one box from {i} to {j}.",
                f"Transfer stock {i} to {j}.",
                f"Destination {j}, source {i}. Move a unit.",
                f"Bin {j} receives a box from {i}.",
                f"Remove one from {i} and add it to {j}.",
                f"Send a unit from {i} to {j}.",
                f"Move one item to {j} from {i}.",
                f"The parcel in bin {i} is relocated to {j}.",
                f"Stock shift. Origin {i}. Destination {j}.",
                f"Supply {j} with one item taken from {i}.",
            ]
            ans = f"dec {i};inc {j}"
        else:
            raise ValueError(name)
        pair.append(row(f"Case {s}. {q[tpl]}\nReply:", ans))
    rng.shuffle(pair)
    return pair


def panels(root, role):
    start = ("teach", "dev", "audit").index(role)
    out = {}
    for j, name in enumerate(SKILLS):
        rng = random.Random(4320 + 503 * start + j)
        if name in ("duplicate", "sentiment"):
            out[name] = public(root, role, name, COUNTS[role])
        else:
            out[name] = list(
                chain.from_iterable(
                    create(name, role, k, rng) for k in range(COUNTS[role])
                )
            )
    # New prompts for rehearsal, controller checks and final verification.
    count = {"teach": 48, "dev": 12, "audit": 24}[role]
    offset = [0, 100, 140][start]
    out["copy"] = [
        row(f"ID: 507\nCopy: 507\nID: {300+i}\nCopy:", 300 + i)
        for i in range(offset, offset + 2 * count)
    ]
    out["addition"] = [
        row(f"6 + 1 = 7\n{10+i%20} + {1+i//20} =", 11 + i % 20 + i // 20)
        for i in range(offset, offset + 2 * count)
    ]
    validate([dict(name=k, test=v) for k, v in out.items()], "test")
    return out


def validate_splits(root):
    parts = [panels(root, r) for r in ("teach", "dev", "audit")]
    seen = set()
    for p in parts:
        print({k: len(v) for k, v in p.items()})
        for name, rows in p.items():
            for r in rows:
                text = r["prompt"].strip().lower()
                if name in ("sentiment", "duplicate"):
                    text = text.split(": ", 1)[1]
                if text in seen:
                    raise ValueError("Overlapping prompts")
                seen.add(text)
    return len(seen)


if __name__ == "__main__":
    print(validate_splits(Path(sys.argv[1])))
