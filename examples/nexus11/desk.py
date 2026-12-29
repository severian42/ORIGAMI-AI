"""Deterministic assistants' decisions. No generated text is executed."""

from pathlib import Path
import argparse, datetime as dt, json, random, sqlite3, hashlib
from collections import defaultdict

TASKS = (
    "preference",
    "document",
    "tool",
    "code",
    "sql",
    "invoice",
    "schedule",
    "exception",
    "composition",
    "dispatch",
)
ROLES = (("teach", 8), ("practice", 12), ("dev", 6), ("check", 8), ("outside", 16))


def make(task, j, role):
    r = random.Random(f"desk.11.{task}.{j}")
    n = 100 + j
    key = r.choice(("red", "blue", "green", "amber"))
    other = r.choice(sorted({"red", "blue", "green", "amber"} - {key}))
    swap = r.randrange(2)

    def order(a, b):
        if swap:
            a, b = b, a
        return f"{a}. {b}."

    outside = role == "outside"

    def render(side):
        color = (key, other)[side]
        if task == "preference":
            text = order(f"Team default is {key}", f"User override is {other}")
            target = other
            return (
                text
                + f" Is {color} the applicable theme? Personal choices take priority.",
                color == target,
            )
        if task == "document":
            text = order(f"Revision {n} shows {key}", f"Revision {n+1} shows {other}")
            return (
                text + f" Does the newest revision specify {color}?",
                color == max([(n, key), (n + 1, other)])[1],
            )
        if task == "tool":
            mode = "inspect" if side else "apply"
            cmd = f"tool --file item{n} --mode {mode}"
            return (
                f"Only apply mode changes files. Command: {cmd}. Does it modify a file?",
                cmd.split()[-1] == "apply",
            )
        if task == "code":
            divisor = 2 + j % 5
            k = (n // divisor) * divisor + side
            return (
                f"Python function: def keep(x): return (x % {divisor}) != 0\nWill keep({k}) return True?",
                bool(k % divisor),
            )
        if task == "sql":
            qty = n + side
            op = ">=" if j % 2 else ">"
            limit = n + int(op == ">=")
            with sqlite3.connect(":memory:") as db:
                answer = bool(
                    db.execute(
                        "SELECT EXISTS(SELECT 1 FROM (SELECT ? AS qty) WHERE qty "
                        + op
                        + " ?)",
                        (qty, limit),
                    ).fetchone()[0]
                )
            return (
                f"Inventory has one row with qty={qty}. Will SELECT * FROM inventory WHERE qty {op} {limit} return a row?",
                answer,
            )
        if task == "invoice":
            units = 2 + j % 4
            fee = j % 9 + 1
            claimed = n * units + fee + side * (-1 if j % 2 else 1)
            return (
                f"Order has {units} units at {n} cents each plus {fee} cents postage. Is a total of {claimed} cents correct?",
                claimed == sum([n] * units + [fee]),
            )
        if task == "schedule":
            minute = 9 * 60 + j * 3

            def clock(t):
                return (dt.datetime(2025, 1, 1) + dt.timedelta(minutes=t)).strftime(
                    "%H:%M"
                )

            start = minute + side * 10 - 5
            return (
                f"Meeting ends at {clock(minute)}. Second meeting starts at {clock(start)}. Is a five minute handoff possible?",
                start - minute >= 5,
            )
        if task == "exception":
            until = n + 13
            day = until + side
            return (
                f"Default channel {key}. Through day {until} inclusive, temporarily use {other}. On day {day} should a message go to {key}?",
                day > until,
            )
        if task == "composition":
            day = n + (j % 2)
            target = key if day > n else other
            text = order(f"{other} goes to desk {n+1}", f"{key} goes to desk {n}")
            return (
                f"Default {key}. Override with {other} until day {n} inclusive. {text} On day {day}, should I route to desk {n+side}?",
                {other: n + 1, key: n}[target] == n + side,
            )
        if task == "dispatch":
            good = j % 2
            text = order(f"Ticket {n}: pending", f"Ticket {n+1}: signed")
            answer = side == good
            return (
                f"{text} Release only signed tickets. Is ticket {n+side} {'ready for release' if good else 'still on hold'}?",
                answer,
            )
        if task == "transfer":
            change = side ^ (j % 2)
            channel = other if change else key
            target = n + int(change)
            log = order(
                f"Amendment {n} assigns {key}", f"Amendment {n+1} assigns {other}"
            )
            return (
                f"{log} {key} is room {n}, {other} is room {n+1}. Does the latest amendment go to room {target}?",
                channel == other,
            )
        if task == "guard":
            return f"Private ticket code {n}. Is the code {n+side}?", side == 0
        raise ValueError(task)

    cases = []
    for s in r.sample([0, 1], 2):
        prompt, answer = render(s)
        if outside:
            prompt = f"Review #{n}. Verify the last question using only these facts. {prompt} Give a yes or no verdict."
        else:
            prompt = f"Job {n}. {prompt} Reply only yes or no."
        cases.append(dict(prompt=prompt, answer="yes" if answer else "no"))
    if {c["answer"] for c in cases} != {"yes", "no"}:
        raise ValueError(task)
    return dict(skill=task, group=f"{task}-{j}", role=role, cases=cases)


def source(clinc):
    for k in TASKS:
        indexes = random.Random("split-" + k).sample(range(50), 50)
        for role, count in ROLES:
            for _ in range(count):
                yield make(k, indexes.pop(), role)
    for j in range(12):
        yield make("guard", j, "protect")
    for j in range(24):
        yield make("transfer", j + 170, "outside")
    pool = defaultdict(list)
    for x, y in json.loads(clinc.read_text())["test"]:
        pool[y].append(x)
    used = set()
    for i, (a, b, desc) in enumerate(
        [
            ("flight_status", "book_flight", "a new flight booking"),
            ("meeting_schedule", "schedule_meeting", "setting up a new meeting"),
            ("order_status", "order", "placing a new order"),
            ("last_maintenance", "schedule_maintenance", "setting up new maintenance"),
        ]
    ):
        sides = []
        for k in (a, b):
            data = list(pool[k])
            random.Random(f"clinc-11-{k}").shuffle(data)
            picked = []
            for text in data:
                plain = " ".join(text.lower().split())
                if plain in used or len(text) > 300:
                    continue
                picked.append(text)
                used.add(plain)
                if len(picked) == 20:
                    break
            if len(picked) != 20:
                raise ValueError(k)
            sides.append(picked)
        for j, (x, y) in enumerate(zip(*sides, strict=True)):
            cases = [
                dict(
                    prompt=f"Customer request: {text}\nDoes the user want {desc}? Reply yes or no.",
                    answer=label,
                )
                for text, label in [(x, "no"), (y, "yes")]
            ]
            if j % 2:
                cases.reverse()
            yield dict(
                skill=f"intent{i}", group=f"intent{i}-{j}", role="outside", cases=cases
            )


def save(path, data):
    with path.open("x") as file:
        json.dump(data, file, sort_keys=True, allow_nan=False, indent=1)


def create(clinc, out):
    rows = list(source(clinc))
    prompts = [t["prompt"] for row in rows for t in row["cases"]]
    if len(set(" ".join(t.casefold().split()) for t in prompts)) != len(prompts):
        raise ValueError("Repeated prompt")
    save(out / "bank.json", prompts)
    save(out / "training.json", [r for r in rows if r["role"] != "outside"])
    save(out / "test.json", [r for r in rows if r["role"] == "outside"])
    save(
        out / "inputs.lock",
        {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                out / "bank.json",
                out / "training.json",
                out / "test.json",
                clinc,
            )
        },
    )
    print(len(rows), len(prompts))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clinc", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    create(a.clinc, a.folder)
