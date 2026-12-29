"""Parallel natural-language views of executable decisions. Only unlabeled views enter review."""

import datetime as dt
import json, random, sys
from pathlib import Path
from collections import defaultdict, Counter, deque
from origami.nexus.experience import key
from origami.nexus.model import file_hash

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nexus11"))
from desk import make, TASKS, save
from audit import verdict

WORK = (
    "shift",
    "rotate",
    "discount",
    "capacity",
    "prorate",
    "badge",
    "delegate",
    "reconcile",
    "backup",
    "waitlist",
    "delivery",
    "spacing",
)
COLD = ("remainder", "prefix", "crossing", "rounds")
LANG = [
    ("alarm", "timer", "a countdown timer"),
    ("lost_luggage", "carry_on", "carry-on baggage"),
    ("make_call", "text", "sending a text message"),
    ("confirm_reservation", "cancel_reservation", "cancelling a reservation"),
    ("calculator", "measurement_conversion", "converting units of measure"),
    ("change_ai_name", "change_user_name", "changing the name used for the user"),
    ("traffic", "weather", "a weather report"),
    ("change_speed", "change_accent", "changing the voice accent"),
]


def operations(name, i, k):
    n = 317 + 13 * i
    r = 2 + i % 4
    h = 1 - k
    if name == "shift":
        start = dt.datetime(2032, 1, 1, 21, 38) + dt.timedelta(minutes=i * 2)
        minutes = 100 + 3 * i
        end = (start + dt.timedelta(minutes=minutes + h)).strftime("%H:%M")
        due = (start.hour * 60 + start.minute + minutes) % 1440
        ok = end == f"{due//60:02d}:{due%60:02d}"
        return (
            [
                f"Start at {start:%H:%M}. Work {minutes} minutes.",
                f"A job lasting {minutes} minutes begins at {start:%H:%M}.",
                f"Clock in {start:%H:%M}, duration {minutes} min.",
                f"The {start:%H:%M} shift runs for {minutes} minutes.",
                f"Count {minutes} minutes forward from {start:%H:%M}.",
            ],
            [
                f"Is the finish {end}?",
                f"Does it end at {end}?",
                f"Is {end} the end time?",
                f"Will the clock read {end} when work ends?",
                f"Do you land on {end}?",
            ],
            ok,
        )
    if name == "rotate":
        row = [n, n + 4, n + 1, n + 3, n + 2]
        pos = r - 1
        t = row[(pos + h) % 5]
        line = deque(row)
        line.rotate(-pos)
        return (
            [
                f"Queue {row}. Rotate left by {pos}.",
                f"Move the first {pos} entries of {row} to the back in order.",
                f"From {row} send the front entry to the rear {pos} times.",
                f"In line {row}, the leading {pos} people step out and rejoin at the end, keeping their order.",
                f"Cycle {row} toward index zero by {pos} places.",
            ],
            [
                f"Is {t} first?",
                f"Will {t} lead?",
                f"Is {t} at the front?",
                f"Does {t} now head the line?",
                f"Is index zero now {t}?",
            ],
            line[0] == t,
        )
    if name == "discount":
        price = 20 * n
        pct = 5 * r
        t = n * (20 - r) + h
        return (
            [
                f"Price {price} cents. Take {pct}% off.",
                f"Reduce a {price}-cent total by {pct} percent.",
                f"A {pct}% discount applies to {price} cents.",
                f"The shop knocks {pct} percent off an item marked {price} cents.",
                f"An item costs {price} cents before a {pct}% markdown.",
            ],
            [
                f"Is the net {t} cents?",
                f"Do I owe {t} cents?",
                f"Is {t} cents due?",
                f"Would paying exactly {t} cents settle the bill?",
                f"Is the reduced charge {t} cents?",
            ],
            t * 100 == price * (100 - pct),
        )
    if name == "capacity":
        rooms = n - r + k
        return (
            [
                f"Hall limit {n}. {rooms} seats occupied. {r} arrivals.",
                f"{r} more seats are needed after seating {rooms} of {n}.",
                f"Room holds {n}, already seated {rooms}, waiting {r}.",
                f"The hall has {n} chairs. A party of {r} enters after {rooms} guests sit down.",
                f"Add {r} visitors to the current {rooms}. Seating capacity is {n}.",
            ],
            [
                "Will capacity be exceeded?",
                "Are we over the limit?",
                "Is there a shortage?",
                "Must someone stand if everyone attends?",
                "Will there be fewer seats than visitors?",
            ],
            rooms + r > n,
        )
    if name == "prorate":
        total = n * r
        t = n - h
        return (
            [
                f"Divide {total} credits equally among {r} teams.",
                f"{r} groups split {total} points evenly.",
                f"Pool {total}. Equal shares for {r}.",
                f"The prize of {total} credits is shared fairly by {r} groups in equal parts.",
                f"Each of {r} teams gets the same fraction of {total} tokens.",
            ],
            [
                f"Does each get {t}?",
                f"Is {t} the share per group?",
                f"Is each share {t}?",
                f"Would one group receive exactly {t} credits?",
                f"Is one allocation worth {t} tokens?",
            ],
            t * r == total,
        )
    if name == "badge":
        day = n + k
        return (
            [
                f"Pass valid through day {n} inclusive. Today is day {day}.",
                f"Today is day {day}. Last valid day is {n}.",
                f"Badge expires at the end of day {n}. Check day {day}.",
                f"The final day on which entry is permitted is day {n}. The visitor arrives on day {day}.",
                f"On day {day} someone presents a ticket good up to and including day {n}.",
            ],
            [
                "Has the pass expired?",
                "Is it too late?",
                "Is the badge expired?",
                "Has the visitor missed the admission window?",
                "Is the ticket past its final valid date?",
            ],
            day > n,
        )
    if name == "delegate":
        a, b, c = random.Random(163 + i).sample(
            ["Ali", "Kim", "Lin", "Bea", "Sam", "Fen"], 3
        )
        target = [a, b][k] if i % 2 else [c, b][k]
        return (
            [
                f"{a} delegates to {b}. {b} delegates to {c}.",
                f"{c} receives work from {b}, who receives it from {a}.",
                f"One-step handoffs are {a} to {b}, then {b} to {c}.",
                f"After {a} passes a job along, its recipient {b} sends it onward to {c}.",
                f"The route for a file runs from {a} via {b} to {c}.",
            ],
            [
                f"Does {target} get it directly from {a}?",
                f"Is {target} the first recipient after {a}?",
                f"Is {target} one step after {a}?",
                f"Was {target} the person {a} handed the job to?",
                f"Is the first stop after {a} the person named {target}?",
            ],
            {a: b, b: c}[a] == target,
        )
    if name == "reconcile":
        incoming = r + 2
        t = n + incoming - r - h
        return (
            [
                f"Stock {n}. Add {incoming}. Remove {r}.",
                f"{incoming} come in and {r} leave an initial stock of {n}.",
                f"Open {n}, received {incoming}, dispatched {r}.",
                f"There were {n} units at dawn. We shipped {r} and took delivery of {incoming}.",
                f"Adjust a starting balance of {n} for a credit of {incoming} and a debit of {r}.",
            ],
            [
                f"Is {t} left?",
                f"Is the resulting inventory {t}?",
                f"Is the closing count {t}?",
                f"Would a count of exactly {t} units now be correct?",
                f"Does the ledger close at {t}?",
            ],
            sum([n, incoming, -r]) == t,
        )
    if name == "backup":
        t = n + r
        when = t - h
        return (
            [
                f"Back up every {r} days from day {n}.",
                f"Day {n} was a backup. Repeat every {r} days.",
                f"Backup interval {r} days. First run day {n}.",
                f"The last copy was made on day {n} and the next is due after another {r} days.",
                f"Starting day {n} the system makes a copy once every {r} days.",
            ],
            [
                f"Is day {when} scheduled?",
                f"Is there a backup on day {when}?",
                f"Is day {when} a run day?",
                f"Is day {when} when the next copy should be made?",
                f"Will it run on day {when}?",
            ],
            when in range(n, n + 2 * r, r),
        )
    if name == "waitlist":
        place = n + h
        return (
            [
                f"Admit the first {n}. My position is {place}, starting from 1.",
                f"Rank {place} on a list where ranks 1 through {n} advance.",
                f"There are {n} seats and {place-1} people ahead of me.",
                f"The first person in line is number one. I hold number {place}. Only {n} places are open.",
                f"The queue has {place-1} people ahead of me. The venue admits {n} in order.",
            ],
            [
                "Do I get in?",
                "Do I advance?",
                "Do I get a seat?",
                "Am I among those admitted in order?",
                "Is there room for me?",
            ],
            place <= n,
        )
    if name == "delivery":
        day = n + r - k
        return (
            [
                f"Ship on day {n}. Deadline is strictly before day {n+r}. Delivered day {day}.",
                f"The package arrives day {day}. Only arrivals before day {n+r} count.",
                f"Arrival {day}. Cutoff {n+r}, exclusive.",
                f"A delivery on day {day} must precede day {n+r} to qualify.",
                f"Day {n+r} is already too late. A parcel gets there on day {day}.",
            ],
            [
                "Was it on time?",
                "Does it count?",
                "Is this early enough?",
                "Does this delivery meet the requirement?",
                "Did it beat the deadline?",
            ],
            day < n + r,
        )
    if name == "spacing":
        mark = n + r - h
        return (
            [
                f"Marks at {n} and {mark}. Minimum separation {r}.",
                f"Points {n} and {mark} must be at least {r} apart.",
                f"Required gap {r}. First point {n}, second {mark}.",
                f"The guide requires no fewer than {r} units of space between positions {n} and {mark}.",
                f"A pair of labels at {mark} and {n} must be separated by {r} units or more.",
            ],
            [
                "Is the gap enough?",
                "Is this allowed?",
                "Does it pass?",
                "Does this placement comply?",
                "Do the labels satisfy that rule?",
            ],
            abs(n - mark) >= r,
        )
    if name == "remainder":
        t = n % r + h
        return (
            [f"Split {n} pieces into full groups of {r}."] * 5,
            [f"Are {t} left over?"] * 5,
            divmod(n, r)[1] == t,
        )
    if name == "prefix":
        s = f"pkg{n}.draft"
        p = f"pkg{n+h}"
        return (
            [f"Filename is {s}."] * 5,
            [f"Does it start with {p}?"] * 5,
            s.startswith(p),
        )
    if name == "crossing":
        v = n + r - h
        return (
            [f"Count starts at {n}. Alert at {n+r} or above. Count now {v}."] * 5,
            ["Should an alert fire?"] * 5,
            v >= n + r,
        )
    if name == "rounds":
        t = n * r - 1
        return (
            [f"Pack {t} items into boxes holding at most {r} each."] * 5,
            [f"Is {n+h} the minimum number of boxes?"] * 5,
            len(range(0, t, r)) == n + h,
        )
    raise ValueError(name)


def views(name, i, k, lang):
    serial = i * 9 + 103
    if name in WORK + COLD:
        facts, questions, answer = operations(name, i, k)
        if answer != bool(k):
            raise ValueError((name, i, k))
    else:
        a, b, topic = LANG[int(name[1:])]
        request = lang[(a, b)[k]][i]
        answer = bool(k)
        facts = [
            f'Request: "{request}"',
            f'A customer writes "{request}"',
            f"Input: {request}",
            f'Here is what the user said. "{request}"',
            f"Message received: {request}",
        ]
        questions = [
            f"Is it about {topic}?",
            f"Do they want help with {topic}?",
            f"Is the intended topic {topic}?",
            f"Would you categorize this under {topic}?",
            f"Does {topic} describe the intent?",
        ]
    return [
        f"Case {serial}. {facts[0]} {questions[0]} Reply yes or no.",
        f"Answer yes or no for ticket {serial}. {questions[1]} {facts[1]}",
        f"Record {serial}\n{facts[2]}\n{questions[2]} Give a yes or no answer.",
        f"Review #{serial}. {facts[3]} {questions[3]} Give just yes or no.",
        f"Question {serial} — {questions[4]} Consider this information. {facts[4]}\nChoose yes or no.",
    ], answer


def build(old, prev, active, clinc, out):
    out.mkdir(mode=0o700)
    lang = defaultdict(list)
    for p, label in json.loads(clinc.read_text())["test"]:
        lang[label].append(p)
    for label in lang:
        lang[label].sort(key=lambda p: key("113 " + p))
    reviewed = []
    oracle = {}
    test = []
    diagnostic = []

    def group(name, i, cell, items):
        if sorted(a for p, a in items) != [False, True]:
            raise ValueError("Invalid pair")
        random.Random(f"113-{name}-{i}").shuffle(items)
        return dict(
            group=f"{cell}-{name}-{i}",
            role="test",
            skill=name,
            cell=cell,
            cases=[dict(prompt=p, answer="yes" if a else "no") for p, a in items],
        )

    for name in WORK + COLD + tuple("L" + str(i) for i in range(len(LANG))):
        cold = name in COLD + ("L6", "L7")
        for i in range(6 if cold else 0, 14 if cold else 16):
            items = [views(name, i, k, lang) for k in range(2)]
            if i < 6:
                for v, answer in items:
                    reviewed.append(v[:3])
                    for p in v[:3]:
                        oracle[p] = "yes" if answer else "no"
                    diagnostic.append(
                        dict(
                            origin=key(v[0]),
                            prompt=v[3],
                            answer="yes" if answer else "no",
                        )
                    )
            else:
                for j, cell in (
                    [(3, "cold_a"), (4, "cold_b")]
                    if cold
                    else [(0, "familiar"), (3, "new_a"), (4, "new_b")]
                ):
                    test.append(group(name, i, cell, [(v[j], a) for v, a in items]))
    for name in (*TASKS, "guard"):
        for i in range(271, 279):
            oldrow = make(name, i, "test")
            cases = []
            for c in oldrow["cases"]:
                p = c["prompt"]
                a = c["answer"] == "yes"
                if verdict(name, p) != a:
                    raise ValueError("Desk truth")
                p = p.split(". ", 1)[1].removesuffix(" Reply only yes or no.")
                cases.append(
                    (
                        (
                            f"Work order {i}. {p} Please respond yes or no."
                            if i % 2
                            else f"Yes or no for service case {i}? {p}"
                        ),
                        a,
                    )
                )
            test.append(group(name, i, "old", cases))
    prior = {
        key(p)
        for root in (old, old / "extra", prev, active / "fresh", active / "format")
        for p in json.loads((root / "bank.json").read_text())
    }
    reviewed.sort(key=lambda v: key(v[0]))
    bank = (
        [p for view in reviewed for p in view]
        + [c["prompt"] for g in test for c in g["cases"]]
        + [r["prompt"] for r in diagnostic]
    )
    if len({key(p) for p in bank} - prior) != len(bank) or len(bank) != 2312:
        raise ValueError("Duplicate or missing observations")
    for name, value in [
        ("pool", [p for v in reviewed for p in v]),
        ("views", reviewed),
        ("oracle", oracle),
        ("sealed", test),
        ("repeat", diagnostic),
        ("bank", sorted(bank, key=key)),
    ]:
        save(out / (name + ".json"), value)
    save(
        out / "inputs.lock",
        {p.name: file_hash(p) for p in [*out.glob("*.json"), clinc]},
    )
    print(len(reviewed), len(bank), Counter(g["cell"] for g in test))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
