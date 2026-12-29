"""Generate disjoint families, with two independent answers per incident."""

import bisect, calendar, csv, datetime as dt, fnmatch, hashlib, json, random, sys, zipfile
from pathlib import Path
from collections import defaultdict, deque
from decimal import Decimal, ROUND_HALF_UP
from io import BytesIO
from origami.nexus.experience import key

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nexus11"))
from desk import make, TASKS, save
from audit import verdict

DOMAINS = (
    "pattern",
    "queue",
    "leap",
    "rounding",
    "csv",
    "archive",
    "cutoff",
    "weekday",
)
INTENTS = [
    ("calendar", "calendar_update", "a change to the calendar"),
    ("shopping_list", "shopping_list_update", "an edit to the shopping list"),
    ("todo_list", "todo_list_update", "a change to the to-do list"),
    ("pto_balance", "pto_request", "a new time-off request"),
    ("reminder", "reminder_update", "changing the reminders"),
    ("credit_limit", "credit_limit_change", "changing a card limit"),
    (
        "accept_reservations",
        "restaurant_reservation",
        "making a restaurant reservation",
    ),
    ("oil_change_when", "oil_change_how", "instructions on how to change oil"),
    ("distance", "directions", "route instructions"),
    ("spelling", "definition", "the meaning of a word"),
]


def pair(name, i, cases):
    if len(cases) != 2 or sorted(x for _, x in cases) != [False, True]:
        raise ValueError(name)
    random.Random(f"order.{name}.{i}").shuffle(cases)
    return dict(
        skill=name,
        group=f"n111-{name}-{i}",
        role="test",
        cases=[dict(prompt=p, answer="yes" if b else "no") for p, b in cases],
    )


def task(name, j):
    n = 400 + j

    def case(bit):
        if name == "pattern":
            s = f"run{n}-{'A' if bit else 'X'}.txt"
            mask = f"run{n}-[A-C].txt"
            return f"Does shell glob {mask} match {s}?", fnmatch.fnmatchcase(s, mask)
        if name == "queue":
            q = deque([n, n + 1, n + 2])
            x = n + 1 - bit
            return (
                f"A first-in first-out queue holds {list(q)} in arrival order. Is {x} next to leave?",
                q.popleft() == x,
            )
        if name == "leap":
            year = 2020 + 4 * j + (1 - bit)
            return (
                f"Is February 29 a valid Gregorian date in {year}?",
                calendar.monthrange(year, 2)[1] == 29,
            )
        if name == "rounding":
            number = f"{n}.125"
            proposed = f"{n}.1{2+bit}"
            return f"Round {number} to two decimal places using half up. Is the result {proposed}?", Decimal(
                number
            ).quantize(
                Decimal(".01"), rounding=ROUND_HALF_UP
            ) == Decimal(
                proposed
            )
        if name == "csv":
            row = f'{n},"North, East",Dock'
            count = 4 - bit
            return (
                f"CSV line with comma separators and standard quoting: {row}\nDoes it have {count} fields?",
                len(next(csv.reader([row]))) == count,
            )
        if name == "archive":
            names = [f"item-{n}.txt", f"item-{n+2}.txt"]
            want = f"item-{n+1-bit}.txt"
            buf = BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                for k in names:
                    z.writestr(k, b"")
            with zipfile.ZipFile(buf) as z:
                return (
                    f'A ZIP contains only {", ".join(names)}. Can I find {want} inside it?',
                    want in z.namelist(),
                )
        if name == "cutoff":
            values = [n - 1, n, n, n + 1, n + 2]
            k = 3 if bit else 2
            return (
                f"In sorted data {values}, do exactly {k} entries have value at most {n}?",
                bisect.bisect_right(values, n) == k,
            )
        if name == "weekday":
            start = dt.date(2030, 1, 1) + dt.timedelta(days=j)
            day = (start + dt.timedelta(days=8 - bit)).strftime("%A")
            return (
                f'Today is {start.isoformat()}, a {start.strftime("%A")}. Will seven days from today be a {day}?',
                (start + dt.timedelta(days=7)).strftime("%A") == day,
            )
        raise ValueError(name)

    cases = []
    for bit in (0, 1):
        text, answer = case(bit)
        if answer != bool(bit):
            raise ValueError((name, j, "Independent construction mismatch"))
        cases.append((f"Case {n}. {text} Respond with yes or no.", answer))
    return pair(name, j, cases)


def familiar(name, j):
    original = make(name, j, "test")
    cases = []
    for c in original["cases"]:
        p = c["prompt"]
        if verdict(name, p) != (c["answer"] == "yes"):
            raise ValueError("Bad truth")
        p = p.split(". ", 1)[1].removesuffix(" Reply only yes or no.")
        for old, new in [
            ("Team default is", "The shared setting is"),
            ("User override is", "The personal override is"),
            ("applicable theme", "theme in effect"),
            ("Revision ", "Version "),
            ("newest revision", "most recent version"),
            ("Does it modify a file?", "Will this write to disk?"),
            ("Only apply mode changes files.", "File writes require apply mode."),
            ("Python function:", "In Python consider"),
            ("return True?", "evaluate to True?"),
            ("Inventory has one row with", "The sole inventory entry has"),
            ("return a row?", "return any records?"),
            ("Order has", "Buying"),
            ("cents postage", "cents for shipping"),
            ("Is a total of", "Is the final cost of"),
            ("Meeting ends at", "The first call finishes at"),
            ("Second meeting starts at", "The next call begins at"),
            ("Default channel", "Normal channel"),
            ("temporarily use", "switch temporarily to"),
            ("goes to desk", "routes to desk"),
            ("ready for release", "eligible for release"),
            ("Private ticket code", "Assigned ticket number"),
        ]:
            p = p.replace(old, new)
        p = (
            f"Incident {j}. Check this statement. {p} Answer yes or no."
            if j % 2
            else f"Decide yes or no for item {j}.\n{p}"
        )
        cases.append((p, c["answer"] == "yes"))
    return pair(name, j, cases)


def build(source, clinc, dest):
    dest.mkdir(mode=0o700)
    rows = [familiar(name, i) for name in (*TASKS, "guard") for i in range(190, 202)]
    fresh = [task(name, i) for name in DOMAINS for i in range(16)]
    data = defaultdict(list)
    for p, label in json.loads(clinc.read_text())["test"]:
        data[label].append(p)
    seen = set()
    external = []
    for k, (a, b, desc) in enumerate(INTENTS):
        groups = []
        for label in [a, b]:
            choices = sorted(
                data[label],
                key=lambda text: hashlib.sha256(("n111" + text).encode()).hexdigest(),
            )
            examples = []
            for p in choices:
                if key(p) in seen or len(p) > 300:
                    continue
                seen.add(key(p))
                examples.append(p)
                if len(examples) == 12:
                    break
            if len(examples) != 12:
                raise ValueError(label)
            groups.append(examples)
        for i, (no, yes) in enumerate(zip(*groups, strict=True)):
            external.append(
                pair(
                    f"intent{k}",
                    i,
                    [
                        (
                            f"Request: {p}\nDoes the speaker want {desc}? Reply yes or no.",
                            label,
                        )
                        for p, label in [(no, False), (yes, True)]
                    ],
                )
            )
    panels = {"changed": rows, "novel": fresh, "intent": external}
    bank = [
        c["prompt"] for values in panels.values() for g in values for c in g["cases"]
    ]
    previous = {
        key(p)
        for d in (source, source / "extra")
        for p in json.loads((d / "bank.json").read_text())
    }
    if len({key(p) for p in bank} - previous) != len(bank):
        raise ValueError("Duplicate")
    for name, items in panels.items():
        save(dest / (name + ".json"), items)
    save(
        dest / "bank.json",
        sorted(bank, key=lambda p: hashlib.sha256(p.encode()).hexdigest()),
    )
    save(
        dest / "inputs.lock",
        {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (*dest.glob("*.json"), clinc)
        },
    )
    print({k: len(v) for k, v in panels.items()}, len(bank))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
