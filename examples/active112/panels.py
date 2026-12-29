"""Independently checked decisions, unlabelled capture and review pools."""

import datetime as dt
import hashlib, json, random, sys
from pathlib import Path
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from itertools import groupby
from origami.nexus.experience import key
from origami.nexus.model import file_hash

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nexus11"))
from desk import make, TASKS, save
from audit import verdict

NEW = (
    "slice",
    "stack",
    "discount",
    "stock",
    "timetable",
    "quota",
    "fallback",
    "substring",
    "overlap",
    "rotate",
)
COLD = ("blocks", "page", "minimum", "runs")
LANG = [
    ("bill_due", "bill_balance", "the amount of a bill"),
    ("what_song", "next_song", "skipping to the next song"),
    ("mpg", "gas_type", "the type of fuel to use"),
    ("ingredients_list", "ingredient_substitution", "a replacement ingredient"),
    ("book_hotel", "car_rental", "renting a vehicle"),
    ("tire_pressure", "tire_change", "changing a tire"),
    ("current_location", "share_location", "sharing a location"),
    ("meal_suggestion", "recipe", "a recipe"),
    ("change_language", "change_volume", "adjusting the volume"),
    ("time", "timezone", "a time zone"),
    ("rewards_balance", "redeem_rewards", "using reward points"),
    (
        "restaurant_suggestion",
        "restaurant_reviews",
        "opinions or reviews of a restaurant",
    ),
]


# Freeze prompt wording and English intent-to-question mapping before model reads.
def group(name, i, split, cases):
    assert sorted(int(b) for _, b in cases) == [0, 1]
    random.Random(f"{name}-{i}-112").shuffle(cases)
    return dict(
        skill=name,
        group=f"obs-{name}-{i}",
        role=split,
        cases=[dict(prompt=p, answer="yes" if b else "no") for p, b in cases],
    )


def task(name, i):
    n = 37 + 11 * i
    a = 2 + i % 4

    def ask(bit):
        if name == "slice":
            s = "TS" + str(710001 + n) + "XY"
            k = 2 + i % 3
            guess = s[k + 1 - bit : k + 4 - bit]
            return (
                f'Python tag is "{s}". Does tag[{k}:{k+3}] equal "{guess}"?',
                s[slice(k, k + 3)] == guess,
            )
        if name == "stack":
            jobs = [n, n + 2, n + 4, n + 1]
            pred = jobs[1 + bit]
            text = f"A stack receives jobs {jobs} in that order. After popping once, is job {pred} on top?"
            jobs.pop()
            return text, jobs.pop() == pred
        if name == "discount":
            price = n * 10 + 5
            pct = a * 5
            due = (Decimal(price) * (100 - pct) / 100).quantize(
                Decimal("1"), rounding=ROUND_HALF_UP
            )
            claim = int(due) + (1 - bit) * (-1) ** i
            return (
                f"Price {price} cents, {pct}% off. Rounding the final price to cents with halves up, is {claim} cents due?",
                claim == (price * (100 - pct) + 50) // 100,
            )
        if name == "stock":
            qty = n + a + bit
            return (
                f"Stock starts at {qty}. Return {a} items to stock and ship {2*a}. Are more than {n} left?",
                sum([qty, a, -2 * a]) > n,
            )
        if name == "timetable":
            start = dt.datetime(2031, 1, 1, 22, 17) + dt.timedelta(minutes=i)
            delta = n + 77
            pred = (start + dt.timedelta(minutes=delta + 1 - bit)).strftime("%H:%M")
            end = (start.hour * 60 + start.minute + delta) % 1440
            return (
                f"A coach leaves at {start:%H:%M} and travels {delta} minutes. Is arrival at {pred} on a 24-hour clock?",
                pred == f"{end//60:02d}:{end%60:02d}",
            )
        if name == "quota":
            limit = n * a
            due = n + bit - 1
            return f"Warehouse cap {limit} boxes. A pallet contains {a}. Will exactly {due} full pallets fit with no space left?", divmod(
                limit, a
            ) == (
                due,
                0,
            )
        if name == "fallback":
            colors = ["oak", "ash", "elm"]
            random.Random(i).shuffle(colors)
            d = dict(default=colors[0], site=colors[1], group=colors[2])
            absent = ("group", "site")[i % 2]
            del d[absent]
            target = colors[(1 + i % 2) * bit]
            return (
                f"Project {n} picks group, then site, then default, stopping at the first available value. Settings {d}. Will it use {target}?",
                next(d[k] for k in ("group", "site", "default") if k in d) == target,
            )
        if name == "substring":
            p = "ab" * a + "a"
            text = f"{n}:{p}"
            guess = a - 1 + bit
            return (
                f'Count overlapping occurrences of "aba" in "{text}". Is the count {guess}?',
                sum(text.startswith("aba", j) for j in range(len(text))) == guess,
            )
        if name == "overlap":
            lo = n + a - 1 + bit
            return f"The integer ranges {n} to {n+a-1} and {lo} to {lo+3} both include their endpoints. Are they disjoint?", set(
                range(n, n + a)
            ).isdisjoint(
                range(lo, lo + 4)
            )
        if name == "rotate":
            row = [n, n + 3, n + 4, n + 2, n + 1]
            k = a - 1
            pred = row[-k + 1 - bit]
            from collections import deque

            d = deque(row)
            d.rotate(k)
            return (
                f"Rotate {row} right by {k} positions with wraparound. Is {pred} now first?",
                d[0] == pred,
            )
        if name == "blocks":
            size = 8 * a
            cost = n + 19
            proposed = (cost + size - 1) // size + 1 - bit
            return (
                f"A file needs {cost} bytes. Blocks hold {size} bytes. Is {proposed} the fewest blocks needed?",
                len(range(0, cost, size)) == proposed,
            )
        if name == "page":
            page = 3 + i % 6
            item = (page - 1) * n + bit
            return (
                f"Items and pages are numbered from 1. There are {n} items per full page. Is item {item} on page {page}?",
                1 + (item - 1) // n == page,
            )
        if name == "minimum":
            v = [n + a, n + 1, n, n + 3]
            random.Random(i).shuffle(v)
            return (
                f"Durations in seconds are {v}. Is {n+1-bit} the quickest time?",
                min(v) == n + 1 - bit,
            )
        if name == "runs":
            s = ("BB" + "A") * a + "AA"
            pred = 2 * a + 1 - bit
            return (
                f"Sequence {s} has a single run for each uninterrupted stretch of equal letters. Are there {pred} runs?",
                len(list(groupby(s))) == pred,
            )
        raise ValueError(name)

    out = []
    for bit in (0, 1):
        p, v = ask(bit)
        if v != bool(bit):
            raise ValueError((name, i))
        out.append(
            (
                (
                    f"Item {n}. {p} Answer yes or no."
                    if i < 12
                    else f"Check {n}. {p} Give just yes or no."
                ),
                v,
            )
        )
    return out


def generate(source, previous, clinc, out):
    out.mkdir(mode=0o700)
    rows = []
    for n in NEW + COLD:
        for i in range(24):
            if n in COLD and i < 12:
                continue
            split = "cold" if n in COLD else "pool" if i < 12 else "tasks"
            rows.append(group(n, i, split, task(n, i)))
    intents = defaultdict(list)
    for p, label in json.loads(clinc.read_text())["test"]:
        intents[label].append(p)
    used = set()
    for j, (no, yes, question) in enumerate(LANG):
        sides = []
        for label in (no, yes):
            side = []
            for p in sorted(intents[label], key=lambda p: key("112 " + p)):
                if key(p) in used or len(p) > 300:
                    continue
                used.add(key(p))
                side.append(p)
                if len(side) == 24:
                    break
            if len(side) != 24:
                raise ValueError(label)
            sides.append(side)
        for i, (a, b) in enumerate(zip(*sides, strict=True)):
            if j >= 8 and i < 12:
                continue
            role = "cold" if j >= 8 else "pool" if i < 12 else "language"
            pairs = [
                (
                    (
                        f"Request: {p}\nIs this about {question}? Answer yes or no."
                        if i < 12
                        else f'Customer wrote "{p}"\nIs the topic {question}? Reply only yes or no.'
                    ),
                    k,
                )
                for k, p in enumerate([a, b])
            ]
            rows.append(group(f"clinc-{j}", i, role, pairs))
    for n in (*TASKS, "guard"):
        for i in range(251, 261):
            old = make(n, i, "test")
            pairs = []
            for c in old["cases"]:
                p = c["prompt"]
                assert verdict(n, p) == (c["answer"] == "yes")
                p = p.split(". ", 1)[1].removesuffix(" Reply only yes or no.")
                q = (
                    f"Help desk item #{i}. {p}\nGive one answer, yes or no."
                    if i % 2
                    else f"Answer with yes or no for report {i}. {p}"
                )
                pairs.append((q, c["answer"] == "yes"))
            rows.append(group(n, i, "protected", pairs))
    prior = {
        key(p)
        for d in [source, source / "extra", previous]
        for p in json.loads((d / "bank.json").read_text())
    }
    bank = [c["prompt"] for g in rows for c in g["cases"]]
    if len({key(p) for p in bank} - prior) != len(bank):
        raise ValueError("Repeated prompts")
    review = [c["prompt"] for g in rows if g["role"] == "pool" for c in g["cases"]]
    for title, items in [("pool", review), ("bank", bank)]:
        save(
            out / (title + ".json"),
            sorted(items, key=lambda p: hashlib.sha256(p.encode()).hexdigest()),
        )
    save(
        out / "oracle.json",
        {
            c["prompt"]: c["answer"]
            for g in rows
            if g["role"] == "pool"
            for c in g["cases"]
        },
    )
    save(
        out / "sealed.json",
        [dict(g, role="test", panel=g["role"]) for g in rows if g["role"] != "pool"],
    )
    save(
        out / "inputs.lock",
        {p.name: file_hash(p) for p in [*out.glob("*.json"), clinc]},
    )
    print(Counter(g["role"] for g in rows), len(bank))


if __name__ == "__main__":
    generate(*map(Path, sys.argv[1:]))
