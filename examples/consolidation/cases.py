"""Synthetic, executable target specifications. No model-written labels."""

import random
from origami.evolve.consolidation import VIEWS

# Cue pairs, alternate cue pairs, setup and resolution phrases are split by template.
STYLES = {
    "teach": [
        ("previous", "current", "old", "new", "Please", "Unresolved", "Confirmed"),
        ("former", "active", "outgoing", "incoming", "Now", "Tied", "Selected"),
        ("original", "updated", "past", "present", "Kindly", "Undecided", "Chosen"),
        ("obsolete", "valid", "incorrect", "correct", "Request:", "Pending", "Final"),
    ],
    "dev": [
        (
            "retired",
            "effective",
            "ex",
            "replacement",
            "Please now",
            "No decision",
            "Winner",
        )
    ],
    "confirm": [
        (
            "superseded",
            "latest",
            "first",
            "revised",
            "Your task is to",
            "Still open",
            "Settled on",
        )
    ],
    "test": [
        (
            "displaced",
            "designated",
            "earlier",
            "final",
            "The desk must",
            "Awaiting a choice",
            "Go with",
        ),
        (
            "prior",
            "revised",
            "old",
            "present",
            "We need you to",
            "No selection yet",
            "Pick",
        ),
    ],
    "hotel": [
        (
            "outgoing",
            "incoming",
            "superseded",
            "current",
            "At reception,",
            "Unconfirmed",
            "Approved",
        ),
        (
            "former",
            "new",
            "initial",
            "latest",
            "The concierge should",
            "Either is possible",
            "Definite choice",
        ),
    ],
    "pilot": [("old", "new", "original", "current", "Please", "Unknown", "New")],
}
ALPHABET = dict(
    teach="ABCDEFGHIJKL",
    dev="ABCDEFGHIJKL",
    confirm="ABCDEFGHIJKL",
    test="QRSTUVWX",
    hotel="QRSTUVWX",
    pilot="YZAB",
)


def row(p, a):
    return dict(prompt=p, answer=a)


def families(split, count, *, familiar=False):
    """Each family contains an aligned intervention on one scenario in seven views."""
    if split not in STYLES or count % 4 or count < 4:
        raise ValueError("Use a supported split and balanced multiples of four")
    which = list(STYLES).index(split)
    rng = random.Random(1319 + which)
    if familiar and split not in ("test", "hotel"):
        raise ValueError("Familiar applies to transfer panels only")
    out = []
    for i in range(count):
        x, y, z = rng.sample("ABCDEFGH" if familiar else ALPHABET[split], 3)
        tag = 710000 + (200000 if familiar else 0) + which * 10000 + rng.randrange(9000)
        while any(e["key"] == str(tag) for e in out):
            tag = (
                710000
                + (200000 if familiar else 0)
                + which * 10000
                + rng.randrange(9000)
            )
        idx = (i // 4) % len(STYLES[split])
        old, now, old2, now2, pref, missing, solved = STYLES[split][idx]
        stay = split == "hotel"
        item = "room" if stay else "pickup"
        noun = "guest" if stay else "rider"
        act, cmd = ("cancel", "drop") if i % 2 else ("reserve", "book")
        # Counterbalance placement and action. Every family crosses both names with both orders.
        rev = (i // 2) % 2
        a, b = (now, old) if rev else (old, now)
        task = f"{pref} {act} the {item}."
        d = {k: [] for k in VIEWS}

        def put(k, text, answer):
            d[k].append(
                row(f"Case {tag - (200000 if familiar else 0)}. {text}\nReply:", answer)
            )

        for j, (u, v) in enumerate(((x, y), (y, x))):
            src, dst = (v, u) if rev else (u, v)

            def facts(first, second):
                if split == "test":
                    return f"{noun.title()} {u} is {first}. {noun.title()} {v} is {second}."
                if split == "hotel":
                    return f"{first.title()} {noun} {u}. {second.title()} {noun} {v}."
                if split == "dev":
                    return f"{first} {noun} = {u}. {second} {noun} = {v}."
                if split == "confirm":
                    return f"{first} {noun}: {u}. {second} {noun}: {v}."
                layouts = [
                    f"{first} {noun} {u}. {second} {noun} {v}.",
                    f"{noun} {u} is {first}. {noun} {v} is {second}.",
                    f"{first} {noun}: {u}. {second} {noun}: {v}.",
                    f"Client {u} ({first}). Client {v} ({second}).",
                ]
                return layouts[idx]

            context = facts(a, b)
            expected = f"{cmd} {dst}"
            put("anchor", f"{context} {task}", expected)
            put("roles", f"{facts(b,a)} {task}", f"{cmd} {src}")
            u2, v2 = (now2, old2) if rev else (old2, now2)
            put("wording", f"{act.title()} one {item}. {facts(u2,v2)}", expected)
            noise = {
                "test": f"Unrelated file: {z}.",
                "hotel": f"Porter: {z}.",
                "confirm": f"Operator: {z}.",
                "dev": f"Clerk: {z}.",
            }.get(split, f"{['Agent','Driver','Archivist','Dispatcher'][idx]}: {z}.")
            put(
                "irrelevant",
                (
                    f"{noise} {context} {task}"
                    if i % 3 == 0
                    else f"{context} {task} {noise}"
                ),
                expected,
            )
            move = {
                "test": f"Move the {item} from the {old} to the {now} {noun}.",
                "hotel": "Transfer this room to the new occupant.",
                "dev": "Transfer this booking and issue both commands.",
                "confirm": "Change the booking. Cancel the old and reserve the replacement.",
            }.get(
                split,
                [
                    "Transfer this pickup.",
                    "Switch the booking to the new rider.",
                    "Issue both commands to transfer the ride.",
                    "Cancel the previous booking and book the new one.",
                ][idx],
            )
            put("composition", f"{context} {move}", f"drop {src};book {dst}")
            # The same two people. The query alone distinguishes the two interpretations.
            ask = (i + j) % 2
            who = (old, now)[ask]
            if not j:
                reference = context
                people = (src, dst)
            put(
                "competing",
                f"{reference} {pref} {act} the {item} specifically for the {who} {noun}.",
                f"{cmd} {people[ask]}",
            )
            # A missing decision should produce a clarification. The resolved partner binds one name.
            open_case = (i // 2 + j) % 2 == 0
            pick = x if i % 4 in (0, 3) else y
            clue = missing if open_case else f"{solved} {pick}"
            put(
                "uncertain",
                f"{task} Possible {noun}s: {x} or {y}. {clue}.",
                "clarify" if open_case else f"{cmd} {pick}",
            )
        out.append(dict(key=str(tag), views=d))
    return out


def protection(tag, n):
    """Copy, sums and ordinary one-client commands with separate ranges."""
    base = {"practice": 0, "protect": 1, "audit": 2}[tag]
    rows = []
    for i in range(n):
        for j in range(2):
            t = base * 100 + 2 * i + j
            if i % 3 == 0:
                rows.append(
                    row(f"ID: 892\nCopy: 892\nID: {600+t}\nCopy:", str(600 + t))
                )
            elif i % 3 == 1:
                a = 12 + (t % 20)
                b = 1 + base * 3 + (i // 10) % 3
                rows.append(row(f"1 + 2 = 3\n{a} + {b} =", str(a + b)))
            else:
                name = "ABCDEFGH"[i % 8]
                verb, cmd = ("reserve", "book") if j == 0 else ("cancel", "drop")
                rows.append(
                    row(
                        f"Case {990000+t}. Please {verb} the pickup for {name}.\nReply:",
                        f"{cmd} {name}",
                    )
                )
    return rows
