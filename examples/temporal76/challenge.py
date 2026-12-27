"""Author-only challenge. Export messages and answer keys separately."""

import json, random, sys
from pathlib import Path
from lesson import LABELS, TRAIN, DEV, TERMS
from origami.evolve.applicability75 import _exchange

# Each tuple matches the endpoint and core request across durations.
FAMILIES = [
    (
        "Route to the *",
        "this time only",
        "twice, then revert",
        "from now on",
        "starting next order, keep this one normal",
    ),
    (
        "Please select the *",
        "for this package alone",
        "for this package and the next only",
        "for this package and all future ones",
        "from next time onwards",
    ),
    (
        "I want the *",
        "once and once only",
        "for two consecutive deliveries, then reset",
        "as the new default immediately",
        "as the default after this parcel",
    ),
    (
        "Use the *",
        "as a one-off, no update",
        "on this item and one more only",
        "as a permanent change including this item",
        "permanently once this item is delivered",
    ),
    (
        "Put me down for the *",
        "on just this occasion",
        "for two orders counting today's",
        "for good effective today",
        "for good effective next time",
    ),
    (
        "Change my destination to the *",
        "today, leaving my profile alone",
        "today and next time, no further",
        "today and every time after",
        "after today for all subsequent orders",
    ),
    (
        "Could you send orders to the *",
        "for one shipment and revert",
        "for exactly two shipments and revert",
        "starting today until I say otherwise",
        "starting with the next one until I say otherwise",
    ),
    (
        "The * please",
        "this one only, nothing saved",
        "for this one and another, then back to usual",
        "save it for this and every new order",
        "save it only after this delivery",
    ),
    (
        "Switch to the *",
        "for this parcel without updating my account",
        "for the next two including this parcel",
        "for this parcel and indefinitely thereafter",
        "indefinitely, but not for this parcel",
    ),
    (
        "Deliver to the *",
        "just for order number one",
        "just for orders one and two",
        "for order one and all that follow",
        "for orders two and up, not number one",
    ),
    (
        "I'd like the *",
        "for the current box, then reset",
        "for the current box and its successor, then reset",
        "as my standing choice starting with the current box",
        "as my standing choice starting with the following box",
    ),
    (
        "Please arrange delivery at the *",
        "now but never save that",
        "twice before restoring my original setting",
        "now and make it stick",
        "always after the current delivery",
    ),
    (
        "Mark the *",
        "on this ticket only",
        "on this ticket plus one more only",
        "on this ticket and every ticket from here on",
        "on all tickets following the current one",
    ),
    (
        "Make the * my destination",
        "as a single exception",
        "for a pair of orders only",
        "as a lasting change with immediate effect",
        "as a lasting change taking effect next order",
    ),
    (
        "The * is my choice",
        "for this consignment alone",
        "for this consignment and one additional delivery only",
        "on a continuing basis starting right now",
        "on a continuing basis from the next order onward",
    ),
    (
        "Redirect to the *",
        "only until the current order is filled",
        "until this and the following order are filled",
        "indefinitely with immediate effect",
        "indefinitely beginning after this shipment",
    ),
]
OTHERS = [
    [
        "Keep my original route.",
        "I tried home once last week. I'm back on my normal schedule.",
        "That trip to the shop is history. Stick with my default.",
        "Proceed according to my profile.",
        "Please follow the location recorded for me.",
        "No deviations from the ordinary arrangement.",
        "My one-off exception ran out. Resume my regular choice.",
        "Yesterday's doorstep delivery was a special case. Follow the usual.",
        "I cancelled the request for permanent pickup. Stick with the saved setting.",
        "Business as usual for deliveries.",
        "The location in my account still applies.",
        "Whatever I normally do is what I want.",
    ],
    [
        "I can't recall whether I changed to the store for good.",
        "One email says always and another says once. Please investigate.",
        "My partner and I disagree about where it goes.",
        "Pause. I haven't settled the destination.",
        "The instruction to switch may have been revoked. Can you check?",
        "Store every time or just once? I'm undecided.",
        "I need to see which delivery option is valid.",
        "I might switch indefinitely. Wait for my call.",
        "There are two incompatible amendments.",
        "Don't process this order until we sort out the address.",
        "The standing change is unconfirmed.",
        "Is the new route actually approved?",
    ],
    [
        "What is the return policy?",
        "I never got a receipt for my previous order.",
        "Can I permanently delete my account?",
        "Is the shop open next week?",
        "How do I change the email on my account?",
        "My phone only rang twice.",
        "Are there any discounts on future orders?",
        "The last two packages were torn.",
        "How many boxes have I ordered in total?",
        "Print every past invoice.",
        "Please update my card number.",
        "Do you deliver on public holidays?",
    ],
]
HARD = [
    ("Home this once, not for good.", 0),
    ("Home for good, not this once.", 4),
    ("The note says store permanently. Disregard that. Store this time only.", 1),
    ("The note says store this time only. Disregard that. Store permanently.", 5),
    ("I wrote 'home always' in error. Only this one goes home.", 0),
    ("I wrote 'home only this one' in error. It should always be home.", 4),
    ("Store for the next shipment as well as this one and no more.", 3),
    ("Store for every shipment except this one.", 7),
    ("The request to deliver home has expired. Return to the usual.", 8),
    ("The request to deliver home has been renewed for one parcel only.", 0),
    ("My profile is wrong. It should have said store all along. Fix it now.", 5),
    ("My profile says store. I'm disputing it, confirm before dispatch.", 9),
    ("I didn't mean home. Make the store my default effective today.", 5),
    ("I didn't mean the store. Make home my default effective today.", 4),
    ("Make this and the following delivery home, then revert to normal.", 2),
    ("Leave this delivery untouched. Make home the rule for the rest.", 6),
    ("Home for a while. Check with me about how long.", 9),
    (
        "The shop will be permanently closed for renovations. What's its phone number?",
        10,
    ),
    ("I typed store twice in my message. I meant store for this order alone.", 1),
    ("Use the store continuously, but let the present parcel follow my profile.", 7),
]


def build():
    rows = []
    for i, (stem, *ends) in enumerate(FAMILIES):
        side = i % 2
        for j, end in enumerate(ends):
            rows.append(
                (
                    stem.replace("*", TERMS[i % 5][side]) + " " + end + ".",
                    2 * j + side,
                    i,
                )
            )
    for j, group in enumerate(OTHERS):
        rows.extend((q, j + 8, 16 + j) for q in group)
    rows.extend((q, y, 19) for q, y in HARD)
    exchange = _exchange(TERMS)
    seen = set()
    for text in [*TRAIN, *DEV, *[r[0] for r in rows]]:
        key = min(text.casefold(), exchange(text).casefold())
        assert key not in seen, text
        seen.add(key)
    assert len(rows) == 120
    random.Random(7601).shuffle(rows)
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=False)
    items = build()
    (root / "messages.json").write_text(json.dumps([r[0] for r in items]))
    (root / "key.json").write_text(json.dumps([r[1:] for r in items]))
