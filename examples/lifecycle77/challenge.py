"""Held wording families. Only the test generator and grader need this file."""

import random, json, sys
from pathlib import Path
from lesson import LABELS, TERMS, DEV, TRAIN
from origami.evolve.applicability75 import _exchange

# One new phrasing per operation per family. Literal choice words are reflected.
TEXT = [
    """Send to the * just this once, no repeat.
For the current parcel alone, use the *.
I need one special delivery to the * and then my saved plan.
Only on this run, leave it at the *.
One shipment at the *, nothing should be remembered.
This box is bound for the * as a single exception.
Please try the * for today alone.
I'd like the * this once without adjusting my profile.
It's a one-off at the * for this order.
Choose the * for today's job and revert straight afterwards.
Let this package go to the * but not the next one.
Don't save this. For the current delivery use the *.""",
    """Send this and the following order to the *, then stop.
For this purchase and one more only, choose the *.
I need a two-shipment exception at the * starting now.
This run and the next at the *. Then cancel the exception.
Make two deliveries to the * including today's, no more.
This box and the following box should go to the * only.
Use the * twice, after that back to my saved choice.
I'd like the * for today plus one subsequent order.
It's a two-order trial at the *, including this one.
Choose the * twice in succession then restore my settings.
Let this package and the next go to the *, not the third.
Don't save this. For two deliveries starting here use the *.""",
    """Send everything to the * beginning right away.
For all parcels including the current one use the *.
I now need the * as the standard delivery site.
On this run and every later run use the *.
Make the * my permanent delivery preference effective now.
This box and all future boxes should go to the *.
I am moving permanently to the * for deliveries today.
I'd like the * today and as my default going forward.
It's a lasting switch to the * starting with this order.
Save the * as my regular choice and apply it immediately.
Let all my shipments go to the * starting with this package.
Do save this. The * is my new normal as of now.""",
    """Send everything to the * beginning with the order after this.
For all parcels after the current one use the *.
I need the * as the new standard starting next order.
After this run always use the *.
Make the * permanent, but wait until the next order.
This box as usual. All later boxes to the *.
I'm moving permanently to the * for deliveries after today.
I'd like the * as my default only once this order is done.
It's a lasting switch to the * starting with the following order.
Save the * as my regular choice effective next shipment.
Let all my shipments after this package go to the *.
Leave this one alone. Starting next time my new normal is the *.""",
    """Use the ordinary method on file.
Proceed with my usual arrangements.
Same delivery setup as usual thanks.
Nothing special. Follow my profile.
No changes are needed to my current choice.
Give me my normal destination.
Please stick to the standard choice on my account.
I want what I normally get.
Go ahead as previously arranged.
As recorded in my preferences please.
The ordinary shipping instructions still stand.
Use my current saved option today.""",
    """I don't know which note is final. Check first.
Please pause until I confirm the destination.
I haven't decided which instruction to withdraw.
The changes are in conflict. Ask before sending.
Could you double-check? I'm not sure of the new rule.
One of those two exceptions is wrong but I can't say which.
Don't act. I need to confirm what I meant.
I might undo one of the updates later. Wait.
Which method did I agree to? Don't ship yet.
Both messages seem current and they disagree.
I forgot whether I made that temporary. Can we check?
Wait until you hear back about which change is real.""",
    """Can you email a copy of my invoice?
What did I pay for shipping?
Do you offer insurance?
The outer packaging is wet.
How do I edit the contact number?
The receipt shows the wrong tax rate.
Can I get a replacement box?
How late are you open on Fridays?
I can't access my orders online.
Has my card been charged?
Where do I find the return form?
Please tell me the tracking code.""",
    """Retract the earlier of the two exceptions.
The first temporary change should be voided.
Strike the oldest one-off direction.
Please forget my initial special request.
Remove the older temporary change from the list.
Revoke exception number one please.
Undo my first one-off instruction.
Cancel whichever exception I gave you first.
Only cancel the first temporary override.
I withdraw the earlier special delivery request.
Keep the newer one-off, discard the older one.
It's the first exception that I want gone.""",
    """Retract the later of the two exceptions.
The second temporary change should be voided.
Strike the newest one-off direction.
Please forget my most recent special request.
Remove the newer temporary change from the list.
Revoke exception number two please.
Undo my last one-off instruction.
Cancel whichever exception I gave you last.
Only cancel the last temporary override.
I withdraw the later special delivery request.
Keep the older one-off, discard the newer one.
It's the last exception that I want gone.""",
    """Retract my last permanent amendment.
The new default should be voided.
Strike the newest standing direction.
Please forget the recent update to my saved preference.
Remove my most recent permanent change.
Revoke the updated default destination please.
Undo that latest profile update.
Cancel the standing change I just gave you.
Only cancel the latest permanent override.
I withdraw my last request to change my default.
Discard the new saved choice and restore the previous one.
It's the last permanent update that I want gone.""",
]


def panel():
    seen = set()
    swap = _exchange(TERMS)

    def key(q):
        return min(q.casefold(), swap(q).casefold())

    for q in [*TRAIN, *DEV]:
        seen.add(key(q))
    records = []
    for j, text in enumerate(TEXT):
        assert len(text.splitlines()) == 12
        for i, line in enumerate(text.splitlines()):
            q = line.replace("*", TERMS[i % 5][0])
            assert key(q) not in seen, q
            seen.add(key(q))
            if j < 4:
                records.extend([(q, i, 2 * j), (swap(q), i, 2 * j + 1)])
            else:
                records.append((q, i, j + 4))
    random.Random(7701).shuffle(records)
    return records


if __name__ == "__main__":
    p = Path(sys.argv[1])
    p.mkdir(exist_ok=False)
    rows = panel()
    (p / "messages.json").write_text(json.dumps([r[0] for r in rows]))
    (p / "key.json").write_text(json.dumps([r[1:] for r in rows]))
