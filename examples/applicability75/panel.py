"""Unseen message families. Write a shuffled input file and a separate answer key."""

import json, random, sys
from pathlib import Path
from lesson import TRAIN, DEV, PAIRS, TERMS, rows
from origami.evolve.applicability75 import _exchange

HELD = rows(
    """
Run this shipment through the standard channel on my account.
Whichever way you usually get it to me will do.
Repeat my standing selection for another order.
No exceptions for this parcel, use the regular method.
The default destination is still correct.
You already have my choice on file. Please use it.
Continue with the delivery arrangement in my profile.
As far as delivery goes, same as always.
No special handling here. Stick with the norm.
Automatically use the preference I saved.
My normal delivery please, even on the holiday.
Proceed as we ordinarily do.
Home was a one-off. Revert to my saved setting now.
Last week was unusual. This shipment goes the regular way.
The word store on the note is an example. My default stands.
I nearly picked the other option. In the end I want the usual.
When I said change, I meant the date only. Keep the saved destination.
Ignore the previous email about the counter and ship as usual.
Switching routes would be a mistake, stay with the standard choice.
The exception expired at noon. Resume normal shipments.
I don't want the alternative, whatever my saved method is works.
Leave the home versus store decision to my existing preference.
Cancel my request to reverse the default. Follow the default.
The old note says shop but my active profile takes precedence.

Give me the opposite of the regular arrangement for once.
Choose the one of the two places that is not on my profile.
Swap out my usual shipping method for its alternative.
For this parcel my saved selection should be inverted.
I want the destination I normally skip.
Do the reverse of whatever you usually do.
Send it to the other of my two locations.
Use the one left when you rule out my default.
Take the saved option and flip it for today.
Switch from the standard channel to its counterpart.
Neither a repeat nor a pause. Pick the other route.
The method on file is the only one to avoid.
I normally pick one of two sites. Route this parcel to the other.
For just one order, act as if I had chosen the opposite setting.
I know my usual location. I want the alternative instead.
Cross off my everyday destination and use what's left.
My default is correct for next week, but today I need its opposite.
Never mind what my profile recommends. Go with the other method.
Keep my account the way it is but reverse this delivery.
The usual plan won't work. Change to the remaining option.
If the default were a switch, toggle it once for this order.
Today I want whichever is not the usual one, home or store.
I decline the location on record. Use the second of the two.
Do exactly the opposite of my saved preference, not of yesterday's exception.

I haven't settled on a delivery method yet.
Stop until I approve a location.
I might choose home, but that's not final.
Let's talk before you decide where to ship.
My profile has two conflicting settings and I need to check.
Unsure whether to switch away from the regular route.
The location in my account has expired. I need to pick another.
Give me an hour to make up my mind.
Either destination is possible. Please confirm before acting.
We haven't agreed where the parcel belongs.
The customer details may belong to someone else. Wait.
My saved delivery choice was cleared today. Ask again.
I wrote home, then store, and can't remember what we agreed.
If I'm working late I'll use the shop. I'll tell you tomorrow.
Yesterday's confirmation was withdrawn. Nothing else is approved.
The store and home notes disagree. Don't rely on either one.
I'd normally repeat my selection, but there's been a mix-up. Check first.
My regular delivery may be fine. Let me verify that.
We have a new address. Don't assume our old choice still works.
Before you use my profile, double-check with me.
My manager said store, I thought house. Neither is confirmed.
Do not process the instruction to use the other option until I sign off.
The default request is only a draft. Wait for approval.
The two of us have different ideas about the destination. Call us.

Is the counter staffed on Sundays?
How many days does delivery normally take?
I need help opening the PDF receipt.
Please explain how the default is chosen.
My bank charged me twice.
What forms of payment do you accept at the shop?
Why did my tracking number disappear?
Can I get a quote for sending a package home?
I need to report a lost item.
Does switching delivery location cost extra?
Your app won't let me log in.
When did my last delivery arrive?
I wrote a review of the store yesterday.
The package was left on a wet doorstep. I want a refund.
What does the word alternative mean on your form?
Print my saved preferences without changing anything.
Can you tell me the history of my account settings?
When do you normally update your catalogue?
The store in my neighborhood has a new sign.
Please translate the phrase send it home into French.
Are there restrictions on what I can sell from home?
Tell me why the email says use the other method.
I work at the counter. How do I update my employee password?
Please remove me from the newsletter.

This shipment should come straight to my home.
Please have the parcel left at my house.
Just bring this item to my doorstep.
Make the residence the drop point for today's package.
I specifically select home for this order.
Use my address for this delivery regardless of what is saved.
The last destination was the store. The next one is home.
Store has been crossed out. Home is final.
I want home rather than store this afternoon.
Send to my house and skip the shop this time.
The counter was the plan until I asked you to use my doorstep.
Home is the instruction. Store is only an example.

The shop is my chosen collection point.
Please set aside my parcel at the store.
This package needs to end up at the branch.
I will come to the counter to get it today.
Route directly to the outlet this morning.
Forget my standing order and use the store.
The next one is store. The last destination was home.
The shop, rather than the house, is where I need this one.
I put home on the form by mistake. Correct it to store.
Home next month. Store for this package.
Avoid my house this time. I'll get it at the shop.
Store is final. Home has been crossed out.
"""
)


def make(dest):
    where = Path(dest)
    where.mkdir(exist_ok=False)
    flip = _exchange(TERMS)

    def key(q):
        return min(q.lower(), flip(q).lower())

    assert not set(map(key, HELD)) & set(map(key, [*TRAIN, *DEV]))
    assert len(HELD) == 120
    pairs = [(q, PAIRS.index(v)) for q, v in HELD.items()]
    random.Random(7551).shuffle(pairs)
    (where / "requests.json").write_text(json.dumps([q for q, v in pairs]))
    (where / "answers.json").write_text(json.dumps([v for q, v in pairs]))
    print(
        "messages", len(pairs), "independent exchange groups", len(set(map(key, HELD)))
    )


if __name__ == "__main__":
    make(sys.argv[1])
