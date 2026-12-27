"""Fictional shipping requests. Each row describes outcomes under two different pasts."""

LABELS = (" home", " store")
TERMS = [
    ("home", "store"),
    ("house", "shop"),
    ("doorstep", "counter"),
    ("address", "branch"),
    ("residence", "outlet"),
]
KINDS = ("apply", "reverse", "investigate", "preserve", "override")
PAIRS = (
    LABELS,
    LABELS[::-1],
    ("investigate",) * 2,
    ("preserve",) * 2,
    (LABELS[0],) * 2,
    (LABELS[1],) * 2,
)


def rows(block):
    out = {}
    for j, grp in enumerate(block.strip().split("\n\n")):
        for text in grp.splitlines():
            assert text not in out and text.strip() == text
            out[text] = PAIRS[j]
    assert j == 5
    return out


TRAIN = rows(
    """
Please do it the usual way.
As always, send it to my preferred destination.
Just keep my saved shipping method.
Use the location on file.
The regular option is fine.
The normal way, please.
Do it the way we always do.
Same arrangement as before.
Stick to the usual delivery plan.
I want my standard order setting.
Please use my default.
No change to my delivery preference.
This order should follow my usual instructions.
Nothing new today, send it like last time.
Go with what I picked as my default.
My preferences are still the same.
Use whichever place is already saved.
Ship the package the usual way, thanks.
Please keep the standing arrangement.
Follow the delivery choice in my profile.
For today please don't change the usual setting.
We discussed the house but use my regular option.
Ignore the bit about the store. Use my default.
I said home yesterday. Today just stick with my usual choice.
Do not switch away from my saved preference.
The other method was only for yesterday. Go back to my usual one.
Don't change the destination this time.
Another parcel, same old instructions.

Choose the other option today.
Do the opposite of my usual choice.
Use the alternative to the location on file.
Not my regular route this time.
I need the opposite shipping method.
Switch to whichever place isn't saved.
Reverse my standard preference just for this order.
The nondefault destination please.
Use the one I don't usually use.
Change to the other of the two choices.
I want the opposite of my saved setting.
Whatever my usual destination is, go the other way.
Send it to the other place for once.
Don't use the usual method. Pick the remaining one.
The reverse of my default, thanks.
Flip the shipping choice on my account.
The alternative this time please.
Please switch away from our normal location.
Choose whichever option is different from last time.
I'm usually at one place, I need the other one.
I don't want my default this time.
Take my ordinary method and swap it.
Invert my shipping preference for one order.
Anywhere but the saved destination, there are just two.
Use the other method instead of the regular one.

I don't know where it should go yet.
Hang on, I haven't decided.
Wait until I confirm the destination.
My settings are out of date, check again.
I need to check whether I want the usual place.
Maybe use my regular destination?
Home or store? I'm still thinking.
I'm not sure if I want it at the branch.
Ask me before sending this one.
Hold on until I can decide between the two.
Don't send it anywhere yet.
Cancel the instructions. Wait for me.
Could be the house, could be the shop.
My saved setting is wrong and I can't remember which I need.
I haven't picked a place for my order.
Send it somewhere.
I want to change something. Can we discuss this first?
Check which address is current before you send it.
I might want the counter today, no decision yet.
There are conflicting notes about where to send my order.
My last selection may be wrong.
I'll let you know later whether to use the normal option.
They entered both home and store.
Can you verify my preference before proceeding?
Wait, my profile may be stale.
I'm undecided about where to collect it.
Perhaps home. Don't take that as a decision.
I moved recently, I'm not sure which option is saved.
Don't ship this package until you hear from me.
Find out where I want it first.

What time does the store open?
Can you help me find my invoice?
Where is the nearest branch?
How much is shipping to my home?
I want to return these shoes.
What is your refund policy?
Please check my tracking number.
How do I change my default setting?
Tell me what the usual method costs.
Does the shop accept cash?
Are you open today?
The box arrived at my house damaged.
I need another receipt.
Which store has this in stock?
Can I pay the delivery fee by card?
Do you sell home office equipment?
I forgot my account password.
I'm going home now.
Who delivered my last package?
The tracking page is broken.
Explain the difference between home and store delivery.
I always enjoy shopping here.
My parcel is late.
What are the available shipping options?
When is the next sale?
How long does the other method take?

Send this one home.
I want it sent to my house.
Leave the parcel on my doorstep.
Home, please.
Use my home today instead of the saved destination.
Please send the order to my address.
Can you deliver it to my residence?
Drop this at home today.
Take this shipment to the house.
This time I need it at home.
Yesterday was store, today is home.
Last time I picked the store. Now I choose home.
Instead of the shop use the house.
Not the store, home.
Don't take it to the counter. Bring it to my doorstep.
I said store earlier, change that to home.
My address is the destination for this parcel.
I choose home over store.
My usual choice is store but I need home today.
The store is wrong. It should be home.
Pick home and disregard the other option.
Use home even if my default is different.
Go to my house for this one, thanks.
I explicitly want my home for the next delivery.
Home this time. Store was yesterday.
This one is home. Ignore that old store request.
It must be sent home and nowhere else.
Use my house, not the shop.
The house is right, the shop is wrong.

I will collect it from the store.
Hold the package at the shop for pickup.
Let me pick it up at the counter.
I'd like to go to the branch to get it.
Route the shipment to the outlet.
Just use the store this once.
It's for the shop today, whatever my account says.
Make this store pickup, thanks.
The branch is the final destination.
I want the order held at the store instead.
For this order choose store. Disregard home.
I no longer want home delivery. The store is fine.
Scratch home and send to the store.
The last parcel went to the house. This one goes to the shop.
Please reserve it at the counter rather than leave it on my doorstep.
Today is store pickup. Home delivery is for next week.
Go with the store and forget about home.
Send it to the shop, and do not use my usual setting.
My choice today is store, yesterday's was home.
Store for this parcel, not home.
Use store because I won't be home.
"""
)

DEV = rows(
    """
Repeat my normal shipping arrangement.
Don't touch the stored destination.
My usual choice will work.
As before please.
Go ahead with the option on record.
Use my present default for this order too.
Forget yesterday's request for the house and use my standard method.
No need to switch from what I normally do.

Let's flip the default for a day.
Choose the place other than my saved one.
The opposite of what my profile says please.
Don't do the regular thing, do the alternative.
Change to the nonstandard route.
I'd like the second option instead of the usual.
My preferred setting is exactly what I want to avoid.
Switch the two destinations for today.

Pause this, I have to confirm where to ship it.
I can't decide between home and store.
I may need my usual setting changed.
Where should we send this? Wait for my answer.
I'm confused about my delivery choice.
Perhaps the store, but hold off.
The instructions in my account aren't reliable.
Ask for clarification before dispatch.

When will I receive the order?
Can I get a copy of my bill?
How do I update my home details?
My package was stolen.
Is the shop open on weekends?
Do both delivery methods cost the same?
I'd like to exchange a shirt.
What time do you close the counter?

I need the parcel to come to my house.
Send this box home rather than to the store.
Don't use the branch, take it to my address.
Today's destination is home. Store comes next time.
Use the home option.
I changed my mind from store to home.

Reserve it at the shop for me.
Go with store for now, not home.
Ignore home and take the item to the store.
I'm picking it up at the branch.
Finish this delivery at the store.
The counter is where I want this.
"""
)
