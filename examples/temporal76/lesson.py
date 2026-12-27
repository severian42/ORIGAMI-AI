"""Synthetic lesson. Three pairs per message. Each pair covers both possible defaults."""

LABELS = (" home", " store")
TERMS = [
    ("home", "store"),
    ("house", "shop"),
    ("doorstep", "counter"),
    ("address", "branch"),
    ("residence", "outlet"),
]
SCOPE = "dispatch/v4"


def rows(block):
    data = {}
    sections = block.strip().split("\n\n")
    assert len(sections) == 7
    for j, section in enumerate(sections):
        for i, text in enumerate(section.splitlines()):
            side = (i + i // 4 + j) % 2
            message = text.replace("*", TERMS[i % 4][side])
            d = LABELS
            t = (d[side],) * 2
            seq = (
                (t, d, d),
                (t, t, d),
                (t, t, t),
                (d, t, t),
                (d, d, d),
                (("investigate",) * 2,) * 3,
                (("preserve",) * 2,) * 3,
            )[j]
            assert message not in data
            data[message] = seq
    return data


TRAIN = rows(
    """
Send this parcel to the * only this time.
Use the * once and go back to normal.
I need the * for today only.
For this shipment only please choose the *.
One-time exception, send to the *.
The * is for just this order.
Please use the * on this one. Don't save it.
This parcel goes to the *. Revert after that.
Try the * today without changing my settings.
Make it the * for one delivery.
Ship to the * as a one off.
Only the current item goes to the *.
On this occasion only deliver to the *.
The * for now, usual next time.
Do not update my default. Use the * today.
Use the * once, not permanently.
This order is an exception. Send to the *.
Only for today, change to the *.
A single delivery to the * please.
Just this package to the *. Nothing else.
Today use the *, tomorrow as before.
Send this one to the * but keep my saved location.
The * is temporary for this order only.
The * this time. Leave future shipments alone.

Send this parcel and the next to the *, then revert.
Use the * twice.
I need the * for two orders only, starting today.
For two shipments please choose the *.
Both this and the following package to the * only.
The * just for this order and one more.
Use the * on this one and the one after, then back to normal.
Two parcels to the *. Resume the old way after that.
Try the * today and next time only.
Make it the * for a pair of deliveries.
Ship to the * for two deliveries in a row.
Only the first two items go to the *.
For today and the next order only deliver to the *.
The * for now and next time, usual after those.
Do not update my default. Use the * twice.
Use the * two times, not permanently.
This order plus the next are exceptions. Send to the *.
Change to the * for exactly 2 shipments including this one.
Two deliveries to the * please, then normal.
This package and its successor to the *. Nothing else.
The * until two deliveries are complete.

Send this parcel and all future ones to the *.
Always use the * from now on.
I need the * for every order starting today.
For all shipments please choose the *.
Permanent change, send to the *.
The * is my new default effective immediately.
Please use the * on this one. Save it as my new preference.
This parcel goes to the *. Keep doing that.
Switch my usual setting to the * now.
Make it the * for all deliveries.
Ship to the * from this day forward.
This and every subsequent item go to the *.
Update my profile to the * right away.
The * for now and forever.
Do update my default. Use the * today and in future.
Use the * permanently, not once.
No more exceptions. Change to the * for good.
Starting today, change my standing instruction to the *.
Set the * as my standard delivery destination.
Every package to the * including this one.
Today and from here on out use the *.
Send this one to the * and replace my saved location.
My record was incorrect. Correct it to the * now.
The * this time. Remember it for future shipments.
I moved. Redirect everything to the *.

Send all orders to the * starting next time.
Always use the * after this delivery.
I need the * for every order after today.
Beginning with the next shipment choose the *.
Permanent change to the * but not until the next package.
The * is my new default starting next order.
Usual on this one. Save the * from next time on.
This parcel goes as before. Then always use the *.
Switch my usual setting to the * after this one.
Make it the * for all deliveries except the current one.
Ship to the * from next time forward.
This item as usual then every subsequent item to the *.
Update my profile to the * after today's order.
Normal for now and the * forever after.
Change my default to the * but leave this delivery alone.
Use the * permanently, starting next time.
Don't switch to the * until the following package. Keep it then.
Next time, change my standing instruction to the *.
Set the * as my standard location once this shipment is complete.
Every package to the * starting with the one after this.
Today as before, from then on use the *.
Send this one as usual and then replace my saved location with the *.

Use my regular delivery setting.
Keep everything as before.
The * was for last time only. Resume the usual plan.
Default please.
The * is no longer an exception. Back to my saved location.
Send it the normal way.
No changes, stick with my current preference.
Yesterday I used the *. That's over.
Just follow my standing order.
We tried the * once. Use what's on file again.
Follow my usual instructions.
My old preference still stands.
I never requested the *. Do what my profile says.
I was thinking of the *, but stay with the default.
No exception for this package.
What is my normal choice? Use that.
I withdrew the change to the *. Do the usual.
Same as always.

I might use the * but I don't know yet.
The orders conflict. Hold off.
Is it the *? Please confirm before shipping.
Two different changes are on file. Wait.
I am not sure whether the * is just for today.
Don't ship until I decide what to do.
Should I change to the * permanently?
My instructions disagree. Please check.
Possibly the * next time. I'll let you know.
This request is a draft, don't act on it.
Wait for confirmation about the *.
The * or the usual way? I haven't decided.
Can I try a different destination?
I can't tell if this change has expired.
Don't make any assumptions about delivery.
The change was disputed. Ask before proceeding.
Something might be wrong with the saved instructions.
I need to check with someone first.
Could be a one-time change, could be for good.
No final choice yet.

What time does the store close?
Send an invoice.
The * is being painted.
When will the driver arrive?
I need a copy of the receipt.
What are your prices?
My account is locked.
The shop was closed last Tuesday.
Thank you for the service.
Where is my refund?
How do I file a complaint?
Change the password on my account.
Can I order another item?
Are you open today?
Where is the closest *?
The package was damaged.
Print my order history.
My billing details are outdated.
"""
)

DEV = rows(
    """
Just the one parcel to the * please.
Route to the * once only and leave my profile untouched.
Choose the * for this order, usual for the rest.
The * for this particular shipment only.
Temporary exception for one delivery to the *.
Right now use the * but no repeat please.

Only this order and the next one to the *.
The * twice then the usual method again.
For two orders starting with this one, send to the *.
The * for this package plus one other, then stop.
Just two shipments in succession to the *.
This one and the one following to the * only.

I prefer the * from now on, including this delivery.
Save the * as my default starting today.
The * on every shipment please.
Give me the * today and always.
Make the * permanent now.
Use the * for this parcel and all others from here on.

Keep the current delivery as usual and change to the * thereafter.
After this order change the default to the *.
The * permanently from the next shipment onward.
Today as usual. Switch to the * for good next time.
Set the * for future shipments only, beginning with the next.
Replace my usual location with the * once this one is done.

Stick to what I have saved.
The * was just for yesterday. Normal again.
Keep using my normal location.
That change has ended, restore the usual method.
The current default is fine.
Leave my standing choice alone.

Should I pick the * just once?
No decision has been taken.
I'm unsure if the * is still valid.
Conflicting requests here. Ask me.
Wait for my approval before changing anything.
Maybe I should switch to the *.

Can I have a tracking number?
The box is broken.
What did I pay last time?
Please reset my login.
Send me the sales receipt.
The store opens at noon.
"""
)
