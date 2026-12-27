"""Second round on fresh requests. The earlier 120 items are now feedback only."""

from pathlib import Path
import sys, random, time, json
from lesson import TRAIN, DEV, TERMS, LABELS, PAIRS, rows
from panel import HELD
from origami import EvidenceSkill, ApplicabilityRouter

NEXT = rows(
    """
Standard dispatch for this one as well, thanks.
Let's keep the choice I already have.
That different location was temporary. Back to normal please.
It's a repeat order in every respect, shipping included.
Keep using my account preference until further notice.
I saw the bit about the shop but I still want my usual method.
Deliver as specified in my active profile.
The special instruction was for Saturday. Resume regular delivery.
For this week the standing choice wins over yesterday's message.
The home request is cancelled. Stick to my saved location.
My address changed, my preferred method didn't. Keep that method.
Like the last regular order, no switch this time.
Disregard the idea of swapping and just use my default destination.
Earlier I asked for the other method but now the ordinary one is best.
Remember the routine we have? Do that again.
Please handle this in the customary fashion.

Turn the normal arrangement on its head this time.
Pick whichever destination is not marked preferred.
For today's shipment make the reverse selection.
Keep the default for the future but use its opposite now.
Choose the alternate location instead of the standard one.
I'm opting out of my usual route. Use the other one.
In my profile one place is the default. I want the remaining place.
Swap the two choices for this order alone.
Use the option I normally wouldn't select.
I want my usual destination excluded, so go with the other.
Take the location on file out of consideration. Send to the remaining site.
Send it the way I don't normally get it.
Which of the two choices would be the opposite of the one saved for me?
This time invert the existing choice in my account.
Which destination should I avoid to leave my normal choice unchanged?
Not the route I use every day. Go with the only alternative.

The saved instructions expired. Let me contact you first.
I'm not certain which place is free. Hold tight.
There's a dispute over this order, please check the destination.
Let's not commit to a method until I hear back.
My new profile is incomplete. Wait to ship.
Let me confirm if I'm going to be home.
Both options are marked preferred and I haven't fixed that.
I have no reliable default. Can you ask before proceeding?
I could pick the store but I may change my mind.
The instruction to switch isn't approved. Pause all deliveries.
I'm still weighing up the house and the shop.
Please get my approval before using the regular method.
Home if I leave work early, otherwise store. Wait for my update.
We are between houses and haven't agreed about deliveries yet.
Please stop, I think the account information is stale.
There was an error in my preference form. Don't guess.

Is there an extra fee for the alternate service?
Can I see a list of previous shipping locations?
Does the store have a ramp?
Please email a breakdown of this charge.
Which driver made yesterday's delivery?
The parcel on my doorstep is addressed to the wrong person.
I found a bug in the preference menu.
What is your exchange rate?
Explain what the phrase use my usual means.
When does the branch close for the holidays?
How do I disable the standard shipping option?
How much notice do you need before a change?
Can you display my saved destination history?
My payment went through twice at the shop.
I was told you have a home furnishings sale.
I'm filing a complaint about the outlet.

Drop this box off at my residence today.
Today's order needs to go home even if my preference says store.
Store was yesterday's destination. The current shipment is home.
I checked store in error, mark home as correct instead.
The place to leave this one is my doorstep.
Ignore the shop note. Our house is the right place.
For the next parcel let's use home.
Please dispatch to my address rather than the branch.

Make it a pickup from the local store.
I select the counter for the coming delivery.
My house isn't available so use the shop.
The store is the new choice for this parcel only.
Disregard my usual method. It's going to the branch.
Yesterday I wrote home. Make the correction to store please.
Address is fine for next month, branch is correct for now.
At the shop please, even though home is my saved choice.
"""
)


def run(model, folder, room):
    p = Path(folder)
    room = Path(room)
    initial = json.loads((p / "gate.json").read_text())
    courses = json.loads((room / "manifest.json").read_text())
    feed = json.loads((p.parent / "hold/requests.json").read_text())
    observed = json.loads((p / "native.json").read_text())["plans"]
    wrong = [q for q, d in zip(feed, observed) if tuple(d["profile"]) != HELD[q]]
    controls = random.Random(7529).sample(feed, len(wrong))
    inbox = list(NEXT)
    random.Random(7541).shuffle(inbox)
    log = {}
    with EvidenceSkill(model, backend="mlx", labels=LABELS) as skill:
        r = ApplicabilityRouter(skill, scope="dispatch/v4", terms=TERMS)

        def key(q):
            return min(q.casefold(), r._swap(q).casefold())

        assert len(NEXT) == 80 and not set(map(key, NEXT)) & set(
            map(key, [*FEED, *HELD])
        )
        for name, add in [("original", []), ("review", wrong), ("random", controls)]:
            skill.rollback()
            start = time.perf_counter()
            r.load(p / "router.safetensors", sha256=initial["digest"])
            gate = None
            if add:
                teach = {**TRAIN, **{q: HELD[q] for q in add}}
                ref = {**teach, **DEV}
                gate = r.fit(
                    teach,
                    checks=DEV,
                    verify=lambda q, k, t: ref[q][LABELS.index(k)] == t,
                    tune=True,
                )
            out = []
            for i, config in enumerate(courses):
                skill.rollback()
                if config["digest"]:
                    skill.load(room / f"skill{i}.safetensors", sha256=config["digest"])
                names = config["customers"]
                receipt = config["receipt"]

                def authorize(scope, k, stamp):
                    return scope == "dispatch/v4" and k in names and stamp == receipt

                def render(k):
                    return [
                        f"What is the normal destination for {k}? Answer home or store:",
                        f"Which location did {k} specify for delivery? Answer home or store:",
                    ]

                for j, q in enumerate(inbox[i::2]):
                    k = names[j % len(names)]
                    d = r.decide(
                        q, subject=k, scope=r.scope, authorize=authorize, render=render
                    )
                    out.append(dict(message=q, course=i, subject=k, result=d))
            log[name] = dict(
                rows=out, seconds=time.perf_counter() - start, gate=gate, added=add
            )
    with (p / "followup.json").open("x") as f:
        json.dump(log, f)


FEED = {**TRAIN, **DEV}
if __name__ == "__main__":
    run(*sys.argv[1:])
