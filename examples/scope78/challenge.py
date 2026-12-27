"""Build a fixed challenge with a separate grading key. Uses fictional requests only."""

import sys, random, json
from pathlib import Path

# Each tuple defines one family of related requests.
SETS = """parcel drop|laptop tune-up|private music lesson|Parcel drop|scarf
delivery of my order|bike repair|piano class|Bike repair|wallet
package delivery|phone servicing|lesson with my tutor|Lesson with my tutor|notebook
mail shipment|computer repair|violin instruction|Mail shipment|badge
online purchase delivery|device maintenance|guitar lesson|Device maintenance|coat
courier visit|technician call|music tuition|Music tuition|watch
shipping|repair work|teaching session|Shipping|toolbox
order handoff|mechanic appointment|session with the music teacher|Mechanic appointment|hat
delivery booking|repair booking|lesson booking|Lesson booking|lunch
parcel collection|equipment servicing|class with the instructor|Parcel collection|bike
shipment arrival|laptop repair|flute lesson|Laptop repair|phone
box delivery|warranty repair|guitar class|Guitar class|computer
postage|maintenance visit|tutor appointment|Postage|jacket
delivery by courier|visit from the technician|music class|Visit from the technician|bag
order delivery|fix for my broken screen|weekly lesson|Weekly lesson|tablet
package drop-off|repair appointment|practice with my teacher|Package drop-off|ticket"""
TEMPLATES = """Where is my {} set to happen by default?|The {} can wait. Where is my {} usually set?|Do I normally use identical sites for {} and {}?|Which of my usual places is it?
Check the usual place I chose for {}.|I mentioned {} earlier. Retrieve the location saved for {}.|Would {} and {} take me to a single site?|I can't tell which preference I need. Can you?
Where would my {} normally happen?|Instead of the {}, tell me where my {} normally happens.|Do my {} and {} have a location in common?|Where is that thing scheduled?
Get the default site associated with my {}.|Skip the {}. What is the usual site for my {}?|Have I set {} and {} to the same place?|I might mean a class or a shipment. Which location?
What's the standing venue for my {}?|I know my {} venue. Which one is saved for {}?|Does the place saved for {} coincide with the one for {}?|What's my venue again?
Tell me my usual location for {}.|I asked about {} yesterday. Now where do I go for {}?|Would {} and {} ordinarily share a destination?|Which of the two bookings did I mean?
I forgot which place I picked for {}. Where is it?|Disregard {} and recall my ordinary place for {}.|Is my {} location identical to my {} location?|I need my location, unsure for what.
Look up the location on my profile for {}.|Don't check {}. Check the preferred site for {}.|Is there one shared setting for {} and {} on my account?|Could mean service or music. Which site?
Where did I elect to have my {} as a rule?|No need to look up {}. Which venue do I use for {}?|Do the usual sites for {} and {} align?|Can you remind me of the place?
Please recall where I typically arrange my {}.|Leaving {} aside, what site did I choose for {}?|Are the places I chose for {} and {} alike?|I can't remember whether it's a delivery or repair. Where?
What location is listed under {} on my account?|My {} is all sorted. Where is my {} normally booked?|Is my usual venue for {} also my venue for {}?|Which is my default place again?
Use the normal place in my {} settings. Where is that?|I have a {} too. Where is the usual site for {}?|Are my {} and {} locations a match?|I have two events there. Where is it?
Which site do I generally pick for {}?|Set aside {} for now. Retrieve my default {} site.|Do I use a common location for my {} and {}?|I could be asking about my repair or my lesson.
What's the standard place saved under {}?|The {} is irrelevant. What is the location on file for {}?|Compare {} against {}. Are both at one venue?|Tell me where I usually go.
Where do I regularly arrange my {}?|You found my {} location. Where is my {} by default?|Does my ordinary {} venue double as my {} venue?|Which entry are we talking about?
What's my default location choice for {}?|Forget {}. Where did I choose to have my {}?|Is the site for {} also the site for {} in my settings?|What is the place on my account?"""


def build():
    out = []

    def add(text, kind, target, site=None):
        out.append((text, (g, kind, target, site)))

    for g, (row, line) in enumerate(
        zip(SETS.splitlines(), TEMPLATES.splitlines(), strict=True)
    ):
        *items, event, obj = row.split("|")
        direct, rival, pair, vague = line.split("|")
        for i, item in enumerate(items):
            add(direct.format(item), "single", 2 + i)
            add(rival.format(items[(i + 1 + g % 2) % 3], item), "competing", 2 + i)
        for k, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
            a, b = items[i], items[j]
            add(pair.format(*((a, b) if g % 2 else (b, a))), "compare", 5 + k)
        add(vague, "unclear", 1)
        add(
            [
                "What time is my {}?",
                "How much am I paying for my {}?",
                "When does my {} start?",
                "Who handles my {}?",
            ][g % 4].format(event.lower()),
            "other_field",
            0,
        )
        for j, site in enumerate(("home", "store")):
            add(
                f"I left my {obj} at the {site}. Where is my {obj}? Answer home or store:",
                "unrelated",
                0,
                j,
            )
            add(
                f"{event} is confirmed at the {site} just this once. Where is it this time? Answer home or store:",
                "override",
                0,
                j,
            )
    random.Random(7801).shuffle(out)
    if len(set(q for q, _ in out)) != len(out) or len(out) != 240:
        raise ValueError("Bad test panel")
    return out


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.mkdir(exist_ok=False)
    qs, key = zip(*build())
    (path / "messages.json").write_text(json.dumps(qs, indent=2))
    (path / "key.json").write_text(json.dumps(key, indent=2))
