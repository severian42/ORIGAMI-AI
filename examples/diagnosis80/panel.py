"""Fictional account cohort and previously unused language for the diagnosis study."""

from pathlib import Path
import sys, random, json

ROSTERS = [
    "Felix Walter Anthony Harold Grant Hugo Seth Eric Irene Hazel Rosa Chloe Leah April Wendy Emma".split(),
    "Derek Ivan Fred Bruce Owen Lewis Isaac Miles Vera Stella Holly Janet Diane Nina Paula Molly".split(),
]
# One activity of each kind, followed by three distinct word order manipulations.
ITEMS = """express parcel|camera servicing|bass guitar class
order shipment|hardware repair|flute tuition
package transport|watch maintenance|violin practice
tracked delivery|printer servicing|session with the music tutor
courier handoff|mechanic visit|keyboard instruction
mail drop|fix for my broken monitor|piano appointment
goods delivery|visit from a repair technician|private language lesson
package collection|tablet repair|drumming lesson
receipt of my order|service for my phone|singing class
delivery of my purchase|maintenance appointment|instrument lesson
shipment of goods|phone screen repair|music coaching session
parcel dispatch|equipment service|guitar class
registered delivery|gadget repair|saxophone tuition
the next shipment|repair of my laptop|practice with my violin teacher
parcel drop point|servicing my camera|cello instruction
home goods shipment|stereo repair|music tutorial"""
FORMS = """What location would be used by default for {} on my profile?|I need my {} setting. I don't need my {} setting. Where should I go?|Does the venue of {} coincide with my preferred venue for {}?
Remind me which place is customary for my {}.|You explained my {} location yesterday. Where do I get my {} as a rule?|Do I normally have both {} and {} at one site?
Which saved address type covers my {}?|Can you tell me where my {} is generally done, regardless of {}?|If I use my presets, do {} and {} share a location?
Could you retrieve the usual site under {}?|I have already dealt with {}. Find the default spot for my {}.|Are the two locations equal in my {} and {} settings?
On my account, what venue is attached to {}?|I need the site of my {}. My {} appointment has no bearing here.|Is the venue recorded for my {} also on file for my {}?
Where is my preferred setting for {}?|I have the location for {}. Where is my customary site for {}?|Have I set both {} and {} to one location?
If I make no changes where should my {} happen?|My {} site is what I need today. Leave {} alone.|Are {} and {} linked to the same place in my profile?
Where is the usual place my account specifies for {}?|We agreed to postpone {}. What's the site I use for {}?|For {} versus {}, do my normal locations agree?
Give me the existing location setting for {}.|First of two activities, {} or {}, which site is saved for the first one?|Would the usual venue be shared by my {} and {}?
I'm checking the standard venue linked to {}. Which one?|I have {} and {}. What's the regular site for the second activity?|Is the address type for {} and {} the same on my account?
What's the ordinary booking place for {} in my records?|Use my regular site for {}, ignoring the one stored under {}. What site is it?|Is there a match between my {} place and my {} place?
Please remind me where I have chosen to arrange my {}.|I remember where my {} goes. What was my chosen site for {}?|Would these two settings point to one spot, {} and {}?
What's the standing location tied to my {} entry?|Focus on {} rather than {}. Which place do I ordinarily choose for that first activity?|Do my {} and {} preferences identify a common venue?
Read off my default site for {}.|My {} record is settled. As for {}, which site do I prefer?|Do the stored sites for {} and {} agree with one another?
If I left my settings alone, where would my {} be?|Where did I choose for my {}, irrespective of the venue I set for {}?|Are my normal {} and {} both scheduled for a common place?
Find my usual spot in the saved {} preferences.|I've checked my {}. Tell me my usual place for {} now.|What about {} and {}. Are their usual sites identical?"""


def make():
    rows = []
    for g, (words, forms) in enumerate(
        zip(ITEMS.splitlines(), FORMS.splitlines(), strict=True)
    ):
        w = words.split("|")
        a, b, c = forms.split("|")
        for i, item in enumerate(w):
            u = w[(i + 1) % 3]
            for q, kind, y in [
                (a.format(item), "single", i + 2),
                (
                    b.format(*((item, u) if g % 2 == 0 else (u, item))),
                    "competing",
                    i + 2,
                ),
                (c.format(item, u), "pair", [5, 7, 6][i]),
            ]:
                rows.append((q, (g, kind, y)))
        v = w[g % 3]
        rows.extend(
            [
                (f"How many hours does the {v} take on average?", (g, "time", 0)),
                (
                    f"We have to reschedule my {v}. Which day is open?",
                    (g, "schedule", 0),
                ),
                (
                    f"I wrote down {v} and {w[(g+1)%3]}. I can’t tell which I meant. Which site?",
                    (g, "unclear", 1),
                ),
            ]
        )
    random.Random(8013).shuffle(rows)
    return rows


if __name__ == "__main__":
    p = Path(sys.argv[1])
    p.mkdir(exist_ok=False)
    qs, keys = zip(*make())
    if len(set(qs)) != 192:
        raise RuntimeError("Lost prompts")
    (p / "text.json").write_text(json.dumps(qs))
    (p / "key.json").write_text(json.dumps(keys))
