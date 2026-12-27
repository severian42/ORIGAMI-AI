"""Write disjoint messages and sealed grading keys. No model access."""

import sys, random, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scope78"))
from lesson import TRAIN, DEV
from challenge import build
from guard import lesson, challenge

FRAMES = """courier collection|computer servicing|clarinet lesson
package shipment|watch repair|guitar workshop
online delivery|laptop servicing|piano practice
order dispatch|printer repair|music coaching
courier delivery|maintenance booking|cello class
mail delivery|screen repair|guitar tuition
parcel delivery|device repair|singing lesson
online shipment|technician appointment|private tutoring
parcel route|phone service|piano lesson
delivery of goods|watch servicing|violin session
box collection|electronics repair|drum lesson
shipping preference|repair visit|music instruction
shipment booking|equipment repair|dance class
package delivery|camera repair|piano tuition
postal delivery|maintenance work|music lesson
new order delivery|service visit|banjo lesson"""
TEXT = """Can you tell me the normal location for {}?|I already have my {} details. Remind me where my {} usually happens.|Are my locations for {} and {} equal?|Who is overseeing my {}?|Remind me which one I chose.
What's my preferred site for {} again?|I only want the site for my {}, not my {}.|Does my choice of location agree between {} and {}?|Is the {} already paid for?|Either the lesson or a delivery. I don't know which place I need.
Check my account for the usual {} venue.|Between {} and {}, I need the usual site of the latter.|Do the same premises cover my {} and {}?|My {} is at home for this occasion. Which place is that?|What's the default place we're discussing?
Where did I ask for my {} to happen normally?|Look up the saved place for {} instead of {}.|Do I have a single shared venue for {} and {}?|What time is allotted to my {}?|I need to know which of my settings you mean.
Read back the standard location I set for {}.|My {} is booked already. What is my default {} site?|Does the usual place for {} match the one for {}?|My {} confirmation says store today only. Where for today?|Could you tell me where to be?
Where does my {} generally take place?|Tell me my regular location for {} and disregard {}.|Do both {} and {} happen at the same venue for me?|Where are the notes from my {} if I left them at home?|Is it for shipping or a repair? I cannot remember.
Where have I opted to have my {}?|I'm not asking where I have my {}. Where do I usually have my {}?|Are {} and {} stored under the very same location?|Do I know who will handle my {}?|Some kind of appointment. Can you check what I meant?
Recall my usual site for {} please.|I need my {} venue. I know the location for {} already.|Am I booked into the same place for {} as for {}?|Tell me the date of the next {}.|Which of my old preferences are we using?
Which place do I have down for my {}?|Never mind the {} setting. What is my usual destination for {}?|Is the default place for my {} also where I have my {}?|The record for my {} is at the store. Where is the record?|I have two appointments. Which one am I talking about?
What's the venue specified in my {} preferences?|Between {} and {}, I need the usual site of the former.|Have I picked the same place for both {} and {}?|What's the current status of the {}?|What's my standard place, whatever that means?
For my {}, what location did I settle on?|My {} is unrelated. Where do I normally arrange my {}?|Would I normally visit just one site for {} and {}?|What am I charged for the {}?|I may be asking about two different things. Where do I go?
Get my preferred location for the {}.|My {} is the one I need a location for. Forget my {}.|Would my {} be at the same place as my {}?|A colleague handles my {} from home. Where is that colleague?|Can you look up my usual spot?
What site do my records show for {}?|I know about the {}. What is the site saved for {}?|Do the preferred addresses for {} and {} coincide?|Which person will be responsible for the {}?|I forget the type of booking. Please ask me.
Where has my {} typically been set up?|Which place is my default for {} as opposed to {}?|Is the standard site for both my {} and {} identical?|This {} is at the store by exception. Which site this once?|I'm not sure what I am asking the location of.
What's my registered place for {}?|I understand the {} arrangement. I want my usual {} location.|Would I use the same place for my {} as for my {}?|Confirm the start time of my {}.|Which place have I picked as usual?
Check the place I normally choose for {}.|What's saved for my {} location? Don't give me the {} setting.|Compare my saved venues for {} and {}. Do they coincide?|How much will my {} be this week?|One of my regular locations is missing. Which one?"""


def held():
    data = []
    for g, (n, line) in enumerate(
        zip(FRAMES.splitlines(), TEXT.splitlines(), strict=True)
    ):
        words = n.split("|")
        direct, rival, pair, other, unclear = line.split("|")
        for i, t in enumerate(words):
            u = words[(i + 1) % 3]
            data.extend(
                [
                    (direct.format(t), (g, "direct", i + 2)),
                    (
                        rival.format(*((t, u) if g % 2 else (u, t))),
                        (g, "competitor", i + 2),
                    ),
                    (pair.format(t, u), (g, "compare", [5, 7, 6][i])),
                ]
            )
        data.extend(
            [
                (other.format(words[g % 3]), (g, "other", 0)),
                (unclear, (g, "unclear", 1)),
                (
                    f'My {words[(g+1)%3]} paperwork is at the {["store","home"][g%2]}. Where is the paperwork?',
                    (g, "paperwork", 0),
                ),
            ]
        )
    random.Random(7901).shuffle(data)
    return data


def make(root):
    parts = {
        "learn": [(q, k[:3]) for q, k in build()],
        "check": challenge(),
        "test": held(),
    }
    seen = {" ".join(q.casefold().split()) for q in lesson() | DEV}
    for split, rows in parts.items():
        for q, _ in rows:
            k = " ".join(q.casefold().split())
            if k in seen:
                raise ValueError(q)
            seen.add(k)
    root.mkdir(exist_ok=False)
    for split, rows in parts.items():
        for suffix, val in zip(["text", "key"], zip(*rows)):
            (root / f"{split}-{suffix}.json").write_text(json.dumps(val, indent=2))


if __name__ == "__main__":
    make(Path(sys.argv[1]))
