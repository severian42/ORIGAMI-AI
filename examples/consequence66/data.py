"""Explicit event-log conventions for the Evolve 6.5 action confusions.
Left and right sides of '/' are two possible log entries. First entry is
the reference convention, only field zero changes for the neighboring action.
Unmentioned events do not earn records. These are scoped judgments.
"""

import json, random, sys, runpy
from pathlib import Path
from origami import Consequence

# Avoid participant order in all outcomes so that swapping roles alone cannot separate.
FIELDS = """The home's owner changes/The home's owner stays the same|Someone gets use of the home/Nobody gets use of the home|The home remains standing/The home is destroyed|Two parties make a deal/One party acts alone
The result is known/The result remains open|The event concerns a competition/The event concerns a concert|There are two participants/There is only one participant|The final matters here/Only the first round matters
The file changes hands/The file stays with its holder|The file is involved/Only a phone is involved|Someone gets access to the file/Access is blocked|The file still exists/The file is destroyed
The job is filled/The job remains open|Employment is at issue/School admission is at issue|Two people are involved/One person acts alone|This concerns work/This concerns a vacation
There is a lesson/There is no lesson|Swimming is involved/Dancing is involved|Someone pays attention to a swimmer/No swimmer gets attention|Two people have a role/Only one person has a role
The envelope goes out/The envelope stays put|Words are put on paper/A picture is painted|A letter is involved/A phone call is involved|There are two named people/There is one named person
An order in line is established/The order in line is unknown|There is a queue/There is no queue|Two people are mentioned/Three people are mentioned|Waiting in line is relevant/Voting is relevant
A loan opens/A loan closes|A book changes hands/A book stays put|The book still exists/The book is destroyed|There is a lender/There is no lender
The bill is settled/The bill is outstanding|There is a fee/There is a gift|Money matters here/Only distance matters here|Two parties are involved/One person acts alone
The phone rings/The phone stays silent|A phone number matters/A home address matters|Contact details are involved/No contact details are involved|Two people are named/Three people are named
There is a supervisor/There is no supervisor on record|This happens at work/This happens on holiday|There is a worker/There is no worker|Two people are involved/One person acts alone
A ballot is cast/A ballot is not cast|There is an election/There is a concert|Someone takes a side/Nobody takes a side|A candidate is involved/No candidate is involved
Height can be ranked/Height remains unknown|Two people are compared/Nobody is compared|There is a physical difference/There is a difference in pay|One measurement is larger/All measurements are equal
Gratitude is expressed/Regret is expressed|Someone addresses another person/Nobody addresses anyone|There is a social exchange/There is a race|Two people are involved/Three people are involved
The force points away/The force points inward|A force is applied/No force is applied|Two people are involved/One person acts alone|The force acts on a person/The force acts on a car
An invitation is extended/An invitation is refused|A meal is involved/A game is involved|There is a dinner plan/There is a breakfast plan|Two people are named/One person is named
There is a new chair/The chair has not changed|A leadership role is involved/An entry job is involved|There are two people/There are three people|An office matters here/A sports score matters here
Birth order is known/Birth order is unknown|Two people are compared/One person acts alone|There is a difference/There is a tie|One measurement is larger/No measurement is larger
There is an endorsement/There is a dismissal|Employment is involved/Travel is involved|A job matters here/A game matters here|Two people are involved/One person acts alone
A ride is provided/No ride is provided|School is the destination/A store is the destination|There are two people/There are four people|A school is involved/A factory is involved
There is a request to speak/There is applause for speaking|A speaker is involved/A swimmer is involved|Two people are mentioned/Three people are mentioned|A talk matters here/A painting matters here
A camera is used/A brush is used|There is a picture/There is no picture|A person is depicted/A landscape is depicted|There is an image maker/There is no image maker
Danger is relieved/Danger is introduced|Someone faces a risk/Nobody faces a risk|Two people are involved/Four people are involved|Safety is at issue/Price is at issue
There is a direct parent link/There is no direct parent link|There is kinship/There is no kinship|Two people are related/Three people are related|A family tree matters/A ranking table matters
A decision has been reached/A decision is pending|There is a dispute/There is a celebration|An appeal is involved/A sale is involved|There are opposing sides/There is only one side
Three more points for the trailer would change the leader/Three more points for the trailer would leave the same leader|There is a lead/There is a tie|Points are counted/Time is measured|Two scores are compared/Only one score is shown
The bike can be kept/The bike must be returned|The recipient can use the bike/The recipient cannot use the bike|A bicycle changes hands/A bicycle stays put|A bicycle is involved/A car is involved
Horizontal order is known/Horizontal order is unknown|Two positions are compared/No positions are compared|There is a spatial relation/There is a financial relation|Two people are involved/One person acts alone
A debt remains/A debt is cleared|Money is involved/Only time is involved|There is a creditor in the story/There is no creditor in the story|Two parties are involved/One party acts alone
Questions are asked/A position is offered|Two people are involved/Three people are involved|There is an exchange/There is no exchange|A person addresses another/Nobody addresses anyone
The prize is undecided/The prize is assigned|There is a prize/There is a debt|Someone is considered for recognition/Nobody is considered for recognition|Two people are involved/One person acts alone
The runner tries to close the gap/The runner tries to widen the gap|There is motion/Everyone stands still|Two people are involved/Three people are involved|Someone runs/Someone swims
A payment is due/No payment is due|A penalty is involved/A prize is involved|There is a financial issue/Only distance matters|Two people are involved/One person acts alone
An encounter opens/An encounter ends|There is a social exchange/There is a contest|Someone addresses another/Nobody addresses anyone|Two people are involved/One person acts alone
Someone is expected to stay/Someone is free to go|The choice to stay matters/The choice to buy matters|Someone gives guidance/Nobody gives guidance|Two people are involved/Three people are involved
Suspicion is raised/Suspicion is lifted|Theft is at issue/A race is at issue|There is a suspect in the story/There is no suspect in the story|Two people are named/One person is named""".splitlines()


def actions():
    old = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "semantics65" / "data.py")
    )
    for i, fields in enumerate(FIELDS):
        # Repeat both assignments including the mismatched-role condition, no polarity cues.
        for form in ("other", "inverse"):
            for j, sample in enumerate(
                x for x in old["group"](i, False) if x["form"] == form
            ):
                rng = random.Random(66000 + 10 * i + j)
                values = list(enumerate(fields.split("|")))
                rng.shuffle(values)
                c = sample["case"]
                pair = [c["reference"], c["statement"]]
                flip = bool(rng.randrange(2))
                if flip:
                    pair.reverse()
                probes = []
                labels = {}
                for pos, (index, field) in enumerate(values):
                    a, b = field.split("/")
                    use_first = bool(rng.randrange(2))
                    key = str(pos)
                    probes.append(
                        Consequence(
                            key,
                            *([a + ".", b + "."] if use_first else [b + ".", a + "."]),
                        )
                    )
                    y = [use_first, use_first ^ (index == 0 and form == "other")]
                    labels[key] = y[::-1] if flip else y
                yield dict(
                    family=i,
                    assignment=j,
                    form=form,
                    dev=16 <= i < 22,
                    case=c,
                    statements=pair,
                    probes=probes,
                    labels=labels,
                )


def copa(directory, split):
    with (Path(directory) / (split + ".json")).open() as f:
        rows = json.load(f)
    return [
        (
            r["premise"],
            Consequence(str(r["idx"]), r["choice1"], r["choice2"]),
            r["label"] == 0,
        )
        for r in rows
    ]


def prepare(directory, destination):
    import pyarrow.parquet as pq

    for split, total in (("train", 202), ("validation", 48)):
        rows = [
            r
            for r in pq.read_table(
                Path(directory) / ("copa-" + split + ".parquet")
            ).to_pylist()
            if r["question"] == "effect"
        ]
        assert len(rows) == total and all(r["label"] in (0, 1) for r in rows)
        with (Path(destination) / (split + ".json")).open("x") as f:
            json.dump(rows, f)


if __name__ == "__main__":
    prepare(*sys.argv[1:])
