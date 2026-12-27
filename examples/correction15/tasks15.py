"""Public synthetic cases. No learned labels or checkpoint selection on the challenge."""

from itertools import combinations
import random
from origami import order_event
from origami.evolve.correction import _SUFFIX, parse_record

# two roles, two explicit paraphrases, two indirect facts
FIT = [
    "sender|recipient|shipped a parcel|received a parcel|posted the box|accepted the delivery",
    "buyer|seller|bought the painting|sold the painting|purchased the ticket|sold the ticket",
    "author|editor|authored the manual|edited the manual|wrote the original|revised the manuscript",
    "winner|loser|won the contest|lost the contest|came first in the match|lost the match",
    "employer|employee|employs the staff|is an employee|hired the worker|works for the company",
    "designer|builder|designed the tower|built the tower|drew up the plans|constructed the building",
    "caller|responder|called for help|responded to the call|rang the station|answered the phone",
    "teacher|student|teaches the class|is a student|instructed the class|studied the subject",
    "pilot|passenger|piloted the aircraft|was a passenger|flew the plane|rode on the plane",
    "landlord|tenant|is the landlord|is the tenant|leased out the apartment|rented the apartment",
    "lender|borrower|lent the money|borrowed the money|made the loan|took out a loan",
    "donor|beneficiary|donated the funds|benefited from the donation|gave the grant|received the grant",
    "accuser|defendant|made the accusation|is the defendant|brought the charge|faced the charge",
    "host|guest|hosted the event|was a guest|welcomed the visitors|attended by invitation",
    "coach|player|coached the club|played for the club|trained the squad|played in the match",
    "performer|director|performed the song|directed the show|sang on stage|ran the production",
]
DEV = [
    "speaker|listener|spoke to the group|listened to the speech|gave the talk|heard the talk",
    "owner|renter|owns the van|rents the van|holds title to the car|hired the car",
    "organizer|attendee|organized the meeting|attended the meeting|arranged the event|went to the event",
    "interviewer|applicant|interviewed the candidates|applied for work|asked the interview questions|sought the job",
    "writer|reader|wrote a book|read a book|penned the novel|read the novel",
    "producer|consumer|produces the food|consumes the food|makes the goods|uses the goods",
    "driver|rider|drove the taxi|rode in the taxi|steered the cab|rode in the back",
    "referee|competitor|refereed the match|competed in the match|enforced the rules|took part in the contest",
]
TEST = [
    "sender|recipient|sent the invoice|received the invoice|dispatched a package|took delivery of a package",
    "buyer|seller|bought a laptop|sold a laptop|purchased the bike|sold the bike",
    "author|editor|authored the report|edited the report|wrote the draft|revised the draft",
    "teacher|student|teaches the lesson|is a student in the class|instructed the pupils|studied in class",
    "caller|responder|called the office|responded to the call|dialed the help desk|answered the call",
    "designer|builder|designed the cabin|built the cabin|prepared the blueprints|constructed the cabin",
    "winner|loser|won the game|lost the game|took the victory|suffered defeat",
    "lender|borrower|lent the tools|borrowed the tools|provided the loan|took out the loan",
    "employer|employee|employs the team|is an employee|hired a clerk|works for a wage",
    "landlord|tenant|is the landlord|is the tenant|let out the room|rented the room from its owner",
    "host|guest|hosted the reception|was a guest|welcomed the party to their home|attended as an invitee",
    "pilot|passenger|piloted the jet|was a passenger|flew the aircraft|rode in the cabin",
    "photographer|model|photographed the scene|modeled for the camera|operated the camera|posed for the camera",
    "investigator|witness|investigated the incident|witnessed the incident|examined the case|saw the incident happen",
    "vendor|customer|is a vendor|is a customer|sold the merchandise|paid for the merchandise",
    "translator|reviewer|translated the text|reviewed the text|rendered the page in French|checked the translation",
]
ORDER = {
    "fit": [
        ("Who is listed first?", "Who is listed last?"),
        ("Which label comes first?", "Which label comes second?"),
    ],
    "dev": [("Which code appears first?", "Which code appears last?")],
    "test": [
        ("Give the first listed name.", "Give the second listed name."),
        ("Which code is on the top line?", "Which code is on the bottom line?"),
    ],
}
WORDS = {
    "fit": ["Who is the {}?", "Identify the {}.", "Name the {}."],
    "dev": ["Select the {}."],
    "test": [
        "Give the code for the {}.",
        "Which person was the {}?",
        "Who was the {} here?",
    ],
}


def events(split, kind="main"):
    desc, alphabet = {
        "fit": (FIT, "ABCDEFGHIJKL"),
        "dev": (DEV, "MNOPQRS"),
        "test": (TEST, "TUVWXYZ"),
    }[split]
    pairs = list(combinations(alphabet, 2))
    rng = random.Random({"fit": 2401, "dev": 2911, "test": 7159}[split])
    rng.shuffle(pairs)
    groups = []
    for i in range(len(desc) * (3 if split != "test" or kind == "main" else 1)):
        j = i % len(desc)
        rep = i // len(desc)
        a, b, c, d, e, f = desc[j].split("|")
        if kind == "explicit":
            lines = ("Record {name} | " + a, "Record {name} | " + b)
        elif split == "test":
            lines = ("{name} " + e + ".", "{name} " + f + ".")
            if rep == 1:
                lines = (
                    "In this case, {name} " + c + ".",
                    "In this case, {name} " + d + ".",
                )
            if rep == 2:
                lines = ("File {name} — " + e + ".", "File {name} — " + f + ".")
        elif rep == 0:
            lines = ("{name} " + c + ".", "{name} " + d + ".")
        elif rep == 1:
            lines = ("The " + a + " is {name}.", "The " + b + " is {name}.")
        else:
            lines = ("{name} " + e + ".", "{name} " + f + ".")
        pair = pairs[i % len(pairs)]
        if rng.randrange(2):
            pair = pair[::-1]
        fmt = WORDS[split][(rep + j) % len(WORDS[split])]
        event = order_event(
            f"{split}-{kind}-{i}",
            pair,
            lines,
            (fmt.format(a), fmt.format(b)),
            ordinal=ORDER[split][(j + rep) % len(ORDER[split])],
            suffix=_SUFFIX + "\nAnswer:",
        )
        event["family"] = j
        event["form"] = rep
        groups.append(event)
    return groups


def rows(ev):
    return [r for g in ev for task in ("role", "order") for r in g[task]]


def wino(path, n=96):
    import pyarrow.parquet as pq

    source = pq.read_table(path).to_pylist()
    rng = random.Random(51004)
    rng.shuffle(source)
    group = []
    for k, r in enumerate(source):
        a, b = r["option1"], r["option2"]
        if (
            a.casefold() == b.casefold()
            or r["answer"] not in ("1", "2")
            or r["sentence"].count("_") != 1
        ):
            continue
        records = []
        for first, second in (("A", "B"), ("B", "A")):
            for reverse in (False, True):
                lines = [first + ". " + a, second + ". " + b]
                if reverse:
                    lines.reverse()
                p = (
                    "\n".join(lines)
                    + "\nWhich fills the blank? "
                    + r["sentence"].strip()
                    + _SUFFIX
                    + "\nAnswer:"
                )
                if len(p) > 420 or not parse_record(p):
                    break
                records.append(
                    dict(prompt=p, answer=(first, second)[int(r["answer"]) - 1])
                )
        if len(records) == 4:
            group.extend(records)
            if len(group) == 4 * n:
                return group
    raise ValueError("Insufficient usable WinoGrande rows")
