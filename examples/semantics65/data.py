"""Paired transfer benchmark. A row specifies an event in five wordings and a foil.
A and B stand for argument slots in the fixture, never available as labels to the model.
"""

from pathlib import Path
import random, json, re, hashlib, sys
from dataclasses import dataclass


@dataclass
class Example:
    reference: str
    statement: str
    first: str
    second: str


# Reference | teach direct | teach inverse | withheld direct | withheld inverse | other
# The inverse surface puts B first while preserving the underlying event.
TABLE = """A sold the house to B|A made a sale of the house to B|B bought the house from A|A was the seller and B the buyer of the house|B purchased the house from A|A rented the house to B
A defeated B in the final|A beat B in the final|B was beaten by A in the final|A triumphed over B in the final|B lost the final to A|A coached B for the final
A handed the file to B|A gave the file to B|B was given the file by A|A passed the file into the hands of B|B received the file from A|A showed the file to B
A hired B|A employed B|B was hired by A|A took B on as an employee|B joined the staff of A|A interviewed B
A taught B to swim|A trained B in swimming|B was taught to swim by A|A was the swimming instructor for B|B learnt swimming from A|A watched B swim
A sent a letter to B|A mailed a letter to B|B was sent a letter by A|A posted a letter addressed to B|B was the addressee of a letter dispatched by A|A wrote a letter about B
A preceded B in the queue|A stood before B in the queue|B was behind A in the queue|A was ahead of B in line|B came after A in line|A left the queue with B
A borrowed a book from B|A took a book on loan from B|B lent a book to A|A was the borrower of a book owned by B|B let A have a book on loan|A returned a book to B
A paid B the fee|A gave B the fee|B was paid the fee by A|A settled the fee with B|B collected the fee from A|A charged B the fee
A called B on the phone|A phoned B|B was called by A|A placed a telephone call to B|B was on the receiving end of a call from A|A wrote down the phone number of B
A managed B at work|A supervised B at work|B was managed by A|A was the line manager of B|B reported directly to A at work|A trained B at work
A voted for B|A cast a vote for B|B received a vote from A|A marked the ballot in favor of B|B was the electoral choice of A|A campaigned against B
A is taller than B|A exceeds B in height|B is shorter than A|A stands higher than B in bare feet|B is the less tall of the two compared with A|A weighs more than B
A thanked B|A expressed thanks to B|B was thanked by A|A showed gratitude to B|B received an expression of appreciation from A|A apologized to B
A pushed B|A gave B a push|B was pushed by A|A shoved B|B felt a shove from A|A pulled B
A invited B to dinner|A asked B to dinner|B was invited to dinner by A|A extended a dinner invitation to B|B got a dinner invite from A|A declined dinner with B
A replaced B as chair|A took over from B as chair|B was replaced as chair by A|A succeeded B in the chair|B was the predecessor of A as chair|A nominated B as chair
A is older than B|A has more years than B|B is younger than A|A was born earlier than B|B was born later than A|A is heavier than B
A recommended B for the job|A endorsed B for the job|B was recommended by A for the job|A put in a good word for B for the job|B secured a job recommendation from A|A dismissed B from the job
A drove B to school|A gave B a ride to school|B was driven to school by A|A took B to school by car|B got a lift to school from A|A met B at school
A invited B to speak|A asked B to give a talk|B was invited to speak by A|A extended a speaking invitation to B|B got an invitation to present from A|A applauded B for speaking
A photographed B|A took a photo of B|B was photographed by A|A captured an image of B|B was the subject of a picture taken by A|A painted a portrait of B
A rescued B|A saved B|B was rescued by A|A came to the rescue of B|B was saved from danger by A|A threatened B
A is the parent of B|A is a parent to B|B is a child of A|A has B as a son or daughter|B has A as a mother or father|A is a cousin of B
A won the appeal against B|A prevailed against B on appeal|B lost the appeal against A|A emerged victorious over B on appeal|B was unsuccessful on appeal against A|A filed the appeal against B
A leads B by two points|A is two points ahead of B|B trails A by two points|A has a two point advantage over B|B is two points adrift of A|A leads B by five points
A donated a bicycle to B|A gave a bicycle to B as a gift|B was given a bicycle by A|A gifted B a bicycle|B got a bicycle as a present from A|A lent a bicycle to B
A is to the left of B|A stands left of B|B is to the right of A|A occupies the position on the left relative to B|B stands on the right relative to A|A is in front of B
A owes B money|A is in debt to B|B is owed money by A|A is indebted to B|B is a creditor of A|A paid B back in full
A interviewed B|A conducted an interview with B|B was interviewed by A|A was the interviewer and B the guest|B was the interviewee and A asked the questions|A offered B a job
A nominated B for a prize|A put B forward for a prize|B was nominated for a prize by A|A proposed B as a prize candidate|B got a prize nomination from A|A awarded B a prize
A chased B|A ran after B|B was chased by A|A pursued B|B was the target of a pursuit by A|A ran away from B
A fined B|A imposed a fine on B|B was fined by A|A levied a financial penalty on B|B incurred a monetary sanction imposed by A|A warned B about a fine
A greeted B|A said hello to B|B was greeted by A|A offered a salutation to B|B received a welcome from A|A said goodbye to B
A instructed B to wait|A told B to wait|B was told to wait by A|A ordered B to stay put|B received orders from A to remain in place|A allowed B to leave
A accused B of theft|A alleged that B had stolen something|B was accused of theft by A|A levelled an allegation of stealing at B|B faced a theft accusation from A|A cleared B of theft"""
TABLE = [row.split("|") for row in TABLE.splitlines()]
NAMES = [
    ("Devon", "Inez"),
    ("Kim", "Sam"),
    ("Pia", "Omar"),
    ("Jules", "Uma"),
    ("Noor", "Ted"),
    ("Wren", "Kai"),
]


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def render(s, names, flip=0):
    return re.sub(r"\b[AB]\b", lambda m: names[int(m[0] == "B") ^ flip], s) + "."


def group(i, train):
    rng = random.Random(6507 + i)
    r, f, b, u, v, w = TABLE[i]
    if train:
        choices = [
            (f, True, "direct"),
            (b, True, "inverse"),
            (
                TABLE[(i + 3) % 16][0] if i < 16 else TABLE[16 + (i - 16 + 2) % 6][0],
                False,
                "other",
            ),
            ("It is false that " + r, False, "denied"),
        ]
    else:
        choices = [
            (u, True, "direct"),
            (v, True, "inverse"),
            (w, False, "other"),
            ("The claim that " + r + " is untrue", False, "denied"),
        ]
    samples = []
    for j, (text, match, form) in enumerate(choices):
        names = NAMES[(i + j) % len(NAMES)]
        if train:
            # Exactly one labeled orientation. No orbit repeats across fit and calibration.
            changes = [(i + j) % 2]
        else:
            changes = [0, 1]
        anchor = rng.randrange(2)
        for flip in changes:
            label = ("same", "reversed")[flip] if match else "other"
            case = Example(
                render(r, names, anchor), render(text, names, anchor ^ flip), *names
            )
            samples.append(dict(case=vars(case), label=label, family=i, form=form))
    return samples


def paws(path):
    """Unfiltered by target. Select two repeated distinct named spans by a fixed heuristic."""
    from origami import RelationCase
    import pyarrow.parquet as pq

    rows = pq.read_table(path).to_pylist()
    random.Random(6599).shuffle(rows)
    result = []
    seen = set()
    for row in rows:
        a, b = (row[k] for k in ("sentence1", "sentence2"))
        if max(len(a), len(b)) > 190 or max(len(a.split()), len(b.split())) > 32:
            continue

        def caps(s):
            return re.findall(r"(?<!\w)[A-Z][a-z]{2,}(?!\w)", s)

        x, y = caps(a), caps(b)
        names = sorted(
            k
            for k in set(x) & set(y)
            if x.count(k) == y.count(k) == 1
            and k
            not in (
                "The",
                "From",
                "When",
                "This",
                "That",
                "After",
                "His",
                "Her",
                "Alice",
                "Bob",
                "During",
            )
        )
        if len(names) != 2 or re.search(r"\b(Alice|Bob)\b", a + b):
            continue
        c = RelationCase(a, b, *names)
        if any(
            not re.search(r"(?:^|\s)" + re.escape(n) + r"(?!\w)", s)
            for n in names
            for s in (a, b)
        ):
            continue
        try:
            key = tuple(sorted(tuple(sorted(p)) for p in c.render(("Alice", "Bob"))))
        except ValueError:
            continue
        if key in seen:
            continue
        seen.add(key)
        result.append(dict(case=vars(c), label=int(row["label"]), id=int(row["id"])))
        if len(result) == 192:
            break
    return result


def main(path, out):
    out.mkdir(mode=0o700)
    for k, ix, fit in [
        ("teach", range(16), True),
        ("calibrate", range(16, 22), True),
        ("transfer", list(range(16)) + list(range(22, len(TABLE))), False),
    ]:
        rows = sum((group(i, fit) for i in ix), [])
        random.Random(6512).shuffle(rows)
        write(out / (k + ".json"), rows)
    write(out / "paws.json", paws(path))
    print("PAWS source SHA256", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))


def fields():
    """Familiar 6.4 field values, new phrasing and named bindings. Diagnostic only."""
    pairs = [
        ("regular", "urgent", "ordinary", "pressing", "request"),
        ("paper", "digital", "printed", "electronic", "invoice"),
        ("monthly", "weekly", "every month", "every week", "delivery"),
        ("indoor", "outdoor", "inside", "outside", "appointment"),
        ("private", "public", "confidential", "open", "meeting"),
        ("summer", "winter", "warm season", "cold season", "booking"),
    ]
    out = []
    for i, (a, b, x, y, noun) in enumerate(pairs):
        r = f"A has the {a} {noun} and B has the {b} one"
        for j, s in enumerate(
            [
                f"The {noun} for A is {x} and the one for B is {y}",
                f"For B the {noun} is {y}, whereas for A it is {x}",
            ]
        ):
            for z in range(2):
                names = NAMES[i]
                case = Example(
                    render(r, names, i % 2), render(s, names, i % 2 ^ z), *names
                )
                out.append(
                    dict(
                        case=vars(case),
                        label=("same", "reversed")[z],
                        form=str(j),
                        family=i,
                    )
                )
    return out
