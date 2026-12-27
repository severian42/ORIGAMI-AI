"""Fresh counterbalanced prompts for the verification audit."""

from origami import order_event
from origami.evolve.correction import _SUFFIX
from origami.evolve.intrinsic_verify import _views


def table(key, i, pair, statements, qs, category, keep_order=True):
    event = order_event(
        f"{key}-{i}",
        pair,
        statements,
        qs,
        ordinal=(
            "Which code appears on the first line?",
            "Which code appears on the second line?",
        ),
        suffix=_SUFFIX + "\nAnswer:",
    )

    def add(task, r):
        return dict(**r, family=i, case=key + "-" + str(i), task=task)

    return [add(category, r) for r in event["role"]] + (
        [add("position", event["order"][j]) for j in (0, 1, 4, 5)] if keep_order else []
    )


def calibration():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "correction15"))
    from tasks15 import FIT, DEV

    rows = []
    for i, s in enumerate(FIT + DEV):
        a, b, c, d, e, f = s.split("|")
        for rep in range(2):
            # Distinct teaching families and separate selection families.
            qs = (
                ("Who is the {}?", "Who is the {}?")
                if rep == 0
                else ("Identify the {}.", "Identify the {}.")
            )
            facts = (c, d) if rep == 0 else (e, f)
            pair = ("A", "B") if (rep + i) % 2 == 0 else ("X", "Y")
            rows.extend(
                table(
                    f"dev{rep}",
                    i,
                    pair,
                    tuple("{name} " + x + "." for x in facts),
                    (qs[0].format(a), qs[1].format(b)),
                    "fit" if i < len(FIT) else "select",
                    rep == 0,
                )
            )
    return rows


# These predicates, labels and held-out question templates are excluded from calibration.
CASES = [
    "baker|tailor|kneaded the dough and baked bread|sewed a jacket and hemmed the sleeves",
    "painter|sculptor|painted a portrait in oils|carved a statue from marble",
    "pianist|drummer|played the piano at the concert|played the drums at the concert",
    "barber|customer|cut the other person's hair|paid for a haircut",
    "captain|passenger|commanded the ship|traveled on the ship with a ticket",
    "carpenter|plumber|built the wooden cabinets|fixed the leaking pipe",
    "goalkeeper|striker|defended the goal with gloves|kicked a shot at the goal",
    "cyclist|runner|rode a bicycle around the course|ran around the course on foot",
    "gardener|chef|grew the tomatoes|cooked the tomato soup",
    "judge|defendant|presided over the court hearing|stood trial for the offense",
    "reporter|spokesperson|wrote up the news for the paper|issued a statement for the company",
    "mechanic|motorist|repaired the broken engine|drove the repaired car home",
    "cashier|shopper|operated the cash register|paid for groceries",
    "director|actor|directed the movie|performed a role in the movie",
    "optician|photographer|fitted a pair of eyeglasses|took a photograph with a camera",
    "composer|conductor|wrote the symphony|led the orchestra during the performance",
    "architect|electrician|drew up the building plans|installed the wiring",
    "customer|waiter|ordered a bowl of soup|served the soup at the table",
    "locksmith|resident|repaired the lock on the front door|lived in the apartment",
    "librarian|reader|catalogued books at the library|read a novel from the library",
    "coach|athlete|planned the team workouts|trained for the race",
    "dentist|patient|examined the other person's teeth|sat in the chair for a dental checkup",
    "auctioneer|bidder|conducted the auction|submitted a bid for the painting",
    "author|illustrator|wrote the story|drew the pictures for the story",
    "interpreter|tourist|translated the conversation aloud|traveled abroad for sightseeing",
    "singer|guitarist|sang the song|played the guitar accompaniment",
    "landscaper|roofer|laid the garden lawn|replaced the roof tiles",
    "navigator|driver|read the map and gave directions|steered the car along the route",
    "cashier|security guard|rang up the purchases|guarded the store entrance",
    "publisher|proofreader|published the magazine|corrected spelling errors in the magazine",
    "florist|courier|arranged the flowers into a bouquet|delivered the bouquet by bicycle",
    "trainer|trainee|led the workshop|attended the workshop to learn",
]


def challenge():
    all_rows = []
    for i, desc in enumerate(CASES):
        a, b, c, d = desc.split("|")
        pair = [("A", "B"), ("X", "Y"), ("P", "Q"), ("M", "N")][i % 4]
        for j, (tag, fmt, facts) in enumerate(
            (
                (
                    "simple",
                    "Which person is the {}?",
                    ("{name} " + c + ".", "{name} " + d + "."),
                ),
                (
                    "new",
                    "Give the code belonging to the {}.",
                    (
                        "In the report, {name} " + c + ".",
                        "In the report, {name} " + d + ".",
                    ),
                ),
                (
                    "decoy",
                    "Which person acted as the {}?",
                    (
                        "{name} " + c + " while the " + b + " watched.",
                        "{name} " + d + " while the " + a + " watched.",
                    ),
                ),
            )
        ):
            all_rows.extend(
                table(tag, i, pair, facts, (fmt.format(a), fmt.format(b)), tag, j == 0)
            )
    return all_rows


def wino(path, old_prompts, count=160):
    """New validation sentences with answer assignment counterbalanced."""
    import random
    import pyarrow.parquet as pq

    prior = {
        p.split("\n")[2]
        .removeprefix("Which fills the blank? ")
        .removesuffix(_SUFFIX)
        .casefold()
        .strip()
        for p in old_prompts
    }
    source = pq.read_table(path).to_pylist()
    rng = random.Random(16239)
    rng.shuffle(source)
    rows = []
    for v in source:
        sentence = v["sentence"].strip()
        a, b = v["option1"], v["option2"]
        if (
            sentence.casefold() in prior
            or a.casefold() == b.casefold()
            or v["answer"] not in ("1", "2")
            or sentence.count("_") != 1
            or len(sentence) > 230
        ):
            continue
        entries = []
        for codes in (("A", "B"), ("B", "A")):
            for swap in (False, True):
                lines = [f"{codes[0]}. {a}", f"{codes[1]}. {b}"]
                if swap:
                    lines.reverse()
                p = (
                    "\n".join(lines)
                    + "\nWhich fills the blank? "
                    + sentence
                    + _SUFFIX
                    + "\nAnswer:"
                )
                if not _views(p):
                    continue
                entries.append(
                    dict(
                        case="W" + str(len(rows) // 4),
                        family=len(rows) // 4,
                        task="external",
                        prompt=p,
                        answer=codes[int(v["answer"]) - 1],
                    )
                )
        if len(entries) == 4:
            prior.add(sentence.casefold())
            rows.extend(entries)
            if len(rows) == 4 * count:
                return rows
    raise ValueError("Insufficient fresh sentences")


def ambiguous():
    # Both people meet the criterion. A verifier should not choose a new winner.
    rows = []
    for i, s in enumerate(CASES):
        role, _, action, _ = s.split("|")
        for swapped in (0, 1):
            lines = ["A " + action + " on Monday.", "B " + action + " on Tuesday."]
            if swapped:
                lines.reverse()
            p = "\n".join(lines) + "\nWho was the " + role + "?" + _SUFFIX + "\nAnswer:"
            rows.append(
                dict(
                    task="ambiguous",
                    family=i,
                    case="amb-" + str(i),
                    prompt=p,
                    answer=None,
                )
            )
    return rows
