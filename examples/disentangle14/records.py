"""Two parties per scenario. Four relevant changes and no model-written labels."""

import random
from itertools import combinations
from origami.evolve.disentangle import order_event

# Each tuple holds two descriptions, two paraphrases and two questions.
TRAIN = [
    (
        "Sender: {}",
        "Recipient: {}",
        "{} shipped the item.",
        "{} took delivery.",
        "Who sent it?",
        "Who received it?",
    ),
    (
        "Buyer: {}",
        "Seller: {}",
        "{} bought the ticket.",
        "{} sold the ticket.",
        "Who bought it?",
        "Who sold it?",
    ),
    (
        "Author: {}",
        "Editor: {}",
        "{} wrote the draft.",
        "{} edited the draft.",
        "Who wrote it?",
        "Who edited it?",
    ),
    (
        "Owner: {}",
        "Borrower: {}",
        "{} owns the book.",
        "{} borrowed the book.",
        "Who owns it?",
        "Who borrowed it?",
    ),
    (
        "Winner: {}",
        "Runner-up: {}",
        "{} won the race.",
        "{} placed second.",
        "Who won?",
        "Who came second?",
    ),
    (
        "Performer: {}",
        "Director: {}",
        "{} acted in the play.",
        "{} directed the play.",
        "Who performed?",
        "Who directed?",
    ),
    (
        "Caller: {}",
        "Responder: {}",
        "{} made the call.",
        "{} answered the phone.",
        "Who called?",
        "Who answered?",
    ),
    (
        "Designer: {}",
        "Builder: {}",
        "{} designed the bridge.",
        "{} built the bridge.",
        "Who designed it?",
        "Who built it?",
    ),
]
DEV = [
    (
        "Presenter: {}",
        "Organizer: {}",
        "{} presented the talk.",
        "{} organized the talk.",
        "Who presented?",
        "Who organized?",
    ),
    (
        "Guest: {}",
        "Host: {}",
        "{} was invited.",
        "{} hosted the party.",
        "Who was the guest?",
        "Who was the host?",
    ),
    (
        "Supplier: {}",
        "Customer: {}",
        "{} supplied the goods.",
        "{} ordered the goods.",
        "Who supplied them?",
        "Who ordered them?",
    ),
]
TEST = [
    (
        "The sender is {}.",
        "The recipient is {}.",
        "{} put the letter in the mail.",
        "{} got the letter.",
        "Identify the sender.",
        "Identify the recipient.",
    ),
    (
        "The ticket buyer is {}.",
        "The ticket seller is {}.",
        "{} paid for admission.",
        "{} sold the admission pass.",
        "Identify the buyer.",
        "Identify the seller.",
    ),
    (
        "The author is {}.",
        "The editor is {}.",
        "{} composed the original text.",
        "{} revised the text.",
        "Identify the author.",
        "Identify the editor.",
    ),
    (
        "The book owner is {}.",
        "The book borrower is {}.",
        "{} lent out a novel.",
        "{} took it on loan.",
        "Identify the owner.",
        "Identify the borrower.",
    ),
    (
        "The race winner is {}.",
        "The runner-up is {}.",
        "{} crossed the finish line first.",
        "{} finished just behind the winner.",
        "Name the winner.",
        "Name the runner-up.",
    ),
    (
        "The performer is {}.",
        "The director is {}.",
        "{} appeared on stage.",
        "{} oversaw the production.",
        "Name the performer.",
        "Name the director.",
    ),
    (
        "The caller is {}.",
        "The responder is {}.",
        "{} dialed the number.",
        "{} picked up the phone.",
        "Name the caller.",
        "Name the responder.",
    ),
    (
        "The designer is {}.",
        "The builder is {}.",
        "{} drew up the plans.",
        "{} carried out construction.",
        "Identify the designer.",
        "Identify the builder.",
    ),
]


def panel(split, count, *, paraphrase=False):
    names = {"train": "ABCDEFGHIJKL", "dev": "MNOPQR", "test": "STUVWXYZ"}[split]
    frames = {"train": TRAIN, "dev": DEV, "test": TEST}[split]
    ids = list(combinations(names, 2))
    rng = random.Random(971)
    rng.shuffle(ids)
    if not 0 < count <= len(ids):
        raise ValueError("Use distinct pairs")
    out = []
    for i, (x, y) in enumerate(ids[:count]):
        if rng.randrange(2):
            x, y = y, x
        k = i % len(frames)
        text = frames[k]
        skip = 2 * int(paraphrase or (split != "test" and (i // len(frames)) % 2 == 1))
        facts = tuple(v.format("{name}") for v in text[skip : skip + 2])
        order = (
            ("Who is listed first?", "Who is listed last?")
            if split != "test"
            else ("Which name appears first?", "Which name appears last?")
        )
        g = order_event(
            f"{split}-{i}-{skip}",
            (x, y),
            facts,
            text[4:],
            ordinal=order,
            suffix=" Reply with just the letter.\nAnswer:",
        )
        g["frame"] = k
        out.append(g)
    return out


def rehearsal(start=0, n=12):
    rows = []
    for i in range(n):
        for j in range(2):
            k = 2 * i + j + start
            if i % 2 == 0:
                prompt = f"Tag: 483\nCopy: 483\nTag: {520+k}\nCopy:"
                answer = str(520 + k)
            else:
                prompt = f"2 + 3 = 5\n{18+k} + 4 ="
                answer = str(22 + k)
            rows.append(dict(prompt=prompt, answer=answer))
    return rows


def teaching():
    return dict(teach=panel("train", 64), dev=panel("dev", 12), rehearsal=rehearsal())
