"""Unseen phrase substitution and missing-evidence probes. No checkpoint updates."""


def interventions():
    for i, (target, peer, predicate, q, left, right) in enumerate(
        [
            (
                "The expedition",
                "The film crew",
                "departed from",
                "Where did the expedition depart from?",
                "Juniper Sound",
                "Copper Falls",
            ),
            (
                "The design prize",
                "The acting prize",
                "went to",
                "Who received the design prize?",
                "Nora Bell",
                "Victor Stone",
            ),
            (
                "The telescope",
                "The submarine",
                "was built by",
                "Which company built the telescope?",
                "Silver Ridge Works",
                "Granite Forge Labs",
            ),
            (
                "The concert",
                "The reunion",
                "took place at",
                "Where was the concert held?",
                "Willow Park Hall",
                "Cedar Bay Theater",
            ),
            (
                "The engineering team",
                "The marketing team",
                "relocated to",
                "Where did the engineering team move?",
                "Port Indigo",
                "Mount Cypress",
            ),
            (
                "The rescue vessel",
                "The cargo ship",
                "was named",
                "What was the name of the rescue vessel?",
                "Blue Heron",
                "Morning Star",
            ),
        ]
    ):
        for swap in range(2):
            x, y = (right, left) if swap else (left, right)
            notes = [f"{target} {predicate} {x}.", f"{peer} {predicate} {y}."]
            if i % 2:
                notes.reverse()
            yield i, swap, " ".join(notes), q, x
        yield i, 2, f"{peer} {predicate} {right}.", q, ""
