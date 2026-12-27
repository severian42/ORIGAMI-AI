"""Tiny synthetic course for the CLI. These exercises are not evidence of transfer."""

from ..job import EvolveJob
from .mastery import RelationalMasteryGate


def starter():
    def block(group, words, aliases):
        def pair(template):
            return [
                f"{group}. {template.format(a=x,b=words[1-i])}\nEnabled:"
                for i, x in enumerate(words)
            ]

        return RelationalMasteryGate.family(
            group,
            answers=("yes", "no"),
            anchor=pair("Request: {a}."),
            wording=[f"{group}. Owner asks to {x}.\nEnabled:" for x in aliases],
            irrelevant=pair("Theme: blue. Request: {a}."),
            obsolete=pair("Old: {a}. Current: {a}."),
            select_left=pair("Current: {a}. Old: {b}."),
            select_right=pair("Old: {a}. Current: {b}."),
        )

    skills = []
    for name, words, aliases in [
        ("permission", ("yes", "no"), ("allow", "deny")),
        ("mail", ("send", "skip"), ("deliver", "withhold")),
    ]:
        rows = {
            part: block(f"{name}-{i}", words, aliases)
            for i, part in enumerate(["teach", "dev", "practice", "test"])
        }
        skills.append(
            dict(
                name=name,
                verifier="exact",
                depends=[] if not skills else ["permission"],
                probe=[],
                **rows,
            )
        )
    protected = [
        dict(
            group="retain",
            prompt=f"Item: 23\nCopy: 23\nItem: {i}\nCopy:",
            answer=str(i),
        )
        for i in (40, 41)
    ]
    return EvolveJob(
        dict(
            schema="origami.job/2",
            settings=dict(mode="adaptive", review_budget=0, tokens=5, context=384),
            protected=protected,
            skills=skills,
        )
    )
