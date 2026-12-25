"""Editable dispatch lesson and examples for built-in verifiers."""


def example():
    def rows(chars):
        return [
            dict(
                prompt=f"Parcel {x}. {action} its pickup.\nAction:",
                answer=f"{verb} {x}",
                group="unit-" + x,
            )
            for x in chars
            for action, verb in (("Reserve", "book"), ("Cancel", "drop"))
        ]

    return dict(
        schema="origami.job/1",
        settings=dict(mode="auto", steps=8, tokens=12),
        protected=[
            dict(
                prompt=f"Item: 23\nCopy: 23\nItem: {x}\nCopy:",
                answer=str(x),
                group="safe",
            )
            for x in (40, 41)
        ],
        skills=[
            dict(
                name="dispatch",
                verifier="pickup",
                teach=rows("ABCD"),
                practice=rows("EFGH"),
                dev=rows("IJ"),
                test=rows("KLMN"),
            )
        ],
    )
