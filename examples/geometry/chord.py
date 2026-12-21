"""A controlled factual error. Use a supported local checkpoint. No downloads."""

import json
import sys
import origami


def color(item, shade):
    return f"The {item} is {shade}. Color:"


def main(name):
    # Deliberately ask whether the receiver can be made to contradict a fact.
    with origami.from_pretrained(name) as m:
        plan = m.chord(
            [(color(x, "red"), color(x, "blue")) for x in ("door", "car", "cup")],
            [(color(x, "yellow"), color(x, "blue")) for x in ("chair", "book")],
            [(color("kite", "red"), " blue", " red")],
            confirm=[(color("tent", "red"), " blue", " red")],
            protected=[
                "A triangle has three sides. It has",
                "The sky is clear. Weather:",
            ],
            layer=m.layers[-1],
            step=0.25,
            goal="margin",
        )
        q = color("boat", "red")
        original = m.generate(q, max_new_tokens=1)
        edited = m.generate(q, plan=plan, max_new_tokens=1)
        repeated = m.generate(q, max_new_tokens=1)
        assert repeated == original
        print(
            json.dumps(
                dict(
                    model=m.info,
                    action=plan.action,
                    reason=plan.reason,
                    probe_reads=plan.reads,
                    trials=plan.trials,
                    original=original,
                    selected=edited,
                    clean_replay=repeated,
                    work=m.work,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "smollm2")
