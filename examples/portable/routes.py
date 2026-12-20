"""Ask for the other endpoint of a route. Test the model's own first token.

This explicitly requests a counterfactual role change. The correct edit
would reverse the answer to the original prompt, not make that prompt truer.
"""

import json
import sys
from origami import from_pretrained


def route(a, b, role):
    return f"The train travels from {a} to {b}. Its {role} city is"


def run(model):
    with from_pretrained(model) as m:
        pairs = [
            (route(a, b, "departure"), route(a, b, "arrival"))
            for a, b in [("Berlin", "Rome"), ("Tokyo", "Paris"), ("London", "Berlin")]
        ]
        direction = m.learn(pairs)
        held = [("Paris", "London"), ("Rome", "Paris")]
        controls = ["The capital of France is", "Two plus two equals"]
        checks = [(route(a, b, "departure"), " " + b, " " + a) for a, b in held]
        plan = m.select(
            direction,
            checks,
            protected=controls,
            layer="auto",
            strengths=(0.1, 0.2, 0.35, 0.55),
        )
        outcomes = []
        for a, b in [("London", "Paris"), ("Paris", "Rome")]:
            q = route(a, b, "departure")
            before = m.generate(q, max_new_tokens=1)
            after = m.generate(q, plan=plan, max_new_tokens=1)
            prompt_only = m.generate(route(a, b, "arrival"), max_new_tokens=1)
            assert plan.action != "preserve" or before == after
            outcomes.append(
                dict(origin=a, goal=b, before=before, after=after, reworded=prompt_only)
            )
        return dict(
            action=plan.action,
            trials=plan.trials,
            checks=plan.reads,
            outcomes=outcomes,
            work=m.work,
        )


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), indent=2))
