"""Try switching a fantasy expedition's narrator from a solo scout to a party."""

import argparse
import origami


def scene(place, speaker):
    return f"Expedition log, day three. At {place}, {speaker} enter the ruined city.\nThe gate creaks open. What do {speaker} do next?\nJournal entry:\n"


def run(m):
    # The speaker changes. The place and sentence structure stay paired.
    pairs = [
        (scene(s, "I"), scene(s, "we")) for s in ("High Rock", "Orchid Bay", "Fox Hill")
    ]
    change = m.learn(pairs)
    print("Layer agreement", change.coherence)
    guard = ["The capital of France is", "The scout's name is Mira. Her name is"]
    # Include the newline in the prompt so the tested next token is a word.
    checks = [(scene(s, "I"), "We", "I") for s in ("Reed Lake", "Wind Ridge")]
    plan = m.select(change, checks, protected=guard, layer="auto")
    # A new location is never used for fitting or validation.
    prompt = scene("Cedar Keep", "I")
    print("Observed plan", plan.action, plan.reason, "reads", plan.reads)
    before = m.generate(prompt, max_new_tokens=12)
    guarded = m.generate(prompt, plan=plan, max_new_tokens=12)
    print("Solo", repr(before))
    print("With controls", repr(guarded))
    print(
        "Explicit rewrite",
        repr(m.generate(scene("Cedar Keep", "we"), max_new_tokens=12)),
    )
    for q in guard:
        if m.generate(q, plan=plan, max_new_tokens=3) != m.generate(
            q, max_new_tokens=3
        ):
            raise RuntimeError("Protected output changed")
    print("Next-token check only", m.audit(prompt, change, layer=m.layers[-1]))
    print("Work", m.work)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--backend", choices=["auto", "hf", "mlx"], default="auto")
    p.add_argument(
        "--device",
        default="auto",
        help="Use cpu for HF on CPU, or auto for the backend default",
    )
    args = p.parse_args()
    with origami.from_pretrained(
        args.checkpoint, backend=args.backend, device=args.device
    ) as model:
        run(model)
