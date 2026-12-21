"""One checkpoint, two receiver checks. No downloads or weight updates."""

import argparse
import json
import origami


def check(bot):
    m = bot.session
    print("Model", m.info["backend"], m.info["device"], "layers", m.layers)
    pairs = [
        (f"The {x} is red. Color:", f"The {x} is blue. Color:")
        for x in ("door", "car", "cup")
    ]
    change = m.learn(pairs)
    for layer in m.layers:
        trace = m.sweep("The boat is red. Color:", change, layer=layer)
        if not trace["restored"]:
            raise RuntimeError("Clean logits changed. Stop and check repeatability.")
        zero = trace["winners"][0]
        edited = trace["winners"][trace["strengths"].index(0.5)]
        print("Layer", layer, "original", zero, "at 0.5", edited)
    # Keep the labels and probe fixed. Reverse only the order of the examples.
    examples = ["The train is red. Color: red", "The bird is blue. Color: blue"]
    prompt = "The boat is red. Color:"
    drafts = [
        m.generate("\n".join([*order, prompt]), max_new_tokens=1)
        for order in (examples, examples[::-1])
    ]
    print("Unedited prompt-order check", drafts)
    if drafts[0] != drafts[1]:
        print("Order changed the top token. Check the prompt before steering.")
    passage = "At the marina, the boat is red. The nearby kayak is blue."
    results = bot.compare_readers(passage, "What color is the boat?")
    print("Fresh draft", repr(results["protect"].draft))
    for name, a in results.items():
        if a.text and passage[a.start : a.end] != a.text:
            raise RuntimeError("Citation mismatch")
        print(name, a.action, repr(a.text), a.start, a.end)
    print("Total model work", json.dumps(m.work))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", help="Local checkpoint folder or cached alias")
    p.add_argument("--backend", choices=["auto", "hf", "mlx"], default="auto")
    args = p.parse_args()
    with origami.autonomous(args.model, backend=args.backend) as engine:
        check(engine)
