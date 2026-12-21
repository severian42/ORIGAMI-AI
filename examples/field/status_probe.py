"""Stress-test a status completion. Does an offline signal reach a new service?"""

import argparse

import origami


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Local checkpoint or cached alias")
    parser.add_argument("--backend", choices=["auto", "hf", "mlx"], default="auto")
    parser.add_argument(
        "--device",
        default="auto",
        help="Use cpu for HF on CPU, or auto for the backend default",
    )
    args = parser.parse_args()
    pairs = [
        (f"The {s} is online. Status:", f"The {s} is offline. Status:")
        for s in ("router", "server", "worker")
    ]
    prompt = "The database is online. Status:"
    with origami.from_pretrained(
        args.checkpoint, backend=args.backend, device=args.device
    ) as model:
        signal = model.learn(pairs)
        print(prompt)
        print("Layer | Original | At strength 0.5 | Restored")
        for layer in model.layers:
            trace = model.sweep(prompt, signal, layer=layer)
            at_half = trace["strengths"].index(0.5)
            before, after = (trace["winners"][i] for i in (0, at_half))
            print(
                layer,
                f"{before['token']!r} {before['probability']:.1%}",
                f"{after['token']!r} {after['probability']:.1%}",
                trace["restored"],
                sep=" | ",
            )
        print("Model work", model.work)


if __name__ == "__main__":
    main()
