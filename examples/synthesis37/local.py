"""Run a fresh, synthetic two-queue support exercise on a local model."""

from pathlib import Path
import argparse, json
from origami.evolve import Evolve, EvolveConfig


def cases():
    phrases = [
        ("The sign-in page rejects my password", "The renewal cost is wrong"),
        ("Unlock my user account", "Refund a payment"),
        ("Replace my missing login code", "The invoice has a duplicate line"),
        ("Change the password on my account", "I paid for the same item twice"),
        ("My login token keeps expiring", "What is this charge on the bill"),
        ("Help me get back into my profile", "Explain my monthly fee"),
        ("I cannot authenticate on my phone", "I want a credit on my next bill"),
        (
            "I lost access after replacing my phone",
            "The amount on the receipt is incorrect",
        ),
    ]

    def make(i):
        a, b = phrases[i // 24]
        y = (i // 2 + i // 5) % 2
        msg = [a, b][y]

        def render(l, r):
            return [
                f"Request {i}: {msg}. Route A {l}, B {r}.\nQueue:",
                f"{i} / {msg}\nChoose A for {l} or B for {r}.\nLetter:",
                f"Team A = {l}. Team B = {r}.\nTicket {i}: {msg}.\nAssignment:",
                f"Case {i} reads '{msg}'.\n{l} (A) or {r} (B)?\nAnswer:",
            ]

        pairs = list(zip(render("access", "billing"), render("billing", "access")))
        return dict(
            id=str(i),
            x=pairs[2 if 96 <= i < 144 else 3 if i >= 168 else 0],
            alt=pairs[1],
            y=y,
        )

    return [make(i) for i in range(192)]


def main(model, backend, device, selective):
    data = cases()
    cfg = EvolveConfig(depth=2, batch=8, candidates=0, tokens=6)
    with Evolve(
        model, backend=backend, device=device, config=cfg, max_weight_gb=8
    ) as e:
        params = e.fold.identifier()
        r = e.synthesize_receiver(
            train=data[:72],
            development=data[72:96],
            verification=data[96:144],
            protected=data[144:168],
            labels=[" A", " B"],
            inverse=[1, 0],
            selective=selective,
        )
        r.verify()
        fresh = data[168:]
        out = r.predict([dict(id=x["id"], x=x["x"]) for x in fresh])
        if e.fold.identifier() != params:
            raise ValueError("Model state changed")
        complete = sum(
            a["indices"] == [b["y"], 1 - b["y"]] for a, b in zip(out["rows"], fresh)
        )
        print(
            json.dumps(
                dict(
                    backend=e.backend,
                    explanation=r.explain(),
                    decision=r.report["decision"],
                    correct_pairs=complete,
                    pairs=len(fresh),
                    retained_bytes=r.report["retained_bytes"],
                    test_work=out["work"],
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--backend", choices=("hf", "mlx"), required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--selective", action="store_true")
    main(**vars(p.parse_args()))
