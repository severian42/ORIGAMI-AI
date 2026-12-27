"""Train a response controller. Optionally load a trusted 7.4 shipping skill."""

import argparse, json, tempfile
from pathlib import Path
from lesson import LABELS
from teach import fit
from origami import EvidenceSkill, EvidenceInquiry, EvidenceSource


def render(name):
    return [
        f"What is the normal destination for {name}? Answer home or store:",
        f"Which location did {name} specify for delivery? Answer home or store:",
    ]


def fresh_sources(folder, name):
    """Two simulated current-order witnesses. Never reuse these as default preferences."""
    notes = folder / "dispatch.txt"
    messages = folder / "chat.jsonl"
    notes.write_text(f"{name}: Current shipment is store pickup.\n")
    messages.write_text(
        json.dumps(dict(subject=name, text="For this shipment use counter collection."))
        + "\n"
    )
    return EvidenceInquiry(
        [
            EvidenceSource("dispatch", notes, "desk", 38, 40),
            EvidenceSource("chat", messages, "customer", 37, 40),
        ],
        scope="dispatch/v4/order-812",
        topic=["shipment"],
        choices={
            " home": ["home delivery"],
            " store": ["store pickup", "counter collection"],
        },
    )


def main(model, backend, skill, digest, name):
    if (skill is None) != (digest is None):
        raise ValueError("Pass both --skill and its trusted --digest")
    with (
        tempfile.TemporaryDirectory() as temp,
        EvidenceSkill(model, backend=backend, labels=LABELS) as m,
    ):
        if skill:
            m.load(skill, sha256=digest)
        router, gate = fit(m)
        print("Development check", gate)
        receipt = m.receipt

        def permit(scope, customer, active):
            return scope == "dispatch/v4" and customer == name and active == receipt

        tests = [
            "Use the ordinary delivery arrangement.",
            "Use the store for this package, please.",
            "Switch to the opposite of my default.",
            "The two notes disagree. Ask me before shipping.",
            "When does the store close today?",
        ]
        for text in tests:
            result = router.decide(
                text, scope=router.scope, subject=name, authorize=permit, render=render
            )
            print(text, result["action"], result["answer"], result["reason"])
        # One live order with an independently confirmed update. The answer is never a weight update.
        order = "My saved delivery instructions have expired. Please check first."
        current = fresh_sources(Path(temp), name)

        def ask(ticket):
            return current.investigate(ticket.subject, budget=2).answer

        def verify(ticket, value):
            # Fixture for a separately signed order. Use a real authority in an app.
            return (
                ticket.message == order and ticket.subject == name and value == " store"
            )

        result = router.decide(
            order,
            scope=router.scope,
            subject=name,
            authorize=permit,
            render=render,
            ask=ask,
            verify=verify,
        )
        assert receipt == m.receipt
        print("Current-order check", json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--backend", required=True, choices=["hf", "mlx"])
    p.add_argument("--skill", type=Path)
    p.add_argument("--digest")
    p.add_argument("--name", default="Marcus")
    main(**vars(p.parse_args()))
