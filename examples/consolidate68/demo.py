"""Three local binary lessons, held-out audit, standalone adapter and rollback."""

import argparse
from origami import InvariantConsolidator


def lessons():
    # Different words for each split. The verifier uses the underlying event type.
    fixtures = [
        (("ship", "track"), ("cancel", "stop"), ("order", "parcel", "shipment")),
        (("renew", "extend"), ("end", "close"), ("plan", "membership", "contract")),
        (("reserve", "book"), ("return", "release"), ("room", "desk", "court")),
    ]
    book = {}
    stream = []
    held = []
    for yes, no, objects in fixtures:
        rows = []
        for j in range(14):
            subject = objects[j % 3]
            pair = []
            for y, verbs in zip("AB", (yes, no)):
                action = verbs[j % 2]
                if j < 8:
                    q = f"Ticket {j}. Please {action} the {subject}."
                elif j < 10:
                    q = f"Case {j}. Can you {action} my {subject}?"
                else:
                    q = f"Regarding the {subject}, I would like to {action} it."
                if q in book:
                    raise RuntimeError("Duplicate fixture")
                book[q] = y
                pair.append(q)
            rows.append(pair)
        stream.append(dict(pairs=rows[:8], checks=rows[8:10]))
        held.append(rows[10:])
    return stream, held, lambda text, label: book[text] == label


def main(model, backend, save):
    stream, held, verify = lessons()
    prompts = [s for g in held for p in g for s in p]
    with InvariantConsolidator(model, backend=backend) as session:
        base = session.predict(prompts, trace=True)
        changed = False
        for lesson in stream:
            record = session.teach(**lesson, verify=verify)
            changed |= record["action"] == "learn"
            print(
                "Lesson",
                record["version"],
                record["action"],
                "chosen trial",
                record["chosen"],
            )
        report = session.audit(held, verify=verify)
        final = session.predict(prompts, trace=True)
        print("Correct out of 24, starting with frozen", report["correct"])
        print("Correct pairs out of 12", report["complete"])
        for row in report["lessons"]:
            print(
                "Lesson",
                row["lesson"],
                "lost later",
                row["lost_later"],
                "relative drift on stable answers",
                row["relative_change_on_stable"],
            )
        print(prompts[0], final["answers"][0], "expected A")
        if save and changed:
            session.save_receiver(save)
        if save and not changed:
            print("No update retained. No checkpoint written.")
        while session.version:
            session.rollback()
        if session.predict(prompts, trace=True) != base:
            raise RuntimeError("Rollback failed")
        print("Base restored")
    if save and changed:
        with InvariantConsolidator(model, backend=backend) as fresh:
            fresh.load_receiver(save)
            if fresh.predict(prompts, trace=True) != final:
                raise RuntimeError("Checkpoint mismatch")
            print("Weights-only predictions match")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--backend", choices=("auto", "hf", "mlx"), default="auto")
    p.add_argument("--save", help="New local path for a research .safetensors file")
    main(**vars(p.parse_args()))
