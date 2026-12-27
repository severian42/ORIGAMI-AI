"""Three independently checked lessons, one shared adapter, no external downloads."""

from origami import InvariantMemory, ConsequenceVerifier, Consequence, boundary_pair
import argparse


def lesson(desk, number, book):
    # Stand-in for a historical service. Capture sees boolean outcomes only.
    axis = Consequence("points", "Eligible.", "Ineligible.")
    snapshot = ConsequenceVerifier.capture_boundaries(
        desk, [axis], lambda d, q, x: x >= number, low=0, high=16, budget=5
    )
    pairs = []

    def prompt(ticket, x):
        s = f"{desk} queue, ticket {ticket}. Customer has {x} points. Eligible?"
        book[s] = "A" if x >= number else "B"
        return s

    for ticket in range(12):
        k = ticket % 4
        if k == 0:
            p = boundary_pair(snapshot, "points", lambda x: prompt(ticket, x))
        else:
            limit = snapshot["limits"]["points"]
            p = prompt(ticket, limit + k), prompt(ticket, limit - k - 1)
        pairs.append(p)
    return dict(pairs=pairs[:8], checks=pairs[8:], edges=[0, 4])


def main(model, backend, history, receiver):
    labels = {}

    def verify(text, label):
        return labels.get(text) == label

    audit = [
        f"Received by {desk}. A balance of {n} points. Eligible?"
        for desk in ("Silver", "Gold", "Platinum")
        for n in (6, 10)
    ]
    audit_pairs = []
    reports = []
    retained = False
    with InvariantMemory(model, backend=backend) as engine:
        print("Initial", engine.predict(audit))
        for desk, limit in (("Silver", 5), ("Gold", 8), ("Platinum", 11)):
            decision = engine.teach(**lesson(desk, limit, labels), verify=verify)
            reports.append(decision)
            print(desk, engine.diagnose(reports)["reason"])
            retained |= decision["action"] == "learn"
            pair = (
                f"Customer at {desk} has {limit+1} points. Qualifies?",
                f"Customer at {desk} has {limit-1} points. Qualifies?",
            )
            labels[pair[0]], labels[pair[1]] = "A", "B"
            audit_pairs.append([pair])
            print(
                desk,
                decision["action"],
                decision["replay_pairs"],
                engine.predict(audit),
            )
        print("Expected", ["A", "A", "B", "A", "B", "B"])
        final = engine.predict(audit)
        report = engine.audit(audit_pairs, verify=verify)
        print("Correct out of six at each stage", report["correct"])
        print("Old answers lost", report["any_old_loss"])
        if receiver and retained:
            engine.save_receiver(receiver)
        if history:
            engine.save(history)
        engine.rollback()
        print("Earlier model", engine.predict(audit))
    if receiver:
        if retained:
            with InvariantMemory(model, backend=backend) as clean:
                clean.load_receiver(receiver)
                if final != clean.predict(audit):
                    raise ValueError("Checkpoint mismatch")
                print("Weights-only predictions match")
        else:
            print("No update retained, original model still active")
    if history:
        with InvariantMemory(model, backend=backend) as restored:
            restored.restore(history, verify=verify)
            if final != restored.predict(audit):
                raise ValueError("Replay failed")
            print("Replayed", restored.version, "lessons")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--backend", choices=("auto", "mlx", "hf"), default="auto")
    p.add_argument("--history")
    p.add_argument("--receiver")
    main(**vars(p.parse_args()))
