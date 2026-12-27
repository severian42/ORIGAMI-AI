"""Learn two unrelated skills, then route new tickets without a joint training set."""

import argparse
from pathlib import Path
from itertools import product
from origami import LatentComposer

# Each row gives two descriptions of the same type of case, verified by a curator.
CURATED = {
    "request": [
        ("I lost my suitcase", "My luggage is missing"),
        ("Can you find my missing bag?", "I cannot find my baggage"),
        ("Where is my luggage?", "My suitcase did not arrive"),
        ("A lost bag report", "Help me track down my missing luggage"),
        ("My payment failed", "The transaction was declined"),
        ("The charge would not go through", "My card was declined"),
        ("I cannot make a payment", "This purchase has been rejected"),
        ("My debit card was rejected", "The payment keeps failing"),
        ("I need to change seats", "Please reassign my seat"),
        ("I want an aisle seat", "Can I switch my seat?"),
        ("Can I choose another seat?", "I need a new seat assignment"),
        ("Move me to a window seat", "Please change my seating"),
        ("I need to cancel the trip", "Please cancel my booking"),
        ("I cannot travel anymore", "I want to cancel my reservation"),
        ("Please call off this trip", "Cancel this ticket"),
        ("I have to cancel my holiday", "Remove the booking"),
    ],
    "service": [
        ("Local railway", "Travel by train"),
        ("At the railway station", "At the train platform"),
        ("Train conductor", "Rail service"),
        ("Train tickets", "Railway journey"),
        ("An airport", "An airline"),
        ("By airplane", "Air travel"),
        ("Airport terminal", "Flight departure"),
        ("On a plane", "On a flight"),
        ("At a hotel", "Overnight accommodation"),
        ("My hotel room", "Hotel guest services"),
        ("Hotel reservation desk", "Hotel reception"),
        ("Hotel check in", "Checking into my room"),
        ("Cruise ship", "A boat trip"),
        ("By ferry", "Passenger boat"),
        ("Cruise port", "Port for ships"),
        ("Ferry crossing", "Travel by ship"),
    ],
}
REQUESTS = ["My luggage never arrived.", "My credit card payment was declined."]
SERVICES = ["My train journey", "My airline flight"]
NAMES = (" Alice", " Bob", " Tom", " Lucy")


def exercise(m):
    report = m.calibrate()
    print("Attention sites", report["sites"])
    if report["action"] != "ready":
        print("Receiver calibration failed. Preserve the original model.")
        return []
    records = {
        name: {"request": a, "service": b}
        for name, (a, b) in zip(
            NAMES,
            product(
                ["Find a missing suitcase", "A rejected payment"],
                ["Railway travel", "Airline travel"],
            ),
        )
    }
    outcomes = []
    for expected, (a, b) in zip(NAMES, product(REQUESTS, SERVICES)):
        result = m.compose({"request": a, "service": b}, records)
        print(a, b, "→", result["answer"] or "abstained", "expected", expected)
        outcomes.append(result["answer"])
    print("Solved", sum(a == b for a, b in zip(outcomes, NAMES)), "of 4")
    return outcomes


def demo(model, backend, save):
    with LatentComposer(model, backend=backend) as m:
        for field, pairs in CURATED.items():
            source = set(pairs)
            info = m.fit(field, pairs, verify=lambda a, b: (a, b) in source)
            print(field, "supported directions", info["rank"])
            if save:
                m.save_skill(field, Path(save) / (field + ".safetensors"))
        original = exercise(m)
        for field in CURATED:
            m.remove(field)
        if m.skills:
            raise RuntimeError("Removal failed")
    if save:
        with LatentComposer(model, backend=backend) as restored:
            for field in reversed(CURATED):
                restored.load_skill(field, Path(save) / (field + ".safetensors"))
            if original != exercise(restored):
                raise RuntimeError("Different answers after reload")
            print("Reopened in reverse order, same answers")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--backend", choices=("hf", "mlx", "auto"), default="auto")
    p.add_argument("--save", help="Existing empty private directory")
    demo(**vars(p.parse_args()))
