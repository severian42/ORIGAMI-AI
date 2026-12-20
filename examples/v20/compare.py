"""Private Apple Silicon example with two unrelated natural language decisions."""

import sys
from origami import Intrinsic, Desk, Evidence

booking = Desk(
    "Can I move my dinner booking to Friday?",
    "Could I change the date of my table reservation?",
    "What is the recipe for pancakes?",
)
banking = Desk(
    "My wallet was stolen. Please disable my card.",
    "How can I block a lost debit card?",
    "What is my savings account balance?",
)
other = Desk("Will it rain today?", "Will I need an umbrella?", "Book a train ticket.")
initial = Evidence().put("food", booking).put("money", banking)
with Intrinsic(sys.argv[1] if len(sys.argv) > 1 else "smol") as model:
    for memory in [
        initial,
        initial.put("travel", other),
        initial.put("food", booking.reverse()),
        initial,
    ]:
        answer = model.compare("food", "money", memory=memory)
        print(
            "Did both requests match the same numbered example?",
            answer.answer,
            answer.action,
            answer.work,
        )
    print("Adaptive check", model.compare(booking, banking, mode="adaptive"))
    print("Mixed effect by layer", model.interaction())
