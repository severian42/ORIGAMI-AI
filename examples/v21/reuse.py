"""Session example. Run with 'smol' or 'lfm' on a configured Apple Silicon Mac."""

import sys
from origami import Continuous

if __name__ == "__main__":
    with Continuous(sys.argv[1] if len(sys.argv) > 1 else "smol") as engine:
        page = engine.capture(
            (
                "The bus was delayed by twenty minutes.",
                "The bus arrived twenty minutes late.",
            ),
            ("A boat crossed the lake.", "The cook washed the dishes."),
        )
        print("model", engine.kind, "write layer", engine.layer)
        print(
            "similarity estimates on 0–9 scale", [round(9 * s, 3) for s in page.values]
        )
        print("measured once", page.encoder_tokens, "encoder positions")
        questions = (
            "Is A above 3?",
            "Is B below 6?",
            "Is A greater than B?",
            "Is A less than B?",
        )
        for mode in ("local", "mixed", "text", "off"):
            response = engine.ask(page, *questions, mode=mode)
            print(mode, response.words, response.work)
            assert response.work["encoder"] == 0
        print(
            "new wording",
            engine.ask(page, "Is the first pair more similar than the second?").words,
        )
