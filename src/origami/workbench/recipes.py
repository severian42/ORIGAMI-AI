"""Artificial prompts only. Shared by the recorder and the live workbench."""

MODELS = {
    "smollm2": "SmolLM2 · 360M",
    "qwen2.5": "Qwen2.5 · 0.5B",
    "qwen3": "Qwen3 · 1.7B",
    "smol": "SmolLM3 · 3B",
    "lfm": "LFM3 · 1.7B",
}


def colors():
    return dict(
        pairs=[
            [f"The {item} is {color}. Color:" for color in ("red", "blue")]
            for item in ("door", "car", "cup")
        ],
        prompt="The boat is red. Color:",
    )


def sentiment():
    return dict(
        pairs=[
            [f"I {mood} the {item}. Sentiment:" for mood in ("hate", "love")]
            for item in ("movie", "meal", "show")
        ],
        prompt="I hate the book. Sentiment:",
    )


def country():
    return dict(
        pairs=[
            [f"{city} is in" for city in pair]
            for pair in (("Lyon", "Rome"), ("Paris", "Milan"), ("Nice", "Venice"))
        ],
        prompt="Marseille is in",
    )


def passage():
    return dict(
        passage="The night train leaves from Cedar Junction at 9 pm. The morning express departs from Willow Creek at 7 am. Both trains arrive at Harbor Station.",
        question="Where does the morning express depart from?",
    )


def missing():
    return dict(
        passage="At the spring fair, the design prize went to Mira Lane. The science prize went to Robin Chen. The jury will publish its full report on Friday.",
        question="Who won the music prize?",
    )


EXAMPLES = {
    "Color shift": colors(),
    "Sentiment": sentiment(),
    "Geography": country(),
    "Train schedule": passage(),
    "Missing evidence": missing(),
    "Boat color": {
        "passage": "At the marina, the boat is red. The nearby kayak is blue.",
        "question": "What color is the boat?",
    },
}


def run(bot, inputs):
    from dataclasses import asdict

    m = bot.session
    before = m.work
    if "calibration" in inputs:
        from .calibrate import run_calibration

        result = run_calibration(m, inputs["calibration"])
    elif "pairs" in inputs:
        # Text aliases, e.g. case-folding tokenizers, must not inflate support.
        pairs = [tuple(tuple(m._ids(s)) for s in pair) for pair in inputs["pairs"]]
        probe = tuple(m._ids(inputs["prompt"]))
        if any(a == b for a, b in pairs) or len(set(pairs)) != len(pairs):
            raise ValueError(
                "Examples collapse to identical tokens. Try distinct pairs."
            )
        if any(probe in pair for pair in pairs):
            raise ValueError("Probe matches a training example after tokenization.")
        relation = m.learn(inputs["pairs"])
        layers = [m.sweep(inputs["prompt"], relation, layer=i) for i in m.layers]
        result = dict(
            layers=layers, coherence=list(map(float, relation.coherence)), width=m.width
        )
    else:
        answers = bot.compare_readers(inputs["passage"], inputs["question"])
        result = dict(answers={k: asdict(v) for k, v in answers.items()})
    result.update(work={k: v - before[k] for k, v in m.work.items()})
    return result
