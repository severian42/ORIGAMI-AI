"""Build a real stopped-generation Evolve lesson, separate from the nine-logit study."""

from pathlib import Path
import argparse

from origami import RSI
from origami.evolve import starter, save_lesson
from corpus import fetch, prompts
from prepare import prompt


def build(data, arch):
    text = fetch(data, "text")

    def panel(name):
        result = []
        for i, label in fetch(data, name):
            for question, y in zip(prompts(text[i]), (label, 8 - label)):
                result.append(
                    dict(
                        prompt=prompt(question, arch),
                        answer=str(y + 1),
                        pair=f"role-{i}",
                    )
                )
        return result

    lesson = starter()
    dev = panel("dev")
    lesson.update(
        lessons=panel("train"),
        discover=dev[:12],
        calibration=dev[12:24],
        scaffold="",
        settings=dict(
            steps=136,
            rounds=1,
            lr=0.0004,
            seed=3407,
            tokens=6,
            stop="line",
            depth=4,
            rank=8,
            batch=16,
        ),
    )
    lesson["validation"]["target"] = dev[24:]
    lesson["test"]["target"] = panel("test")
    return RSI.mastery(lesson)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--arch", required=True, choices=["q3", "s3"])
    a = p.parse_args()
    save_lesson(build(a.cases, a.arch).lesson(), a.output)
    print(
        "Review the prompts and replace the example protection panels before deployment."
    )
