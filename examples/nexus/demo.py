"""Two tiny, resumable paired lessons with synthetic data. No downloads."""

import argparse, random
from pathlib import Path
from lessons import synthetic
from origami import ContinualLearner


def lesson(skill, seed):
    rng = random.Random(seed)

    def rows(n, style):
        return sum((synthetic(skill, k, style(k), rng) for k in range(n)), [])

    return dict(
        name=skill, teach=rows(12, lambda k: k % 3), dev=rows(4, lambda k: 3)
    ), dict(name=skill, test=rows(8, lambda k: 4))


def demo(model, memory):
    guards = [
        dict(prompt="What is 3+2?\nA. 5\nB. 7\nAnswer:", answer="A", options="AB"),
        dict(
            prompt="Which is a color?\nA. apple\nB. blue\nAnswer:",
            answer="B",
            options="AB",
        ),
    ]
    guards_test = [
        dict(prompt="4 + 3 =", answer="7"),
        dict(prompt="5 + 3 =", answer="8"),
    ]
    plan = [lesson("dispatch", 930), lesson("handoff", 931)]
    prompt = "Case 701. Reserve a pickup for F.\nReply:"
    with ContinualLearner(model, memory) as engine:
        for train, _ in plan[len(engine.history) :]:
            event = engine.learn(**train, protect=guards)
            print(event["name"], event["accepted"], event["selection"])
        print("original", engine.generate(prompt, stage=0))
        current = engine.generate(prompt)
    with ContinualLearner(model, memory) as resumed:
        if current != resumed.generate(prompt):
            raise RuntimeError("Restart mismatch")
        print("after reopening", current)
        if not (Path(memory) / "audit-02.json").exists():
            print(
                "audit",
                resumed.audit([test for _, test in plan], protected=guards_test),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("memory", type=Path)
    a = p.parse_args()
    demo(a.model, a.memory)
