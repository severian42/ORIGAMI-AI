"""Offline strategy discovery and Evolve job preparation on artificial requests.

The toy editor and solver are deterministic. No model download or weight update.
Run from the checkout after installing the working tree.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from origami import Evolve, EvolveJob
from origami.evolve.harness import Harness


def prompts(noun):
    return (f"Count {noun} records.", f"Add up {noun} quantities.")


def cases(noun):
    return dict(zip((noun + "-a", noun + "-b"), prompts(noun)))


def solver(inputs, tip):
    # The mock receiver initially assumes every question asks for a raw value.
    result = []
    for q in inputs:
        if "Count" in q and "rows" in tip:
            result.append("count")
        elif "Add up" in q and "quantities" in tip:
            result.append("sum")
        else:
            result.append("list")
    return result


def editor(review):
    if review.role == "general":
        return "Count rows."
    if review.role == "domain":
        return "Sum quantities."
    return " ".join(t.strategy for t in review.trials if t.score)


def run(directory):
    scope = "reporting/toy-model/checker-1"
    practice, confirm = cases("tea"), cases("coffee")
    teach = {**cases("rice"), **cases("oats")}
    expected = {
        k: label
        for name in ("tea", "coffee", "rice", "oats")
        for k, label in zip(cases(name), ("count", "sum"))
    }

    def verify(key, answer):
        return answer == expected[key]

    loop = Evolve.harness(scope=scope, budget=20, rounds=1)
    r = loop.discover(practice, confirm, solve=solver, edit=editor, verify=verify)
    print("Practice scores", [t.score for t in r.trials])
    if not r.adopted:
        print("Keep the original behavior")
        return
    loop.save(directory / "strategies.json")
    reopened = Harness.load(directory / "strategies.json", scope=scope)
    lessons = reopened.lessons(teach, solve=solver, verify=verify)
    print("Confirmed guidance", reopened.strategy)
    print("First unhinted row", lessons[0].training_row())
    # Each item has two independently checked, opposing requests. Refuse partial pairs.
    if len(lessons) != len(teach):
        raise RuntimeError("Check incomplete teaching pairs")
    rows = [
        dict(
            skill="reports", role="teach", group=r.key.split("-")[0], **r.training_row()
        )
        for r in lessons
    ]
    for role, noun in (("dev", "nuts"), ("test", "beans")):
        for q, y in zip(prompts(noun), ("count", "sum")):
            rows.append(
                dict(skill="reports", role=role, group=noun, prompt=q, answer=y)
            )
    for code in ("XX1", "XX2"):
        rows.append(
            dict(
                skill=None,
                role="protected",
                group="copy",
                prompt=f"Copy the reference {code}.",
                answer=code,
            )
        )
    job = EvolveJob.from_rows(rows, kinds={"reports": "exact"})
    print("Prepared job", job.fingerprint, "No weights trained")
    return job


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Path(tmp))
