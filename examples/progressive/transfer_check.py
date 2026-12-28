"""Fresh transfer panel. Keep the final SVG revision mounted for every question."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter
from course import bind, compare
from evaluate import ARMS, load, save
from score import count


def panel(root, clinc):
    course = load(root / "course.json")
    if hashlib.sha256(clinc.read_bytes()).hexdigest() != course["sources"]["calls1"]:
        raise ValueError("Use the original CLINC150 file")
    prior = course["data"] + load(root / "outside.json")
    used = {
        c["prompt"].split("\n")[1].casefold()
        for q in prior
        for c in q["cases"]
        if q["skill"] == "calls"
    }
    utterances = []
    for category in ("shopping_list", "shopping_list_update"):
        rows = sorted(
            {
                " ".join(t.split())
                for t, k in load(clinc)["test"]
                if k == category and " ".join(t.split()).casefold() not in used
            }
        )
        random.Random(1234).shuffle(rows)
        if len(rows) != 18:
            raise ValueError("Expected 18 remaining utterances per class")
        utterances.append(rows)
    result = []
    for i in range(18):
        alt = i >= 9
        x = i + 62
        for k in ("python", "calls", "math", "svg"):
            cases = []
            for j in (0, 1):
                verb = ["Decrease", "Increase"][j]
                if k == "python":
                    task = "Write a Python expression using x. No assignment."
                    text = (
                        f"Change x by {'adding' if j else 'subtracting'} {x}."
                        if alt
                        else f"{verb} x by {x}."
                    )
                    answer = f"x{'+' if j else '-'}{x}"
                elif k == "calls":
                    task = (
                        "Pick the appropriate cart function for this request."
                        if alt
                        else "Select cart.show() or cart.update()."
                    )
                    text = utterances[j][i]
                    answer = ["cart.show()", "cart.update()"][j]
                elif k == "math":
                    task = "Give the resulting integer."
                    text = (
                        f"What is {x} {'plus' if j else 'minus'} seven?"
                        if alt
                        else f"{verb} {x} by 7."
                    )
                    answer = str(x + 7 * (2 * j - 1))
                else:
                    task = "Write one SVG circle or rect element without styling."
                    text = (
                        f"Use {x} as the {'side of a square' if j else 'radius of a circle'}."
                        if alt
                        else f"Draw a {'square of side' if j else 'circle of radius'} {x}."
                    )
                    answer = (
                        f'<rect width="{x}" height="{x}"/>'
                        if j
                        else f'<circle r="{x}"/>'
                    )
                cases.append(
                    dict(
                        skill=k,
                        prompt=f"{task} One line only.\n{text}\nAnswer:",
                        answer=answer,
                    )
                )
            random.Random(i).shuffle(cases)
            result.extend(cases)
    prompts = {r["prompt"] for r in result}
    if len(prompts) != 144 or prompts.intersection(
        c["prompt"] for s in prior for c in s["cases"]
    ):
        raise ValueError("Repeated prompt")
    return result


def evaluate(path, root, clinc, backend):
    cases = panel(root, clinc)
    for mode in ("base", *ARMS):
        dest = root / (mode + "-transfer.json")
        if not dest.exists():
            m, j, _ = bind(path, root, "evolve" if mode == "base" else mode, backend)
            run = m.open_run(j)
            latest = [
                s["skill"]
                for s in run.report()["lessons"]
                if s["method"] == "native" and s["approved"]
            ][-1]
            if (
                latest != "svg"
                or m.memory.active
                != load(root / (("evolve" if mode == "base" else mode) + ".json"))[
                    "active"
                ]
            ):
                raise ValueError("Changed final adapter")
            start = perf_counter()
            with m.serve(required=["svg"]) as ask:
                out = ask(
                    None if mode == "base" else latest, [q["prompt"] for q in cases]
                )
            elapsed = perf_counter() - start
            records = {}
            for k in ("python", "calls", "math", "svg"):
                flags = [
                    compare(k, q["answer"], y)
                    for q, y in zip(cases, out, strict=True)
                    if q["skill"] == k
                ]
                records[k] = dict(**count(flags), altered=count(flags[18:])["pairs"])
            save(dest, dict(answers=out, counts=records, seconds=elapsed))
        print(mode, load(dest)["counts"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("clinc", type=Path)
    p.add_argument("--backend", choices=("hf", "mlx"), default="mlx")
    a = p.parse_args()
    evaluate(a.model, a.study, a.clinc, a.backend)
