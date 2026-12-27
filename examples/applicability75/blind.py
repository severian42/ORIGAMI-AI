"""Freeze decisions from raw messages. This process has no lesson or scoring imports."""

from pathlib import Path
from time import perf_counter
import sys, json, hashlib
from origami import ApplicabilityRouter, EvidenceSkill


def infer(model, backend, folder, blind):
    start = perf_counter()
    p = Path(folder)
    q = Path(blind)
    gate = json.loads((p / "gate.json").read_text())
    inputs = json.loads((q / "inbox.json").read_text())
    prompt_list = inputs["messages"]
    with EvidenceSkill(model, backend=backend, labels=(" home", " store")) as skill:
        r = ApplicabilityRouter(skill, scope="dispatch/v4", terms=inputs["terms"])
        r.load(p / "router.safetensors", sha256=gate["digest"])
        init = perf_counter() - start
        begin = perf_counter()
        planned = r.plan(prompt_list)
        seconds = perf_counter() - begin
        exchange = r.plan([r._swap(s) for s in prompt_list])
        extra = r.plan(inputs["unrelated"]) if inputs["unrelated"] else []
        orders = []
        counts = dict(
            tokens=skill.tokens, positions=skill.positions, retries=skill.retries
        )

        def render(name):
            return [s.format(name) for s in inputs["forms"]]

        for i, d in enumerate(inputs["courses"]):
            skill.rollback()
            if d["digest"]:
                skill.load(q / f"skill{i}.safetensors", sha256=d["digest"])
            receipt = skill.receipt

            def permitted(scope, subject, stamp):
                return scope == r.scope and subject in d["names"] and stamp == receipt

            # A single verified preference read per subject for the full factorial replay.
            defaults = [
                skill.recall(
                    k, render=render, authorize=lambda a, b: permitted(r.scope, a, b)
                )
                for k in d["names"]
            ]
            old = r.plan(d["previous"])
            orders.append(dict(defaults=defaults, regression=old))
        skill.rollback()
        report = dict(
            plans=planned,
            exchanged=exchange,
            extra=extra,
            orders=orders,
            primary_seconds=seconds,
            init=init,
            plan_counts=counts,
            total=perf_counter() - start,
            tokens=skill.tokens,
            positions=skill.positions,
            retries=skill.retries,
            messages_sha=hashlib.sha256(json.dumps(prompt_list).encode()).hexdigest(),
        )
    with (p / "native.json").open("x") as f:
        json.dump(report, f)


if __name__ == "__main__":
    infer(*sys.argv[1:])
