"""Local plans, choice binding, and counterbalancing diagnostics."""

import argparse, json, sys
from pathlib import Path
from ..free import Timeline
from .core import views, graph
from .engine import CONFIG, AutonomousBinder
from .factorial import measure_binding
from .stability import binding_stability


def main(argv=None):
    p = argparse.ArgumentParser(prog="origami-bind")
    p.add_argument("action", choices=["demo", "plan", "bind", "measure"])
    p.add_argument("file", nargs="?")
    p.add_argument("--method", choices=list(CONFIG), default="bridge")
    p.add_argument("--model", choices=["smol", "lfm"])
    p.add_argument("--budget", type=int, default=384)
    p.add_argument("--abstain", action="store_true")
    p.add_argument("--explain", action="store_true")
    a = p.parse_args(argv)
    try:
        if a.action == "demo":
            if a.file:
                p.error("Use plan, bind or measure for custom inputs")
            r = dict(
                question="Which badge did the delegate from Clay receive?",
                documents=[
                    "Alden represents Clay.",
                    "Cory represents Fern.",
                    "Alden reports to Dawn, while Cory reports to Beck.",
                    "The badge issued through Beck is red.",
                    "The badge issued through Dawn is green.",
                ],
                choices=["red", "green"],
            )
        else:
            if not a.file:
                p.error("Supply a request file or -")
            r = (
                json.load(sys.stdin)
                if a.file == "-"
                else json.loads(Path(a.file).read_text())
            )
        if not isinstance(r, dict):
            p.error("Expected a JSON object")
        q, d, c = r["question"], r["documents"], r["choices"]
        if a.action == "plan" or (a.action == "demo" and not a.model):
            probes, anchors, used = views("smollm3", q, d, c, a.method)
            method, weight = CONFIG[a.method]
            out = dict(
                route=used,
                requested=a.method,
                links=anchors,
                views=len(probes),
                model_calls=0,
                graph=method,
                graph_vote=graph(q, d, c, method),
                weight=weight,
            )
            if a.explain:
                out.update(template="SmolLM3 preview", prompts=[s for s, _ in probes])
        else:
            if not a.model:
                p.error("A local --model is required")
            with AutonomousBinder(a.model, memory=Timeline(d), context=a.budget) as app:
                out = (
                    measure_binding(app, q, c)
                    if a.action == "measure"
                    else app.bind(
                        q, c, method=a.method, abstain=a.abstain, explain=a.explain
                    )
                )
        if a.action == "measure":
            out["stability"] = binding_stability(out)
        print(json.dumps(out, allow_nan=False, ensure_ascii=False, indent=2))
    except (
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        MemoryError,
        ImportError,
        ArithmeticError,
        OSError,
    ) as err:
        p.error(str(err))


if __name__ == "__main__":
    main()
