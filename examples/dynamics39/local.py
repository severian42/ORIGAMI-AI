"""Learn a route interpreter without giving the learner a compass rule."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from origami.evolve import discover_dynamics, resolve_commands
from worlds import SYMBOLS, records, read, other, make


def check(steps):
    # Only the simulator knows the answer. Replace it with your trusted application.
    return other("route", [SYMBOLS.index(s) for s in steps])


def example():
    seen = set()

    def panel(seed, n):
        cases = make("route", n, 16, seed, seen)
        return records(cases, [other("route", s) for s in cases])

    return discover_dynamics(
        SYMBOLS,
        query=check,
        verification=panel(12, 13),
        protected=panel(13, 15),
        budget=32,
    )


def demo(model=None, backend="mlx"):
    r = example()
    print(r.explain())
    if not r.accepted:
        return
    print(r.report["program"])
    print("Order A", r.predict(["pel", "zir"], trace=True))
    print("Order B", r.predict(["zir", "pel"], trace=True))
    print("Separating tests", r.distinctions())

    def probe(prefix, phrase, suffix):
        known = {"a step": "zir", "clockwise": "pel", "counterclockwise": "vak"}
        return check(prefix + (known[phrase],) + suffix)

    aliases = resolve_commands(
        r, ["a step", "clockwise", "counterclockwise"], probe=probe, budget=96
    )
    print("Paid probes", aliases.report["checks"])
    print(aliases.predict(["clockwise", "a step"], trace=True))
    if model is None:
        return
    from expressions import build
    from language import checker, engine, source

    with TemporaryDirectory() as base, engine(model, backend) as e:
        root = Path(base)
        build(root / "phrases")
        panels = {
            key: source(root, key) for key in ("train", "dev", "verify", "protect")
        }
        checks = {p: checker(root, k) for k, rows in panels.items() for p in rows}
        binding = e.bind_dynamics(
            r,
            train=panels["train"],
            development=panels["dev"],
            verification=panels["verify"],
            protected=panels["protect"],
            probe=lambda a, p, b: checks[p](a, p, b),
        )
        print(binding.report["decision"])
        print(
            binding.predict(
                ["yaw to starboard", "push ahead a single tile"], trace=True
            )
        )
        print("Canonical path", binding.predict(["pel", "zir"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--backend", choices=("hf", "mlx"), default="mlx")
    args = p.parse_args()
    demo(args.model, args.backend)
