"""Lock Evolve trajectories before access to any audit outcomes."""

import argparse, time
from pathlib import Path
from panel import panels, SKILLS, GUARDS
from origami.evolve.homeostasis import HomeostaticLearner, HomeostasisConfig
from origami.evolve.nexus import _atomic, _read, digest


def designs():
    out = {}
    for name, modes, cycles, seed, order in [
        ("continuation", ["paired", "replay", "point", "shuffled"], 6, 73, SKILLS),
        ("unconditional", ["replay", "paired"], 6, 73, SKILLS),
        ("original", ["replay", "paired"], 3, 73, SKILLS),
        ("qwen", ["paired", "replay"], 3, 73, SKILLS),
        ("reverse", ["replay", "paired"], 3, 42, SKILLS[::-1]),
    ]:
        for mode in modes:
            out[f"{name}-{mode}"] = (name, mode, cycles, seed, order)
    return out


def train(model, name, root, data):
    import mlx.core as mx

    mx.set_cache_limit(720 * 1024**2)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    teach = panels(data, "teach")
    dev = panels(data, "dev")
    t = time.monotonic()
    session = None
    for key, (source, mode, cycles, seed, order) in designs().items():
        if source != name:
            continue
        path = root / key
        cfg = HomeostasisConfig(seed=seed, mode=mode)
        if session is None:
            session = HomeostaticLearner(model, config=cfg)
            print(name, session.profile, session.n.fold.count, flush=True)
        else:
            session.config = cfg
        started = time.monotonic()
        result = session.fit(
            teach,
            dev,
            order=order * cycles,
            protect=GUARDS,
            folder=path,
            seconds=5400,
            unconditional=source == "unconditional",
        )
        events = [_read(p) for p in sorted(path.glob("v*/decision.json"))]
        if len(events) != len(order) * cycles:
            raise RuntimeError("Incomplete curriculum")
        print(
            key,
            len(events),
            round(time.monotonic() - started, 1),
            mx.get_peak_memory(),
            flush=True,
        )
        _atomic(
            path / "locked.json",
            dict(run=digest(result), events=[digest(e) for e in events]),
        )
    _atomic(
        root / (name + ".json"),
        dict(
            profile=session.profile,
            seconds=time.monotonic() - t,
            peak=mx.get_peak_memory(),
            work=dict(session.n.work),
        ),
    )
    session.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument(
        "name", choices=["continuation", "original", "reverse", "qwen", "unconditional"]
    )
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    a = p.parse_args()
    train(a.model, a.name, a.root, a.data)
