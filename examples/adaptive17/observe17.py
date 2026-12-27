"""One checkpoint and phase. Never pass evaluation labels to the receiver."""

from pathlib import Path
import sys, time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify16"))
from acquire16 import acquire, ReceiverCorrector, mx, _atomic, _read, digest


def run(root, prev, key, path, phase):
    if phase not in ("extra", "test", "pilot"):
        raise ValueError("Unexpected phase")
    dest = root / f"{key}-{phase}-bank.json"
    if dest.exists():
        raise FileExistsError(dest)
    mx.set_cache_limit(700 * 2**20)
    prompts = [u["prompt"] for u in _read(root / (phase + ".json"))["rows"]]
    start = time.monotonic()
    with ReceiverCorrector(path) as c:
        if c._stamp != _read(prev / (key + "-policy.json"))["state"]:
            raise ValueError("Model mismatch")
        if phase == "test":
            from origami.evolve.adaptive_verify import _load_route, _new

            cfg = _load_route(root / f"{key}-adaptive.json", c._stamp)
            for p in prompts:
                _new(cfg, p)
        print(key, phase, len(prompts), c._stamp, flush=True)
        t = time.monotonic()
        got = acquire(c._runner.n, prompts, root, True)
        if c._runner.n.fold.identifier() != c._stamp:
            raise RuntimeError("Parameter drift")
        _atomic(
            dest, dict(**got, inputs=digest(prompts), state=c._stamp, setup=t - start)
        )
        print(key, "done", got["elapsed"], got["peak"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
