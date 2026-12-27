"""Post hoc diagnostic of vocabulary and field position. No model selection."""

from pathlib import Path
import sys, time, shutil
import numpy as np
from origami import order_event, OrderLearner
from origami.evolve.nexus import _read, _atomic, digest
from fit import seal, design
from challenge14 import Prefix

WORDS = [
    (("sender", "recipient"), ("shipper", "addressee")),
    (("buyer", "seller"), ("purchaser", "vendor")),
    (("author", "editor"), ("writer", "reviser")),
    (("winner", "runner-up"), ("victor", "second-place finisher")),
]


def surface(primary):
    cases = {}
    for spelling in ("exact", "synonym"):
        for order in ("first", "last"):
            code = spelling + "-" + order
            cases[code] = []
            for i, g in enumerate(primary):
                ids = [r["answer"] for r in g["role"][:2]]
                exact, other = WORDS[i % len(WORDS)]
                words = exact if spelling == "exact" else other
                statements = tuple(
                    w + " | {name}" if order == "last" else "{name} | " + w
                    for w in words
                )
                item = order_event(
                    f"{code}-{i}",
                    ids,
                    statements,
                    tuple("Identify the " + w + "." for w in exact),
                    suffix=" Reply with just the letter.\nAnswer:",
                )
                cases[code].extend([dict(**r, options=ids) for r in item["role"]])
    return cases


def stats(rows, out):
    h = np.array([y["correct"] for y in out], bool).reshape(-1, 2, 4)
    f = np.array(
        [x["forced"] == y["answer"] for x, y in zip(out, rows, strict=True)]
    ).reshape(-1, 2, 4)
    return dict(
        rows=int(h.sum()),
        all8=int(h.all((1, 2)).sum()),
        forced=int(f.sum()),
        forced8=int(f.all((1, 2)).sum()),
        forced_flips=int((f[:, 0] != f[:, 1]).sum()),
        ties=sum(x["tie"] for x in out),
    )


def run(root, key, path):
    import mlx.core as mx

    mx.set_cache_limit(640 * 1024**2)
    start = time.monotonic()
    lock = seal(root)
    if lock != (root / "history.lock").read_text().strip():
        raise ValueError("Mismatched runs")
    source = root / "audit" / key
    panel = _read(source / "panel.json")
    if panel["history"] != lock:
        raise ValueError("Changed inputs")
    dataset = surface(panel["inputs"]["primary"])
    packed = sum(list(dataset.values()), [])
    dest = root / "surface" / key
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    spec = dict(data=dataset, lock=lock)
    if not (dest / "inputs.json").exists():
        _atomic(dest / "inputs.json", spec)
    if _read(dest / "inputs.json") != spec:
        raise ValueError("Modified probe")
    jobs = list(design(key, False))
    obj = bank = None
    try:
        for name, cfg in [(key + "-base", jobs[0][1])] + jobs:
            if (
                (root / "STOP").exists()
                or time.monotonic() - start > 1200
                or mx.get_active_memory() > 26 * 1024**3
                or shutil.disk_usage(dest).free < 5 * 1024**3
            ):
                raise TimeoutError("Paused")
            recorded = _read(source / (name + ".json"))
            now = time.monotonic()
            if obj is None or cfg.seed != obj.engine.config.seed:
                if obj:
                    obj.close()
                obj = OrderLearner(path, seed=cfg.seed)
                n = obj.engine.n
            obj.engine.config = cfg
            if name != key + "-base":
                obj.load_candidate(root / name)
            if n.fold.identifier() != recorded["weights"]:
                raise ValueError("Changed state")
            if bank is None:
                bank = Prefix(n, packed)
            ans = bank.score(n, check=name.endswith(("-base", "-selective")))
            by = {}
            index = 0
            for code, rows in dataset.items():
                subset = ans[index : index + len(rows)]
                by[code] = dict(predictions=subset, **stats(rows, subset))
                index += len(rows)
            rec = dict(
                history=lock,
                inputs=digest(dataset),
                state=recorded["weights"],
                results=by,
                seconds=time.monotonic() - now,
                positions=bank.length,
            )
            target = dest / (name + ".json")
            if target.exists():
                raise FileExistsError(target)
            _atomic(target, rec)
            print(
                name,
                [x["rows"] for x in by.values()],
                [x["forced"] for x in by.values()],
                round(rec["seconds"], 2),
                flush=True,
            )
    finally:
        if obj:
            obj.close()


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
