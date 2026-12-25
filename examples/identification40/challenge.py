"""Run the blind experiments. The worker gets only its policy, budget, seed and replies."""

import argparse, subprocess, sys, time, json
from pathlib import Path
from collections import Counter
from systems import generate, save, sha, response, SYMBOLS


def run(folder):
    folder.mkdir(exist_ok=False)
    cases = generate()
    save(folder / "fixtures.json", cases)
    worker = Path(__file__).with_name("observer.py")
    start = time.perf_counter()
    with subprocess.Popen(
        [sys.executable, "-u", str(worker)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    ) as child:
        try:

            def tell(x):
                child.stdin.write(json.dumps(x, allow_nan=False) + "\n")
                child.stdin.flush()

            for i, s in enumerate(cases):
                for noisy in (
                    [False] if s["kind"] in ("glob", "twin") else [False, True]
                ):
                    policies = ["auto", "standard", "unpriced", "linear", "grid"] + (
                        ["votes"] if noisy else []
                    )
                    if s["kind"] in ("glob", "twin"):
                        policies = ["auto"]
                    for name in policies:
                        tell(dict(policy=name, budget=2400, seed=421))
                        counter = Counter()
                        spend = 0
                        while True:
                            line = child.stdout.readline()
                            if not line:
                                raise RuntimeError(f"Worker exited at {i} {name}")
                            v = json.loads(line)
                            if isinstance(v, dict):
                                break
                            w = tuple(SYMBOLS.index(a) for a in v)
                            spend += 1 + len(w) // 5 + int(1 in w)
                            if spend > 2400 or len(w) > 256:
                                raise ValueError("Excess cost")
                            tell(response(s, w, noisy, i, counter[w]))
                            counter[w] += 1
                        r = v["report"]
                        if spend != r["spent"] or sum(counter.values()) != r["calls"]:
                            raise ValueError("Accounting")
                        save(folder / f"{i}-{int(noisy)}-{name}.json", v)
                if i % 8 == 7:
                    print(i + 1, round(time.perf_counter() - start, 2), flush=True)
        finally:
            child.stdin.close()
        if child.wait() != 0:
            raise ValueError("Worker error")
    save(folder / "seal.json", {p.name: sha(p) for p in folder.glob("*.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
