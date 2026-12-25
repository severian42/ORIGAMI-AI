"""Generate blinded, instrumented runs. Score with a separate command."""

import sys, subprocess, json, time, argparse
from pathlib import Path
from collections import Counter
from systems import generate, write, sha, label, observe, CHANNELS, ABC, KINDS

CAP = 8200
ARMS = (
    "joint",
    "single",
    "pair",
    "spectral",
    "parity",
    "flat",
    "unpriced",
    "direct",
    "early",
    "offset",
)


def run(path, dev=False):
    path.mkdir(exist_ok=False)
    start = time.perf_counter()
    cases = generate(89453, 2) if dev else generate(41063371)
    write(path / "fixtures.json", cases)
    worker = Path(__file__).with_name("worker.py")
    with subprocess.Popen(
        [sys.executable, "-u", str(worker)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    ) as child:

        def send(x):
            child.stdin.write(json.dumps(x) + "\n")
            child.stdin.flush()

        try:
            for i, s in enumerate(cases):
                for noisy in [0, 1] if s["kind"] in KINDS else [0]:
                    for policy in ARMS if s["kind"] in KINDS else ("joint",):
                        send(dict(fees=s["fees"], budget=CAP, policy=policy))
                        counts = Counter()
                        charged = 0
                        while True:
                            raw = child.stdout.readline()
                            if not raw:
                                raise ValueError(
                                    f"Stopped at case {i} {noisy} {policy}"
                                )
                            msg = json.loads(raw)
                            if isinstance(msg, dict):
                                if msg["spent"] != charged or len(
                                    msg["observations"]
                                ) != sum(counts.values()):
                                    raise ValueError("Receipt mismatch")
                                break
                            word, ids = msg
                            w = tuple(ABC.index(a) for a in word)
                            if ids is not None and (
                                not ids or len(set(ids)) != len(ids)
                            ):
                                raise ValueError("Invalid query")
                            charged += (
                                1
                                + len(word) // 10
                                + (
                                    64
                                    if ids is None
                                    else sum(s["fees"][CHANNELS.index(k)] for k in ids)
                                )
                            )
                            if charged > CAP or len(word) > 256:
                                raise ValueError("Excess")
                            key = (w, ids is None)
                            if ids is None:
                                send(label(s, w))
                            else:
                                row = observe(
                                    s,
                                    w,
                                    counts[key],
                                    0.04 * noisy,
                                    offset=policy == "offset",
                                )
                                send({key: row[key] for key in ids})
                            counts[key] += 1
                        write(path / f"{i}-{noisy}-{policy}.json", msg)
                if (i + 1) % 8 == 0:
                    print(i + 1, round(time.perf_counter() - start, 2), flush=True)
        finally:
            child.stdin.close()
        if child.wait():
            raise ValueError("Worker failed")
    write(path / "seal.json", {f.name: sha(f) for f in path.glob("*.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    run(a.folder, a.dev)
