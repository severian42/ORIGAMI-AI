import argparse, json, sys, time, resource
from pathlib import Path
from tasks import make

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("out", type=Path)
p.add_argument("--seed", type=int, default=101)
p.add_argument("--reverse", action="store_true")
p.add_argument("--backend", default="mlx")
p.add_argument("--preflight", action="store_true")
a = p.parse_args()
job = make(a.seed, a.reverse)
start = time.perf_counter()
log = lambda item: print(json.dumps(item), flush=True)
d = job.run(a.model, out=a.out, backend=a.backend, preflight=a.preflight, progress=log)
if a.preflight:
    log(d)
else:
    job.save(a.out / "task.json")
    log(
        dict(
            seconds=time.perf_counter() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
    )
