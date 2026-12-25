"""Execute one sealed run, resume at skill boundaries or independently replay it."""

import argparse, json, time, resource
from pathlib import Path
from origami import EvolveJob
from tasks import make


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", default="mlx", choices=["mlx", "hf"])
    p.add_argument("--pause", type=int)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    job = EvolveJob(make(a.seed))
    t = time.perf_counter()
    if a.replay:
        d = job.verify(a.out)
        skills = [s for s in job.spec["skills"] if s["name"] in d["released"]]
        counts = []
        with job.serve(a.model, a.out) as predict:

            def check():
                records = {r["name"]: r for r in d["skills"]}
                total = 0
                for s in skills:
                    name = s["name"]
                    if name in job.disabled(a.out):
                        continue
                    row = records[name]
                    if (
                        predict(name, [r["prompt"] for r in s["test"]])
                        != row["arms"][row["selected"]]["outputs"]
                    ):
                        raise ValueError("Changed answers")
                    total += len(s["test"])
                if (
                    predict(None, [r["prompt"] for r in job.spec["protected"]])
                    != d["protected"]
                ):
                    raise ValueError("Changed bypass")
                counts.append(total)

            check()
            if len(skills) > 1:
                b = skills[1]["name"]
                job.route(a.out, b, enabled=False)
                try:
                    check()
                    try:
                        predict(b, ["Health check"])
                    except ValueError:
                        pass
                    else:
                        raise ValueError("Disabled route still live")
                finally:
                    job.route(a.out, b, enabled=True)
                check()
        print(
            json.dumps(
                dict(
                    replayed=counts,
                    approved=d["released"],
                    seconds=time.perf_counter() - t,
                )
            )
        )
    else:
        result = job.run(
            a.model,
            out=a.out,
            backend=a.backend,
            pause_after=a.pause,
            progress=lambda x: print(json.dumps(x), flush=True),
        )
        if result["status"] != "paused":
            job.verify(a.out)
        receipt = dict(
            status=result["status"],
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            seconds=time.perf_counter() - t,
        )
        if a.backend == "mlx":
            import mlx.core as mx

            receipt["peak_bytes"] = mx.get_peak_memory()
        print(json.dumps(receipt))


if __name__ == "__main__":
    main()
