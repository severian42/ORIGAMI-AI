"""Two-stage local study. Lock policy choice on both models before transfer scoring."""

from pathlib import Path
import sys, json, time, hashlib
from importlib.metadata import version
import numpy as np
from origami import ConsequenceVerifier
from origami.evolve.consequence import _search, _DEFAULT, _digest, _POLICIES
from data import actions, copa
import sqlite_probe

RIVALS = (
    "forward",
    "sum",
    "inverse",
    "order",
    "raw_order",
    "surface",
    "single",
    "uncertainty",
    "confidence",
    "pooled",
    "contrast",
    "independent",
)


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False)


def trials(r, dev):
    for row in actions():
        if row["dev"] != dev:
            continue
        t = time.perf_counter()
        panel = r.measure(*row["statements"], row.pop("probes"))
        elapsed = time.perf_counter() - t
        y = row.pop("labels")

        def check(l, s, q):
            return y[q.key]

        policies = {k: _search(panel, check, 2, k) for k in _POLICIES}
        policies["uncalibrated"] = _search(
            dict(panel, bank=_DEFAULT.tolist()), check, 2, "adaptive"
        )
        # Remove the only witness, and separately withhold one side of every outcome.
        common = [v for v in panel["options"] if len(set(y[v["probe"]["key"]])) == 1]
        absent = _search(dict(panel, options=common), check, 4, "adaptive")
        unknown = _search(panel, lambda l, s, q: (y[q.key][0], None), 4, "adaptive")
        yield dict(
            **row,
            panel=panel,
            seconds=elapsed,
            labels=y,
            policies=policies,
            absent=absent,
            unknown=unknown,
        )


def select(rows):
    def key(k):
        cases = [row["policies"][k] for row in rows if row["form"] == "other"]
        return sum(t["witness"] is not None for t in cases), sum(
            t["witness"] is not None and t["spent"] == 1 for t in cases
        )

    return max(RIVALS, key=key)


def public(r, source):
    samples = copa(source, "validation")
    entries = [q.row(s) for s, q, _ in samples]
    raw, x, work = r._read(entries)
    # Access answer key only after recording the model response.
    return dict(
        raw=raw,
        features=x,
        work=work,
        logits=(np.array(x) @ r._bank).tolist(),
        targets=[v for _, _, v in samples],
        keys=[q.key for _, q, _ in samples],
    )


def main(phase, source, dest, qwen, smol):
    assert phase in ("fit", "test")
    dest = Path(dest)
    dest.mkdir(exist_ok=True)
    paths = dict(qwen=qwen, smol=smol)

    def fitpath(k):
        return dest / (k + "-fit.json")

    if phase == "test":
        locks = {m: json.loads(fitpath(m).read_text()) for m in paths}
        assert all(select(l["dev"]) == l["choice"] for l in locks.values())
    train = copa(source, "train")
    for name, model in paths.items():
        print(name, phase, flush=True)
        start = time.perf_counter()
        with ConsequenceVerifier(model, backend="mlx") as r:
            t = time.perf_counter()
            init = t - start
            calibration = r.calibrate(train)
            cost = time.perf_counter() - t
            if phase == "fit":
                dev = list(trials(r, True))
                choice = select(dev)
                save(
                    fitpath(name),
                    dict(
                        dev=dev,
                        choice=choice,
                        setup=init,
                        calibration=calibration,
                        seconds=cost,
                        versions={
                            k: version(k)
                            for k in ("mlx", "numpy", "transformers", "mlx-lm")
                        },
                    ),
                )
                print("sealed", name, choice, cost, flush=True)
            else:
                lock = locks[name]
                if _digest(calibration) != _digest(lock["calibration"]):
                    raise ValueError("Calibration replay differed")
                t = time.perf_counter()
                events = list(trials(r, False))
                run = time.perf_counter() - t
                t = time.perf_counter()
                external = public(r, source)
                ptime = time.perf_counter() - t
                t = time.perf_counter()
                sql = list(sqlite_probe.run(r))
                stime = time.perf_counter() - t
                save(
                    dest / (name + "-test.json"),
                    dict(
                        fit=hashlib.sha256(fitpath(name).read_bytes()).hexdigest(),
                        setup=init,
                        seconds=cost,
                        events=events,
                        event_seconds=run,
                        public=external,
                        public_seconds=ptime,
                        sql=sql,
                        sql_seconds=stime,
                    ),
                )
                print("complete", name, run, ptime, stime, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
