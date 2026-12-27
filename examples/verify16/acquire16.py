"""One receiver, one prompt at a time. Only prompt strings cross into measurement."""

import sys, time, shutil
from pathlib import Path
from origami import ReceiverCorrector
from origami.evolve.intrinsic_verify import _views, _core
from origami.evolve.intrinsic_verify_mlx import measure, mx
from origami.evolve.correction import _lex, parse_record
from origami.evolve.correction_mlx import Tap, batches
from origami.evolve.nexus import _atomic, _read, digest


def decision(plan, original):
    pair = plan["pair"]
    if original["text"] in pair:
        return original["text"]
    a, b = original["scores"]
    return pair[int(b > a)]


def acquire(n, prompts, root, test):
    begin = time.monotonic()
    bank = {}
    out = []
    fresh = prefix = tail = decode = padding = tokens = 0
    for i, p in enumerate(prompts):
        if (
            (root / "STOP").exists()
            or shutil.disk_usage(root).free < 5 * 2**30
            or mx.get_active_memory() > 24 * 2**30
            or time.monotonic() - begin > 2100
        ):
            raise RuntimeError("Acquisition budget exhausted")
        plan = _views(p)
        if plan is None:
            raise ValueError("Unexpected input shape")
        pair = plan["pair"]
        t = Tap(n, next(batches(n, [p])))
        native = t.finish(t.branch([0], check=i % 128 == 0))[0]
        first = decision(plan, native)
        # In a binary decision the sole possible correction is the other code.
        dose = 18 if first == pair[1] else -18
        alt = t.finish(t.branch([dose]))[0]
        turn = t.finish(t.branch([dose], rotate=True))[0] if test else None
        if i % 48 == 0 and native != t.finish(t.branch([0]))[0]:
            raise ArithmeticError("Failed restoration")
        key = digest([plan["probes"], plan["reverse"]])
        # Offline memoization only. The live API never gets prior prompts.
        if key not in bank or i % 64 == 1:
            got = measure(n, plan, check=i == 0)
            if key in bank and got != bank[key]:
                raise ArithmeticError("Counterfactual replay mismatch")
            bank[key] = got
            fresh += 1
            tokens += got[2]
            padding += got[3]
        gaps, likelihood, work, cost = bank[key]
        short = None
        core = _core(p)
        if core:
            other = _views(core)
            h = digest([other["probes"], other["reverse"]])
            if h not in bank:
                fetched = measure(n, other)
                bank[h] = fetched
                fresh += 1
                tokens += fetched[2]
                padding += fetched[3]
            a, b, j, l = bank[h]
            short = dict(
                view=h,
                gaps=a,
                likelihood=b,
                tokens=j,
                padded=l,
                features=_lex(parse_record(core)[1]),
            )
        prefix += t.work
        tail += t.tail_count
        decode += t.decode_count
        out.append(
            dict(
                prompt=digest(p),
                view=key,
                native=native,
                edited=alt,
                rotation=turn,
                short=short,
                dose=dose,
                base=first,
                gaps=gaps,
                likelihood=likelihood,
                tokens=work,
                padded=cost,
                prefix=t.work,
                features=t.x[0].tolist(),
            )
        )
        if (i + 1) % 96 == 0:
            print(
                "rows",
                i + 1,
                "verifier batches",
                fresh,
                "seconds",
                round(time.monotonic() - begin, 1),
                flush=True,
            )
    return dict(
        rows=out,
        elapsed=time.monotonic() - begin,
        peak=mx.get_peak_memory(),
        work=dict(
            prefix=prefix,
            tail=tail,
            decode=decode,
            verifier_batches=fresh,
            probe_tokens=tokens,
            padded=padding,
        ),
    )


def run(root, key, model, stage):
    mx.set_cache_limit(700 * 2**20)
    path = root / (key + "-" + stage + ".json")
    if path.exists():
        raise FileExistsError(path)
    if stage == "calibration":
        from study_data import calibration

        rows = calibration()
    elif stage == "evaluation":
        rows = _read(root / "challenge.json")["rows"]
    else:
        raise ValueError("Unknown phase")
    prompts = [r["prompt"] for r in rows]
    if len(set(prompts)) != len(prompts):
        raise ValueError("Repeated input")
    with ReceiverCorrector(model) as c:
        print("start", key, stage, len(rows), c._stamp, flush=True)
        if stage == "evaluation":
            cfg = _read(root / (key + "-policy.json"))
            if cfg["state"] != c._stamp or set(cfg["seen"]) & set(map(digest, prompts)):
                raise ValueError("Overlap or policy mismatch")
        results = acquire(c._runner.n, prompts, root, stage == "evaluation")
        if c._runner.n.fold.identifier() != c._stamp:
            raise ArithmeticError("Parameter drift")
        _atomic(path, dict(**results, state=c._stamp, inputs=digest(rows)))
        print("done", key, stage, round(results["elapsed"], 2), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:5])
