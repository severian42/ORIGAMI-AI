"""Score only locked trajectories. Neither training nor feedback reads this output."""

import time, argparse
from pathlib import Path
import numpy as np
from panel import panels, SKILLS, GUARDS
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nexus"))
from lessons import protect, curriculum
from live import examples
from train import designs
from origami.evolve.homeostasis import (
    HomeostaticLearner,
    HomeostasisConfig,
    diagnose,
    index,
    shrink,
    block_restore,
)
from origami.evolve.homeostasis_mlx import Bank, metrics, mx
from origami.evolve.nexus import _read, _atomic, digest, flags

NAMES = SKILLS + GUARDS


def locked(root):
    records = {}
    draws = {}
    for name, (source, mode, cycles, seed, order) in designs().items():
        path = root / name
        rec = _read(path / "run.json")
        seal = _read(path / "locked.json")
        if (
            rec["completed"] != cycles * len(order)
            or seal["run"] != digest(rec)
            or len(seal["events"]) != rec["completed"]
        ):
            raise ValueError("Incomplete run")
        for j, h in enumerate(seal["events"], 1):
            event = _read(path / f"v{j:03d}/decision.json")
            if (
                digest(event) != h
                or event["binding"] != rec["binding"]
                or event["visit"] != j
            ):
                raise ValueError("Unbound checkpoint")
            key = (seed, j)
            mark = digest(event["batches"])
            if draws.setdefault(key, mark) != mark:
                raise ValueError("Unequal batch exposure")
        records[name] = digest(seal)
    return digest(records)


def extra(rows):
    # Draw the two additional copy/arithmetic tasks with the original prompts.
    for i, r in enumerate(examples()):
        rows.setdefault("repeat_arithmetic" if i >= 16 else "repeat_copy", []).append(r)
    return rows


def live(n, rows, demos=None):
    t = time.monotonic()
    before = n.work.copy()
    qs = []
    for k, group in rows.items():
        prefix = (
            []
            if demos is None
            else [x["prompt"] + " " + x["answer"] + "\n" for x in demos[k][:4]]
        )
        for row in group:
            prompt = "".join(prefix) + row["prompt"]
            if len(n.encode(prompt)) > 500:
                raise ValueError("Prompt outside live budget")
            qs.append(prompt)
    outputs = n.greedy(qs, tokens=12)
    out = {}
    i = 0
    for k, group in rows.items():
        ans = outputs[i : i + len(group)]
        i += len(group)
        out[k] = {
            **flags([s == r["answer"] for s, r in zip(ans, group, strict=True)]),
            "answers": ans,
        }
    return dict(results=out, seconds=time.monotonic() - t, work=dict(n.work - before))


def controls(n, rows):
    # Restricted answer choices, separate from unconstrained generation.
    answers = []
    hits = []
    for start in range(0, len(rows), 12):
        subset = rows[start : start + 12]
        q = [n.encode(r["prompt"]) for r in subset]
        length = max(map(len, q))
        ids = mx.array([s + [0] * (length - len(s)) for s in q])
        h = n.m(ids)[mx.arange(len(q)), mx.array([len(s) - 1 for s in q])]
        z = np.asarray(n.m.embed_tokens.as_linear(h).astype(mx.float32))
        for r, logits in zip(subset, z, strict=True):
            opts = [n.encode(" " + x) for x in r["options"]]
            # Qwen may have a separate prefix space. Require a single decision.
            if not all(len(t) == 1 for t in opts):
                raise ValueError("Non-token choice")
            pred = r["options"][np.argmax(logits[[v[0] for v in opts]])]
            answers.append(pred)
            hits.append(r["answer"] == pred)
    return dict(answers=answers, bits=hits, correct=sum(hits))


def partition(bank, ids, p, states=False):
    spans = {k: (v[0], v[-1] + 1) for k, v in ids.items()}
    result = metrics(bank.n, bank, p, list(range(len(bank.rows) // 2)), states)
    record, vectors = result if states else (result, None)
    by = {}
    for name, s in spans.items():
        core = shrink(record, s)
        by[name] = dict(**core, diagnostics=diagnose(core))
    return by, vectors


def probe(n, trainbank, teachids, bank, ids, p, vec):
    # A separate ridge decoder, with alternatives revealed only for the diagnostic.
    # Compare the correct divergent token to the partner's token. Report missing labels.
    info = {}

    def labels(b, ix):
        return np.array([b.y[2 * i + s][b.fork[i]] for i in ix for s in (0, 1)])

    for k in SKILLS:
        tr = teachids[k]
        ev = ids[k]
        _, a = metrics(n, trainbank, p, tr, True)
        test = vec[ev[0] * 2 : (ev[-1] + 1) * 2]
        t = labels(trainbank, tr)
        y = labels(bank, ev)
        vocab = sorted(set(t) | set(y))
        cols = np.searchsorted(vocab, y)
        truth = (t[:, None] == np.array(vocab)[None, :]).astype(np.float64)
        result = []
        for j in range(a.shape[1]):
            x = a[:, j, :].astype(np.float64)
            h = test[:, j, :].astype(np.float64)
            mean = x.mean(0)
            scale = max(np.linalg.norm(x - mean) / np.sqrt(len(x)), 1e-9)
            x = (x - mean) / scale
            h = (h - mean) / scale
            coeff = np.linalg.solve(
                x @ x.T + 0.1 * np.eye(len(x)), truth - truth.mean(0)
            )
            score = h @ x.T @ coeff + truth.mean(0)
            gaps = (
                score[np.arange(len(y)), cols]
                - score[np.arange(len(y)), cols.reshape(-1, 2)[:, ::-1].reshape(-1)]
            )
            result.append(dict(**flags(gaps > 0), margin=gaps.tolist()))
        info[k] = dict(layers=result, unseen=int((~np.isin(y, t)).sum()))
    return info


def evaluate(model, source, root, data):
    t = time.monotonic()
    mx.set_cache_limit(720 * 1024**2)
    signature = locked(root)
    test = panels(data, "audit")
    teach = panels(data, "teach")
    support = protect(data, test=True)
    previous = extra({s["name"]: s["test"] for s in curriculum(data, test=True)})
    folder = root / "audit" / source
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)

    def store(name, f, uid):
        path = folder / f"{name}.json"
        if path.exists():
            obj = _read(path)
            if obj["study"] != signature or obj["identity"] != uid:
                raise ValueError("Incompatible audit")
            return obj["payload"]
        x = f()
        _atomic(path, dict(study=signature, identity=uid, payload=x))
        return x

    pid = digest([test, support, previous])
    store("inputs", lambda: dict(test=test, control=support, previous=previous), pid)
    session = None
    cache = {}

    def current():
        return dict(live=live(n, test), control=controls(n, support))

    for key, (name, mode, cycles, seed, order) in designs().items():
        if name != source:
            continue
        path = root / key
        config = HomeostasisConfig(seed=seed, mode=mode)
        if session is None:
            session = HomeostaticLearner(model, config=config)
            n = session.n
            run = _read(path / "run.json")
            if n.profile != run["base"]:
                raise ValueError("Wrong base")
            r, ids = index(test, NAMES)
            bank = Bank(n, r)
            if source == "continuation":
                tr, teachids = index(teach, NAMES)
                trainbank = Bank(n, tr)
            initial = store("base", current, pid)
            if source == "continuation":
                store(
                    "reference",
                    lambda: dict(four=live(n, test, teach), previous=live(n, previous)),
                    pid,
                )
            print(
                source,
                "base",
                sum(initial["live"]["results"][k]["correct"] for k in SKILLS),
                flush=True,
            )
        else:
            session.config = config
        final = len(order) * cycles
        for j in range(final + 1):
            tag = f"{key}-v{j:03d}"
            session.load(path, visit=j)
            p = n.fold.params
            uid = digest([key, j, pid])
            full = j in (len(order), final)
            deep = source == "continuation" and (
                (not j and mode == "paired")
                or (j == final and mode in ("replay", "paired"))
            )
            stamp = (
                "base" if j == 0 else _read(path / f"v{j:03d}/decision.json")["sha256"]
            )

            # Exact duplicate folds can reuse cached replay. Live generations always start fresh.
            def inspect():
                if not deep and stamp in cache:
                    detail = cache[stamp]
                else:
                    detail, vec = partition(bank, ids, p, deep)
                    cache[stamp] = detail
                out = dict(cached=detail)
                if full:
                    out.update(current())
                if deep:
                    out["probe"] = probe(n, trainbank, teachids, bank, ids, p, vec)
                    if j:
                        out["previous"] = live(n, previous)
                        restore = {}
                        for l in range(config.depth):
                            cf = block_restore(n.zero, p, l, n.last)
                            restored, _ = partition(bank, ids, cf)
                            restore[str(n.cut + l)] = restored
                        n.fold.assign(p)
                        out["restore"] = restore
                return out

            res = store(tag, inspect, uid)
            if full:
                print(
                    tag,
                    sum(res["live"]["results"][k]["correct"] for k in SKILLS),
                    sum(res["live"]["results"][k]["both"] for k in SKILLS),
                    res["control"]["correct"],
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
    store(
        "timing",
        lambda: dict(
            seconds=time.monotonic() - t, peak=mx.get_peak_memory(), work=dict(n.work)
        ),
        pid,
    )
    session.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument(
        "source",
        choices=["continuation", "original", "reverse", "qwen", "unconditional"],
    )
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    a = p.parse_args()
    evaluate(a.model, a.source, a.root, a.data)
