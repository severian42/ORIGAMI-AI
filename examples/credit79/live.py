"""Fresh process. Run real bank requests before scoring the paired replay."""

import json, sys, time, hashlib
from pathlib import Path
from dataclasses import asdict
from fit import SKILLS, LABELS, read, assignments
from native import load, bank, key, routes
from evaluate import policy, trace, required, NAMES, DEPS
from origami import EvidenceSkill


def actual(reply):
    p = key(reply["proposal"])
    if reply["reason"] in ("weak scope", "unstable scope"):
        p = 1
    return p, reply["answer"]


def run(model, backend, folder, panel, external=None):
    m = read(folder / "manifest.json")
    saved = read(folder / "prediction.json")["new"]
    choices = read(folder / "conditional.json")
    fitted = read(folder / "selection.json")
    tests = read(panel / "test-text.json")
    keys = read(panel / "test-key.json")
    users, truth = assignments(2)
    h = {}
    for name, settings in [("credit", fitted), ("failed", choices)]:
        h[name] = policy(m)
        h[name].load(folder / (name + ".json"), sha256=settings[name]["sha"])
    start = time.perf_counter()
    out = {}
    with EvidenceSkill(model, backend=backend, labels=LABELS) as skill:
        rs = load(skill, folder)
        # Shared component combinations. The selector and the readout are independent.
        banks = {
            k: bank(rs[k & 1], folder, 2, restored=bool(k & 4), alternate=bool(k & 8))
            for k in range(16)
            if not k & 2
        }
        old = [a["original"] is not None for a in m["assets"] if a["cohort"] == 2]
        ready = [a["approved"] is not None for a in m["assets"] if a["cohort"] == 2]
        out["setup"] = time.perf_counter() - start
        timings = {}
        last = time.perf_counter(), skill.tokens, skill.positions

        def mark(stage):
            nonlocal last
            now = time.perf_counter(), skill.tokens, skill.positions
            timings[stage] = [a - b for a, b in zip(now, last)]
            last = now

        def collect(texts, subjects):
            # Both readout proposals are available. Alternative values remain unread.
            ps = list(zip(*[routes(r, texts) for r in rs], strict=True))
            traces = []
            baseline = []
            for j, (q, s) in enumerate(zip(texts, subjects, strict=True)):
                initial = banks[0].answer(q, subject=s, guarded=True)
                baseline.append(initial)
                traces.append(trace(ps[j], old, ready, initial["reads"]))
            return traces, baseline

        subjects = [users[j % 16] for j in range(len(tests))]
        before = skill.predict(tests, original=True)
        mark("before")
        traces, base = collect(tests, subjects)
        mark("trace")
        pred = {k: p.predict(traces) for k, p in h.items()}
        rows = []
        for j, (q, s, x) in enumerate(zip(tests, subjects, traces, strict=True)):
            pos = users.index(s) * len(tests) + j
            if saved["rows"][pos] != [j, 2, s, -1] or any(
                int(pred[k][j]) != saved["arms"][k][pos] for k in h
            ):
                raise RuntimeError(f"Frozen decision mismatch {j}")
            # Feedback used only by the checker.
            expect = required(keys[j][2], truth[s])
            calls = []

            def attempt(parts):
                k = sum(1 << NAMES.index(a) for a in parts)
                raw = (
                    base[j]
                    if not k
                    else banks[k & ~2].answer(q, subject=s, guarded=not k & 2)
                )
                calls.append([k, raw])
                return actual(raw)

            result = h["failed"].repair(
                x, attempt=attempt, verify=lambda v: v == expect
            )
            rows.append(
                dict(subject=s, idx=j, actual=calls, result=result, expected=expect)
            )
        out["rows"] = rows
        mark("repair")
        # One direct application of every component combination per wording family.
        cells = []
        for g in range(16):
            j = next(
                i
                for i, k in enumerate(keys)
                if k[0] == g
                and k[1] == ["direct", "competitor", "compare", "other"][g % 4]
            )
            s = subjects[j]
            v = [
                actual(banks[k & ~2].answer(tests[j], subject=s, guarded=not k & 2))
                for k in range(16)
            ]
            cells.append([j, s, v])
        out["cells"] = cells
        mark("direct")
        if external:
            # Preexisting independent support messages, never used for credit fitting.
            data = [a for group in read(external).values() for a in group]
            requests = [
                d["prompt"].removeprefix("Support: ").removesuffix("\nQueue:")
                for d in data
            ]
            people = [users[j % 16] for j in range(len(data))]
            traces, prior = collect(requests, people)
            mark("outside_trace")
            masks = h["credit"].predict(traces)
            outside = []
            for d, q, s, pre, mask in zip(data, requests, people, prior, masks):
                mask = int(mask)
                reply = (
                    pre
                    if mask == 0
                    else banks[mask & ~2].answer(q, subject=s, guarded=not mask & 2)
                )
                outside.append(
                    [
                        d["row"],
                        actual(pre)[0],
                        bool(pre["reads"]),
                        mask,
                        actual(reply)[0],
                        bool(reply["reads"]),
                    ]
                )
            out["outside"] = outside
            out["external_hash"] = hashlib.sha256(external.read_bytes()).hexdigest()
            mark("outside_retry")
        if before != skill.predict(tests, original=True):
            raise RuntimeError("Original outputs changed")
        mark("after")
        out["timings"] = timings
    with (folder / "live.json").open("x") as f:
        json.dump(out, f, default=asdict, allow_nan=False)
    print(
        folder.name,
        "live",
        len(rows),
        len(cells) * 16,
        "outside",
        len(out.get("outside", [])),
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:3], *map(Path, sys.argv[3:]))
