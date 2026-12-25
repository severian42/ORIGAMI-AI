"""Recount answers, costs and state equivalence independently of the fitted-program runner."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from systems import ABC, CHANNELS, KINDS, label, observe, read, sha
from score import summarize


def equivalent(s, p):
    # Refine indistinguishable states on the union, then compare start classes.
    n = s["n"]
    edges = list(zip(*s["maps"])) + [tuple(j + n for j in row) for row in p["next"]]
    b = s["task"] + p["task"]
    for _ in range(len(b) + 1):
        classes = {}
        old = b
        b = []
        for i, row in enumerate(edges):
            key = old[i], tuple(old[j] for j in row)
            b.append(classes.setdefault(key, len(classes)))
        if len(set(old)) == len(set(b)):
            break
    return b[0] == b[n]


def walk(p, w):
    z = 0
    for j in w:
        z = p["next"][z][j]
    return p["task"][z]


def audit_log(s, rows, noisy, offset, origin=0, repeat=-1):
    spent = 0
    visits = Counter()
    for item in rows:
        w = tuple(item["steps"])
        ports = item["ports"]
        if ports is None:
            y = label(s, w)
            fee = 64
        else:
            data = observe(
                s,
                w,
                visits[w] + (repeat + 1) * 100000,
                0.04 * noisy,
                origin=origin,
                offset=offset,
            )
            visits[w] += 1
            y = [data[CHANNELS[j]] for j in ports]
            fee = sum(s["fees"][j] for j in ports)
        assert item["cost"] == fee + 1 + len(w) // 10 and item["value"] == y
        spent += item["cost"]
    return spent


def check(folder):
    src = folder / "blind"
    for name, h in read(src / "seal.json").items():
        assert sha(src / name) == h
    cases = read(src / "fixtures.json")
    rec = read(folder / "results.json")
    totals = Counter()
    assert len(cases) == len(rec["systems"])
    for i, (s, item) in enumerate(zip(cases, rec["systems"])):
        assert item["truth"] == [label(s, w) for w in item["words"]]
        assert len(item["words"]) == len(set(map(tuple, item["words"]))) == 256
        for condition, runs in item["runs"].items():
            n = int(condition)
            for arm, row in runs["arms"].items():
                r = read(src / f"{i}-{n}-{arm}.json")
                totals["fits"] += 1
                log = r["observations"]
                totals["observations"] += len(log)
                charged = audit_log(s, log, n, arm == "offset")
                assert charged == r["spent"] == row["fees"] <= 8200
                assert row["labels"] == sum(a["ports"] is None for a in log)
                assert row["admitted"] == r["accepted"] == (r["model"] is not None)
                assert not set(tuple(q["steps"]) for q in log).intersection(
                    map(tuple, item["words"])
                )
                if arm not in ("direct", "early"):
                    assert all(
                        x["ports"] is not None
                        for x in log
                        if x["phase"] not in ("readout", "audit")
                    )
                    if r["accepted"]:
                        assert row["labels"] == 24 + r["model"]["dimension"]
                        early = {
                            tuple(x["steps"]) for x in log if x["phase"] != "audit"
                        }
                        late = {tuple(x["steps"]) for x in log if x["phase"] == "audit"}
                        assert not early & late and len(late) == 24
                p = r["model"]
                if p is None:
                    assert row["answers"] == [None] * 256 and not row["solved"]
                    continue
                pred = [walk(p, w) for w in item["words"]]
                totals["predictions"] += len(pred)
                assert pred == row["answers"] and row["passed"] == (
                    pred == item["truth"]
                )
                if s["kind"] in KINDS:
                    assert row["solved"] == equivalent(s, p)
                    if not row["solved"]:
                        assert label(s, row["witness"]) != walk(p, row["witness"])
            for mode, details in runs["diagnosis"].items():
                for t in details["attempts"]:
                    z = t["start"]
                    totals["diagnoses"] += 1
                    assert all(x["ports"] is not None for x in t["observations"])
                    assert (
                        t["spent"]
                        == audit_log(s, t["observations"], n, False, z, t["repeat"])
                        <= 64
                    )
                    assert t["correct"] == (t["answer"] == s["task"][z])
                    assert t["target"] == s["task"][z]
    assert rec["summary"] == summarize(rec["systems"])
    print(dict(totals))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    check(p.parse_args().folder)
