"""Verify every branch before accessing outside labels. Replay exports in fresh sessions."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

from panels import ALL, load, save, digest
from run import ARMS, bind, compare
from origami.unified.qualification import verify_decisions
from origami.unified.shared import _manifest


TESTS = ARMS + ("recovery",)


def require(ok, what):
    if not ok:
        raise ValueError(f"Failed continuation check — {what}")


def records(old, root):
    hashes = load(root / "inputs.lock")
    require(
        set(hashes)
        == {"course.json", "prompts.json", "evolve/runtime.json", "outside.json"},
        "inputs",
    )
    for f, h in hashes.items():
        if f != "outside.json":
            require(digest(root / f) == h, f)
    parent = (
        old / "continuation/parent",
        load(old / "continuation/refit.json")["digest"],
    )
    meta = _manifest(*parent)
    data = load(root / "prompts.json")
    prompts = data.pop("observe")
    require(
        set(prompts) == set(ALL) and all(len(p) == 32 for p in prompts.values()),
        "panel",
    )
    checkers = {k: partial(compare, k) for k in ALL}
    rows = {}
    shared = None
    for arm in TESTS:
        row = load(root / arm / "record.json")
        r = row["result"]
        verify_decisions(
            r, **data, checkers=checkers, version="course-1", sha256=row["hash"]
        )
        verify_mode = r.get("homeostasis", {}).get("config", {}).get("mode")
        require(
            (verify_mode or r["policy"]) == arm
            and r["initial"] == meta["id"]
            and r["lineage"][-1] == parent[1],
            arm + " identity",
        )
        require(
            r["previous_skills"] == sorted(set(ALL) - {"reminder"})
            and r["initialization"] == "inherit",
            "course",
        )
        require(
            r["max_updates"] == 36 == r["total_work"]["updates"]
            and r["epochs"] == 3
            and r["seed"] == 1021
            and r["lr"] == 0.0003
            and r["min_pairs"] == 0.5
            and 0 < r["elapsed"] <= row["seconds"] <= 600,
            arm + " budget",
        )
        current = (
            [s["batch"] for e in r["trace"]["rounds"] for s in e["steps"]],
            r["source"],
            r["archive_hash"],
            r["reference"],
            r["before"],
            r["base_guard"],
            r["previous_guard"],
            r["transfer"]["before"],
            r["routed"],
        )
        if shared is None:
            shared = current
        require(shared == current, arm + " shared exposures and parent")
        require(
            bool(row["bundle"]) == r["passed"] == (root / arm / "bundle").exists(),
            arm + " export",
        )
        if row["bundle"]:
            exported = _manifest(root / arm / "bundle", row["bundle"])
            require(
                exported["id"] == r["chosen"] and exported["lineage"] == r["lineage"],
                arm + " exported revision",
            )
        mem = r.get("homeostasis", {}).get("memory") or {}
        require(
            bool(row["memory"])
            == mem.get("decision", {}).get("passed", False)
            == (root / arm / "memory.json").exists(),
            arm + " memory",
        )
        if row["memory"]:
            require(
                digest(root / arm / "memory.json") == row["memory"],
                arm + " memory binding",
            )
        rows[arm] = row
    engineering = load(root / "auto/record.json")
    r = engineering["result"]
    verify_decisions(
        r, **data, checkers=checkers, version="course-1", sha256=engineering["hash"]
    )
    full = rows["full"]["result"]
    require(
        r["initial"] == full["initial"]
        and r["lineage"] == full["lineage"]
        and r["homeostasis"]["strategy"] == "auto"
        and r["homeostasis"]["action"] == "memory"
        and not r["passed"]
        and r["total_work"]["updates"] == 0
        and r["memory_before"] == full["memory_before"]
        and r["homeostasis"]["memory"] == full["homeostasis"]["memory"]
        and digest(root / "auto/memory.json") == engineering["memory"]
        and load(root / "auto/memory.json") == load(root / "full/memory.json"),
        "fast path replay",
    )
    return parent, prompts, rows


def check(model, old, root, backend):
    t = perf_counter()
    parent, prompts, rows = records(old, root)
    m, job, _ = bind(model, root, "evolve", backend)
    m.open_run(job).verify()
    cold = {}

    def replay(key, ctx, expected):
        started = perf_counter()
        with ctx as ask:
            out = {k: ask(texts) for k, texts in prompts.items()}
        require(out == expected, key + " cold answers")
        cold[key] = dict(seconds=perf_counter() - started, answers=out)
        print("Cold reload OK", key, flush=True)

    replay(
        "parent",
        m.open_shared(parent[0], sha256=parent[1]),
        rows["balanced"]["result"]["reference"],
    )
    for k, row in rows.items():
        if row["bundle"]:
            replay(
                k,
                m.open_shared(root / k / "bundle", sha256=row["bundle"]),
                row["result"]["observation"],
            )
        if row["memory"]:
            replay(
                k + "-memory",
                m.open_engram(
                    root / k / "memory.json", sha256=row["memory"], parent=parent
                ),
                row["result"]["memory_before"],
            )
    automatic = load(root / "auto/record.json")
    replay(
        "auto-memory",
        m.open_engram(
            root / "auto/memory.json", sha256=automatic["memory"], parent=parent
        ),
        automatic["result"]["memory_before"],
    )
    save(
        root / "cold.json",
        dict(
            seconds=perf_counter() - t,
            verified=cold,
            records={k: digest(root / k / "record.json") for k in (*TESTS, "auto")},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "old", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("--backend", choices=("hf", "mlx"), default="mlx")
    check(**vars(p.parse_args()))
