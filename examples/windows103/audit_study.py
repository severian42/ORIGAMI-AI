"""Check matching, replay every decision and reload eligible adapters without labels."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

from study import ALL, SEEDS, MODES, bind, compare, digest, inputs, load, parent, save
from revisit import panels, trajectory
from origami.unified.qualification import verify_decisions
from origami.unified.shared import _manifest
from origami.evolve.job import _key


def require(ok, what):
    if not ok:
        raise ValueError(f"Failed study check — {what}")


def verify_one(root, path, data, meta, pin, mode, seed):
    row = load(root / path / "record.json")
    r = row["result"]
    status = verify_decisions(
        r,
        **{k: v for k, v in data.items() if k != "observe"},
        checkers={k: partial(compare, k) for k in ALL},
        version="course-1",
        sha256=row["sha256"],
    )
    require(
        r["previous_skills"] == sorted(set(ALL) - {"reminder"})
        and r["initial"] == meta["id"]
        and r["lineage"] == meta["lineage"] + [pin]
        and r["source"] == meta["source"],
        path + " parent",
    )
    require(
        r["windows"] == dict(mode=mode, history=3)
        and r["seed"] == seed
        and r["epochs"] == 3
        and r["lr"] == 0.0003
        and r["min_pairs"] == 0.5
        and (("homeostasis" in r) == (path == "revisit")),
        path + " settings",
    )
    require(
        0 < r["elapsed"] <= row["seconds"] <= 600
        and r["total_work"]["updates"] == r["max_updates"] == 36,
        path + " budget",
    )
    require(
        r["replayed"] == dict.fromkeys(("calls", "record", "python", "svg"), 4),
        path + " archive",
    )
    require(
        bool(row["bundle"]) == status == (root / path / "bundle").exists(),
        path + " export",
    )
    if status:
        manifest = _manifest(root / path / "bundle", row["bundle"])
        require(
            manifest["id"] == r["chosen"]
            and manifest["lineage"] == r["lineage"]
            and manifest["source"] == r["source"],
            path + " export identity",
        )
    return row


def match(rows):
    common = None
    for row in rows:
        r = row["result"]
        # Exclude dev outputs of the nominees. Those should be allowed to differ.
        rounds = r["trace"]["rounds"]
        token = _key(
            [
                r["trace"]["start"],
                r["input_hash"],
                r["archive_hash"],
                [
                    (
                        e["steps"],
                        e["window"]["identifiers"],
                        e["window"]["endpoint"],
                        e["window"]["end_norm"],
                    )
                    for e in rounds
                ],
                r["work"]["fit_positions"],
                r["work"]["vocab_rows"],
            ]
        )
        if common is None:
            common = token
        require(common == token, "mismatched training trajectory")
    return common


def verify_records(old, previous, root, *, supplement=True):
    standard = inputs(root)
    p = parent(old)
    meta = _manifest(*p)
    require(
        meta["settings"]["rank"] == 8 and meta["settings"]["depth"] == 4, "adapter size"
    )
    rows = {}
    matches = {}
    for seed in SEEDS:
        group = []
        for mode in MODES:
            k = f"{seed}-{mode}"
            rows[k] = verify_one(root, k, standard, meta, p[1], mode, seed)
            group.append(rows[k])
        matches[str(seed)] = match(group)
    if supplement:
        extra = verify_one(
            root, "revisit", panels(root, previous), meta, p[1], "adaptive", 1021
        )
        r = extra["result"]
        prior = load(previous / "recovery/record.json")
        require(_key(prior["result"]) == prior["hash"], "prior integrity")
        require(
            extra["matched"] == (trajectory(prior["result"]) == trajectory(r)),
            "recovery trajectory record",
        )
        rows["revisit"] = extra
    originals = set()
    for row in rows.values():
        r = row["result"]
        originals.add(
            _key(
                [
                    r["reference"],
                    r["before"],
                    r["previous_guard"],
                    r["base_guard"],
                    r["routed"],
                    r["transfer"]["before"],
                    r["transfer"]["routed"],
                ]
            )
        )
    require(len(originals) == 1, "different starting answers")
    obs = standard["observe"]
    require(
        set(obs) == set(ALL) and all(len(t) == 40 for t in obs.values()), "panel size"
    )
    return rows, matches, obs


def verify(model, old, previous, root, backend="mlx", supplement=True):
    begin = perf_counter()
    rows, matches, obs = verify_records(old, previous, root, supplement=supplement)
    m, job, _ = bind(model, root, "evolve", backend)
    m.open_run(job).verify()
    record = {k: digest(root / k / "record.json") for k in rows}
    cold = {}

    def replay(key, path, pin, expected):
        t = perf_counter()
        with m.open_shared(path, sha256=pin) as ask:
            answers = {k: ask(v) for k, v in obs.items()}
        require(answers == expected, "cold replay " + key)
        cold[key] = dict(seconds=perf_counter() - t, answers=answers)
        print("Cold reload OK", key, flush=True)

    replay("parent", *parent(old), next(iter(rows.values()))["result"]["reference"])
    for k, row in rows.items():
        if row["bundle"]:
            replay(k, root / k / "bundle", row["bundle"], row["result"]["observation"])
    save(
        root / "cold.json",
        dict(
            verified=cold,
            records=record,
            seconds=perf_counter() - begin,
            matched=matches,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "old", "previous", "root"):
        p.add_argument(key, type=Path)
    p.add_argument("--backend", choices=("hf", "mlx"), default="mlx")
    p.add_argument("--primary-only", dest="supplement", action="store_false")
    verify(**vars(p.parse_args()))
