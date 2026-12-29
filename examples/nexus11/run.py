"""Run all acquisition orders without access to outside answers."""

from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from origami.nexus import Nexus
from origami.nexus.experience import prepare, compile_experience
from origami.nexus.learning import transition
from origami.nexus.model import file_hash
from desk import TASKS, save

MODES = ("adaptive", "fixed", "fresh", "reset", "plain", "full", "restart")


def orders():
    for seq in [TASKS, TASKS[::-1]]:
        for i in range(len(seq)):
            yield seq[i:] + seq[:i]


def load(root, out, name):
    for path in [root / name, root / "bank.json"]:
        if file_hash(path) != json.loads((root / "inputs.lock").read_text())[path.name]:
            raise ValueError("Inputs changed")
    with np.load(out / "features.npz", allow_pickle=False) as d:
        info = json.loads(d["info"].item())
        if info["bank"] != file_hash(root / "bank.json"):
            raise ValueError("Wrong feature bank")
        data = dict(
            zip(
                d["keys"].tolist(),
                zip(d["x"], d["s"], d["other"], strict=True),
                strict=True,
            )
        )
        if len(data) != len(json.loads((root / "bank.json").read_text())):
            raise ValueError("Incomplete capture")
    return (
        json.loads((root / name).read_text()),
        lambda p: data[hashlib.sha256(p.encode()).hexdigest()],
        info,
    )


def run(root, out):
    t = time.monotonic()
    dest = out / "fit"
    dest.mkdir()
    rows, read, info = load(root, out, "training.json")
    rows = compile_experience(rows)
    truth = {c["prompt"]: c["answer"] for g in rows for c in g["cases"]}

    def check(p, a):
        return truth[p] == a

    prepared = prepare(rows, read, check)
    guard = [p for p in prepared if p.role == "protect"]
    by = {k: [p for p in prepared if p.skill == k] for k in TASKS}
    zero = np.zeros(guard[0].x.shape[1])
    states = []
    journals = []
    for i, order in enumerate(orders()):
        weights = {k: zero for k in MODES}
        past = guard.copy()
        if i == 0:
            public = Nexus(
                read, identity=info["model"], verify=check, version="desk.11"
            )
            public.learn([r for r in rows if r["role"] == "protect"])
        for j, k in enumerate(order):
            before = weights["adaptive"]
            logs = {}
            for mode in MODES:
                st = time.monotonic()
                parent = (
                    zero
                    if mode == "fresh"
                    else before if mode == "restart" else weights[mode]
                )
                w, log = transition(
                    parent,
                    guard if mode == "fresh" else past,
                    by[k],
                    mode="reset" if mode == "restart" else mode,
                    matched=logs["adaptive"] if mode in ("reset", "restart") else None,
                )
                logs[mode] = dict(log, seconds=time.monotonic() - st)
                weights[mode] = w
                if mode in ("reset", "restart"):
                    for a, b in zip(
                        log["rounds"], logs["adaptive"]["rounds"], strict=True
                    ):
                        if (a["practice"], a["replay"]) != (b["practice"], b["replay"]):
                            raise AssertionError("Unmatched examples")
                if log["decision"] != "consolidate" and not np.array_equal(w, parent):
                    raise AssertionError("Rollback")
                if log["decision"] == "consolidate" and log["gate"]["old"]["losses"]:
                    raise AssertionError("Protection")
            if i == 0:
                public.learn([r for r in rows if r["skill"] == k])
                actual = public.weights
                np.testing.assert_array_equal(
                    zero if actual is None else actual, weights["adaptive"]
                )
            past += by[k]
            states.append(np.stack([weights[m] for m in MODES]))
            journals.append(dict(order=i, lesson=j, skill=k, logs=logs))
        print("Order", i + 1, round(time.monotonic() - t, 2), flush=True)
    path = dest / "private.json"
    pin = public.save(path)
    replay = Nexus(
        read, identity=info["model"], verify=check, version="desk.11"
    ).restore(path, sha256=pin)
    if replay.history != public.history:
        raise ValueError("Journal replay drift")
    save(dest / "decisions.json", journals)
    np.save(
        dest / "states.npy",
        np.array(states).reshape(20, 10, len(MODES), -1),
        allow_pickle=False,
    )
    save(
        out / "decisions.lock",
        {p.name: file_hash(p) for p in [out / "features.npz", *sorted(dest.iterdir())]},
    )
    print("Locked", time.monotonic() - t)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    run(a.root, a.out)
