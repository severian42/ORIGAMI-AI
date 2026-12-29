"""Policy construction never opens the fresh evaluation labels."""

import sys
from pathlib import Path
import numpy as np
from origami.nexus import Nexus, Budget
from origami.nexus.model import file_hash
from origami.nexus.isolation import Isolation
from origami.nexus.discovery import measure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "isolation111"))
from data import load, write, old, read_bank, verify_file, MODELS

__all__ = [
    "load",
    "write",
    "verify_file",
    "MODELS",
    "measure",
    "file_hash",
    "check",
    "get",
    "open_study",
    "predict",
    "design",
]


def check(ok, msg="Contract violation"):
    if not ok:
        raise ValueError(msg)


def get(d, name):
    p = d / (name + ".json")
    verify_file(p, load(d / "inputs.lock"))
    return load(p)


def open_study(source, fresh, name, *, pilot=False, reads=1024):
    _, w, identity = old(source, name)
    train = get(source, "training")
    repairs = get(source / "extra", "challenge")
    ledger = load(source / name / "fit/private.json")
    readers = {}
    truth = {}
    for folder, rows in ((source, train), (source / "extra", repairs)):
        data, meta = read_bank(folder / name / "features.npz")
        check(
            meta["bank"] == file_hash(folder / "bank.json")
            and meta["model"] == identity
        )
        for g in rows:
            for c in g["cases"]:
                truth[c["prompt"]] = c["answer"]
                readers[c["prompt"]] = data
    incoming, meta = read_bank(fresh / name / "features.npz")
    verify_file(fresh / "bank.json", load(fresh / "inputs.lock"))
    check(meta["bank"] == file_hash(fresh / "bank.json") and meta["model"] == identity)
    if pilot:
        pool = [c["prompt"] for g in get(fresh, "changed") for c in g["cases"]]
        answers = {
            c["prompt"]: c["answer"] for g in get(fresh, "changed") for c in g["cases"]
        }
    else:
        pool = get(fresh, "pool")
        answers = get(fresh, "oracle")
    check(not truth.keys() & answers.keys() and set(pool) == answers.keys())

    def read(p):
        return readers.get(p, incoming)(p)

    def verify(p, a):
        if p in truth:
            return truth[p] == a
        return answers[p] == a

    budget = Budget(**{**ledger["budget"], "reads": reads})

    def make():
        return Nexus(
            read,
            identity=identity,
            version=ledger["version"],
            verify=verify,
            budget=budget,
        )

    model = make()
    for event in ledger["events"]:
        check(
            model.learn(event["rows"]) == event["receipt"], "Original journal diverged"
        )
    check(np.array_equal(model.weights, w))
    r = model.isolate([dict(g, role="repair") for g in repairs])
    check(r["decision"] == "isolate" and r["evidence"]["resolved"])
    return model, make, pool, answers, incoming, truth, meta


def conflict_inputs(bank):
    x, b, d = bank
    return (b != 0) & (b + d != 0) & (np.sign(b) != np.sign(b + d))


def design(x, b, d, center):
    delta = x - center
    diff = delta / np.maximum(1e-7, np.linalg.norm(delta, axis=1, keepdims=True))
    t = np.divide(-b, d, out=np.zeros_like(b), where=d != 0).clip(0, 1)
    scores = np.column_stack((b, d, b + d, abs(b), abs(d)))
    return np.column_stack(
        (diff, np.tanh(scores / 3) * 0.4, (t - 0.5), np.ones(len(x)))
    )


def predict(arm, bank):
    x, b, d = bank
    if "policy" in arm:
        a = Isolation(**arm["policy"]).strength(x)
    else:
        features = design(x, b, d, np.asarray(arm["center"]))
        a = (features @ arm["weights"] > arm["threshold"]).astype(float)
        a = np.where(b == 0, 1.0, np.where(b + d == 0, 0.0, a))
    return b + a * d
