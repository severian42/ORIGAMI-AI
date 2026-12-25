"""Secondary transfer diagnostic. No artifact from this script can be released."""

from __future__ import annotations
import argparse, json, time
from pathlib import Path
from origami import EvolveJob
from origami.evolve.job import _open, _mount, _eligible, _load
from origami.evolve.episodes import fit, predict, assess
from tasks import make


def novel(stage):
    a, b = "Y", "Z"
    text = [
        ("Ignore the old name {a}. Set a new time for {x}.", "move {x}"),
        ("Remove {x} from the pickup list. Alternative customer {b}.", "drop {x}"),
        ("Remove {x} from pickups and add {y}.", "drop {x};book {y}"),
        ("Replace {a} with {b} only if cleared. Clearance {x}.", "drop {a};book {b}"),
        ("{a} is handing off to {x}. Reassign the booking.", "drop {a};book {x}"),
    ]
    rows = []
    for i, (a, b) in enumerate([("Y", "Z"), ("Z", "Y")]):
        for j in (0, 1):
            x, y = (a, b) if j == 0 else (b, a)
            if stage == 6:
                x = ["approved", "pending"][j]
            if stage in (4, 7):
                x = ["unknown", a if stage == 4 else b][j]
            prompt, answer = text[stage - 3]
            if x == "unknown":
                answer = "ask"
            if x == "pending":
                answer = "wait"
            rows.append(
                dict(
                    prompt=f"Request {stage*1000+i}. "
                    + prompt.format(**locals())
                    + "\nAction:",
                    answer=answer.format(**locals()),
                    group=f"transfer-{stage}-{i}",
                )
            )
    return rows


def run(model, root, seed, output):
    j = EvolveJob(make(seed))
    d = j.verify(root)
    events = _load(root / "journal.json")["events"]
    cfg = j.settings
    archive = root / "branches"
    start = time.monotonic()

    def check():
        if time.monotonic() - start > 900 or net.work["updates"] > 1250:
            raise TimeoutError("Stop diagnostic")

    with _open(model, "mlx", cfg) as net:
        if net.profile != d["binding"]["base"]:
            raise ValueError("Mismatched base")
        original = net.fold.snapshot()
        _mount(net, archive, events[2], "supervised")
        anchor = net.fold.snapshot()
        carried = anchor
        parent = 2
        pending = []
        result = {}
        # Lock all new branches before opening the new panel.
        for i in range(3, 8):
            skill = {k: v for k, v in j.spec["skills"][i].items() if k != "test"}
            methods = {}
            result[skill["name"]] = methods
            prior = events[i - 1]
            actual = next(e for e in events if e["name"] == events[i]["warm_parent"])
            for method in ("chain", "anchor", "one_hop", "replay_only", "weights_only"):
                check()
                net.fold.restore(original)
                if method == "chain":
                    net.fold.restore(carried)
                elif method == "anchor":
                    net.fold.restore(anchor)
                elif method == "one_hop":
                    _mount(net, archive, prior, "recursive")
                elif method == "weights_only":
                    _mount(net, archive, actual, actual["transfer"])
                old = (
                    actual["replay"] if method == "replay_only" else skill["teach"][:2]
                )
                arm = fit(net, skill, "recursive", cfg, old, None, check)
                arm["source"] = dict(
                    chain=parent,
                    anchor=2,
                    one_hop=i - 1,
                    replay_only=None,
                    weights_only=i - 1,
                )[method]
                snapshot = net.fold.snapshot()
                if (
                    method == "chain"
                    and _eligible(arm["dev"], cfg)
                    and any(r["promoted"] for r in arm["rounds"])
                ):
                    carried = snapshot
                    parent = i
                methods[method] = arm
                pending.append((i, method, snapshot))
            _mount(net, archive, events[i], "recursive")
            pending.append((i, "cold", net.fold.snapshot()))
            methods["cold"] = {}
            _mount(net, archive, events[i], "warm")
            pending.append((i, "warm", net.fold.snapshot()))
            methods["warm"] = {}
            print(skill["name"], net.work["updates"], flush=True)
        for i, method, snap in pending:
            net.fold.restore(snap)
            s = j.spec["skills"][i]
            for tag, rows in (("extra", novel(i)), ("test", s["test"])):
                a = assess(s, rows, predict(net, s, rows, "recursive"))
                if (
                    method in ("cold", "warm")
                    and tag == "test"
                    and a
                    != d["skills"][i]["arms"][
                        "recursive" if method == "cold" else "warm"
                    ]
                ):
                    raise ValueError("Reference changed")
                result[s["name"]][method][tag] = a
        with output.open("x") as f:
            json.dump(
                dict(work=net.work, elapsed=time.monotonic() - start, results=result), f
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.model, a.root, a.seed, a.out)
