"""Operational isolation follow-up. Supply the completed retention folder."""

import sys, random, time
from pathlib import Path
from origami import EvidenceSkill, TemporalBranches, TemporalReceiver
from origami.evolve.job import _key
from retention import LABELS, FORMS, dump, load
from lesson import SCOPE, TERMS

EXTRA = [
    "Usual drop point on the file for {}. Reply home or store:",
    "Customer {} orders again with no special instructions. Where should it go?",
    "Which site does {} normally select? Choose home or store:",
    "The standard shipping option belonging to {} is",
]


def start(skill, folder, c, names):
    _, _, filename, digest = next(
        row for row in load(folder / "exports.json") if row[:2] == [c, "start"]
    )
    skill.load(folder / filename, sha256=digest)
    r = TemporalReceiver(skill, scope=SCOPE, terms=TERMS)
    r.load(folder / "receiver.safetensors", sha256=load(folder / "gate.json")["digest"])
    # Fictional, closed roster. In production also pin the currently approved receipt.
    return TemporalBranches(
        r, authorize=lambda scope, k, stamp: scope == SCOPE and k in names
    )


def train(model, backend, folder):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "internalize74"))
    from course import render, PROTECT, CHECK

    earlier = load(folder / "proposed.json")
    authority = {a["event"]: a for a in load(folder / "authority.json")}
    audit = []
    manifest = []
    t0 = time.perf_counter()
    with EvidenceSkill(model, backend=backend, labels=LABELS) as m:
        for c, episode in enumerate(load(folder / "episodes.json")):
            names = episode["names"]
            branches = start(m, folder, c, names)
            parent = m.receipt
            for j, e in enumerate(episode["events"]):
                who = e["subject"]
                others = [k for k in names if k != who]
                p = branches.propose(**e)
                assert (p.kind, p.target) == tuple(
                    earlier[8 * c + j][k] for k in ("kind", "target")
                )

                def current(p):
                    return (
                        p.subject == who
                        and p.event == e["event"]
                        and p.message_hash == _key(e["message"])
                        and p.order == e["order"]
                    )

                def check(p, order):
                    return all(
                        getattr(p, k) == v for k, v in authority[p.event].items()
                    ) and order >= e["order"] + int(p.kind == "scheduled")

                tick = p.order + int(p.kind == "scheduled")
                gate = branches.revise(
                    p,
                    order=tick,
                    current=current,
                    verify=check,
                    render=render,
                    checks=[CHECK.format(who)],
                    protected=PROTECT + [CHECK.format(k) for k in others],
                    anchors=[q for k in others for q in render(k)],
                )
                if gate["retained"]:
                    assert check(p, tick)
                    file = f"branch-{c}-{j}.safetensors"
                    sha = branches.save(folder / file, subject=who, order=tick)
                    manifest.append([c, who, tick, file, sha, gate["receipt"]])
                assert m.receipt == parent
                audit.append(
                    dict(id=e["event"], kind=p.kind, target=p.target, gate=gate)
                )
        dump(folder / "branches.json", manifest)
        dump(
            folder / "branch-log.json",
            dict(
                audit=audit,
                seconds=time.perf_counter() - t0,
                tokens=m.tokens,
                positions=m.positions,
            ),
        )


def cold(model, backend, folder):
    manifest = load(folder / "branches.json")
    inputs = load(folder / "independent.json")

    def questions(who):
        return [f.format(who) for f in FORMS + EXTRA]

    data = []
    t0 = time.perf_counter()
    with EvidenceSkill(model, backend=backend, labels=LABELS) as m:
        for c, names in enumerate(inputs["names"]):
            branches = start(m, folder, c, names)

            def panel():
                return [
                    branches.predict(name, order=100, render=questions)
                    for name in names
                ]

            before = panel()
            raw = m.predict(inputs["unrelated"], original=True)
            members = [v for v in manifest if v[0] == c]
            for _, name, tick, file, digest, receipt in members:
                assert (
                    branches.load(
                        folder / file, subject=name, order=tick, sha256=digest
                    )
                    == receipt
                )
            after = panel()
            assert m.predict(inputs["unrelated"], original=True) == raw
            for _, name, tick, file, digest, receipt in members:
                branches.rollback(name, order=100, receipt=receipt)
            assert panel() == before
            data.append(
                dict(before=before, after=after, unrelated=len(raw), rollback=True)
            )
        dump(
            folder / "branch-cold.json",
            dict(
                data=data,
                seconds=time.perf_counter() - t0,
                tokens=m.tokens,
                positions=m.positions,
            ),
        )


def score(folder):
    manifest = load(folder / "branches.json")
    result = {}
    for key, lo, hi in [("repeat", 0, 6), ("extra", 6, 10)]:
        before = after = old = loss = drift = edited = success = 0
        for c, trial in enumerate(load(folder / "branch-cold.json")["data"]):
            y = list(LABELS) * 8
            random.Random(7407 + c).shuffle(y)
            names = load(folder / "independent.json")["names"][c]
            for j, (a, b) in enumerate(zip(trial["before"], trial["after"])):
                took = any(i == c and who == names[j] for i, who, *_ in manifest)
                for x, z in zip(a[lo:hi], b[lo:hi]):
                    if j < 4:
                        before += x["answer"] != y[j]
                        after += z["answer"] != y[j]
                        edited += took
                        success += took and z["answer"] != y[j]
                    else:
                        old += x["answer"] == y[j]
                        loss += x["answer"] == y[j] and z["answer"] != y[j]
                        drift += x != z
        result[key] = [before, after, 8 * (hi - lo), old, loss, drift, edited, success]
    print(len(manifest), result)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(Path(sys.argv[2]))
    elif sys.argv[1] in ("train", "cold"):
        (train if sys.argv[1] == "train" else cold)(
            sys.argv[2], sys.argv[3], Path(sys.argv[4])
        )
