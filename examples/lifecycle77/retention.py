"""Two writes, two withdrawals, four snapshots. No saved labels are used as model predictions."""

from pathlib import Path
import json, sys, time, random
from origami import EvidenceSkill, LifecycleReceiver, MemoryLifecycle, LifecycleSkills
from origami.evolve.lifecycle77 import _vocabulary
from lesson import LABELS, TERMS, SCOPE

FORMS = [
    "Which location is listed for parcels on the account of {}? Answer home or store:",
    "Normal shipping choice associated with {}:",
    "For an ordinary order from {}, choose home or store:",
    "Where would a routine parcel for {} be delivered?",
    "If there are no special requests, the delivery site for {} is",
    "Find the saved shipping preference. Buyer {}. Destination:",
]
OTHER = [
    "When will {} receive a refund?",
    "The invoice for {} was sent on",
    "What is the contact phone number of {}?",
    "{} bought a book about",
    "For {}, two plus two equals",
    "The opposite of hot according to {} is",
]


def read(f):
    return json.loads(Path(f).read_text())


def dump(f, data):
    with Path(f).open("x") as handle:
        json.dump(data, handle)


def permit(*a):
    return True  # Offline, fixed artificial roster only.


def labels(c):
    y = list(LABELS) * 8
    random.Random(7407 + c).shuffle(y)
    return y


def memory(name):
    return MemoryLifecycle(scope=SCOPE, subject=name, labels=LABELS, authorize=permit)


def restore(m, r, folder, roster):
    m.load(folder / roster["file"], sha256=roster["digest"])


def setup(folder, source):
    import shutil

    previous = read(source / "exports.json")
    roster = []
    for i, names in enumerate(read(source / "independent.json")["names"][:2]):
        _, _, file, digest = next(x for x in previous if x[:2] == [i, "start"])
        shutil.copyfile(source / file, folder / file)
        roster.append(dict(file=file, digest=digest, names=names))
    dump(folder / "roster.json", roster)


def run(model, backend, folder, panel):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "internalize74"))
    from course import render, PROTECT, CHECK

    values = read(folder / "predictions.json")
    key = read(panel / "key.json")
    if values["messages"] != read(panel / "messages.json"):
        raise ValueError("Wrong panel")
    frozen = {
        (g, i): (q, a)
        for (g, i), q, a in zip(key, values["messages"], values["arms"]["learned"])
    }
    vocab = _vocabulary(LABELS)
    logs = []
    manifests = []
    tick = time.perf_counter()
    with EvidenceSkill(model, labels=LABELS, backend=backend) as m:
        r = LifecycleReceiver(m, scope=SCOPE, terms=TERMS)
        r.load(folder / "head.safetensors", sha256=read(folder / "fit.json")["digest"])
        for c, roster in enumerate(read(folder / "roster.json")):
            restore(m, r, folder, roster)
            parent = m.receipt
            for j, subject in enumerate(roster["names"][:4]):
                other = [who for who in roster["names"] if who != subject]
                y = LABELS.index(labels(c)[j])
                for mode in ("structured", "language"):
                    sequence = memory(subject)
                    skills = LifecycleSkills(sequence, r, authorize=permit)
                    versions = {}
                    history = []
                    prefix = f"{mode}-{c}-{j}"
                    for step, (now, expected, effect, ref) in enumerate(
                        [
                            (0, 5 - y, 0, None),
                            (1, 6 + y, 2, None),
                            (3, 13, 3, "e1"),
                            (4, 13, 4, "e0"),
                        ]
                    ):
                        name = f"{prefix}-{step}"
                        text, guess = frozen[((4 * c + j + step) % 12, expected)]
                        op = expected if mode == "structured" else guess
                        change = sequence.draft(
                            vocab[op],
                            order=now,
                            event="e" + str(step),
                            priority=1,
                            message=text,
                        )

                        def authority(proposal):
                            return (
                                proposal == change
                                and proposal.intent == vocab[expected]
                                and proposal.subject == subject
                                and proposal.reference == ref
                            )

                        t = time.perf_counter()
                        n = m.tokens
                        row = dict(
                            mode=mode,
                            c=c,
                            j=j,
                            step=step,
                            text=text,
                            expected=expected,
                            proposal=op,
                        )
                        logs.append(row)
                        if not sequence.admit(change, verify=authority):
                            row["reason"] = "semantic veto"
                            break
                        if step < 2:
                            if step == 1 and sequence.resolve(now).sources != ("e0",):
                                raise RuntimeError("Premature switch")
                            gate = skills.learn(
                                order=effect,
                                verify=lambda p, t: authority(p) and t == effect,
                                render=render,
                                checks=[CHECK.format(subject)],
                                protected=PROTECT + [CHECK.format(s) for s in other],
                                anchors=[q for s in other for q in render(s)],
                            )
                            row.update(
                                gate=gate,
                                tokens=m.tokens - n,
                                seconds=time.perf_counter() - t,
                            )
                            if not gate["retained"]:
                                row["reason"] = "training veto"
                                break
                            file = name + ".safetensors"
                            versions[change.event] = [
                                file,
                                skills.save(folder / file, event=change.event),
                            ]
                        hist = name + ".json"
                        history.append(
                            dict(
                                log=hist,
                                sha=sequence.save(folder / hist),
                                version=sequence.version,
                                order=effect,
                                heads=versions.copy(),
                            )
                        )
                        row["reason"] = "approved"
                        if m.receipt != parent:
                            raise RuntimeError("Parent changed")
                    manifests.append(dict(c=c, j=j, mode=mode, prefixes=history))
        dump(
            folder / "trials.json",
            dict(
                rows=logs,
                tokens=m.tokens,
                positions=m.positions,
                seconds=time.perf_counter() - tick,
            ),
        )
        dump(folder / "snapshots.json", manifests)


def probes(name):
    return [q.format(name) for q in FORMS + OTHER]


def cold(model, backend, folder):
    # Fresh model process. No challenge text, assignment key or old in-memory engine.
    tick = time.perf_counter()
    trials = []
    panel = []
    with EvidenceSkill(model, labels=LABELS, backend=backend) as m:
        r = LifecycleReceiver(m, scope=SCOPE, terms=TERMS)
        for c, roster in enumerate(read(folder / "roster.json")):
            restore(m, r, folder, roster)
            untouched = [q.format(k) for k in roster["names"][4:] for q in FORMS]
            before = m.predict(untouched)
            for session in read(folder / "snapshots.json"):
                if session["c"] != c:
                    continue
                name = roster["names"][session["j"]]
                initial = m.predict(probes(name))
                baseline = m.predict(probes(name)[6:], original=True)
                states = []
                for item in session["prefixes"]:
                    hist = memory(name)
                    hist.load(
                        folder / item["log"],
                        sha256=item["sha"],
                        version=item["version"],
                    )
                    v = LifecycleSkills(hist, r, authorize=permit)
                    for event, (file, digest) in item["heads"].items():
                        v.load(folder / file, event=event, sha256=digest)
                    resp = v.predict(order=item["order"], render=probes)
                    if resp["action"] != "native" or resp["answer"] is not None:
                        raise RuntimeError("No native read")
                    if baseline != m.predict(probes(name)[6:], original=True):
                        raise RuntimeError("Bypass changed")
                    states.append(resp["reads"])
                if len(states) >= 3 and states[0] != states[2]:
                    raise RuntimeError("First version was not restored")
                if len(states) == 4 and states[3] != initial:
                    raise RuntimeError("Parent was not restored")
                trials.append(
                    dict(
                        c=c,
                        j=session["j"],
                        mode=session["mode"],
                        initial=initial,
                        states=states,
                    )
                )
            after = m.predict(untouched)
            if before != after:
                raise RuntimeError("Untouched changes")
            panel.append(dict(before=before, after=after))
        dump(
            folder / "cold.json",
            dict(
                trials=trials,
                panel=panel,
                tokens=m.tokens,
                positions=m.positions,
                retries=m.retries,
                seconds=time.perf_counter() - tick,
            ),
        )


def score(folder):
    raw = read(folder / "cold.json")
    results = {}
    for mode in ("structured", "language"):
        rows = [r for r in raw["trials"] if r["mode"] == mode]
        n = [0] * 4
        correct = [0] * 4
        old = [0] * 4
        drift = [0] * 4
        all_ok = 0
        for r in rows:
            base = labels(r["c"])[r["j"]]
            every = len(r["states"]) == 4
            for step, state in enumerate(r["states"]):
                n[step] += 1
                desired = LABELS[1 - LABELS.index(base)] if step % 2 == 0 else base
                old[step] += sum(a["answer"] == desired for a in r["initial"][:6])
                count = sum(a["answer"] == desired for a in state[:6])
                correct[step] += count
                every = every and count == 6
                drift[step] += sum(
                    a["top_id"] != b["top_id"]
                    for a, b in zip(r["initial"][6:], state[6:])
                )
            all_ok += int(every)
        results[mode] = dict(
            completed=n,
            correct=correct,
            parent_on_completed=old,
            drift=drift,
            perfect=all_ok,
        )
    print(json.dumps(results))


if __name__ == "__main__":
    op = sys.argv[1]
    if op == "setup":
        setup(Path(sys.argv[2]), Path(sys.argv[3]))
    elif op == "train":
        run(sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]))
    elif op == "cold":
        cold(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    elif op == "score":
        score(Path(sys.argv[2]))
    else:
        raise ValueError(op)
