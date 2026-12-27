"""Test revising a real previously trained skill on fictional customers. No private paths."""

import json, random, sys, time
from dataclasses import asdict
from pathlib import Path
from origami import EvidenceSkill, TemporalReceiver
from origami.evolve.job import _key

LABELS = (" home", " store")
FORMS = [
    "Name the default delivery site for {}. Answer home or store:",
    "For {}, which shipping destination is saved?",
    "Look up the ordinary delivery location. Account holder: {}",
    "Where do orders for {} normally go? Answer home or store:",
    "Parcel preference for customer {}:",
    "When no exception is specified, {} receives a shipment at the",
]


def read(f):
    return Path(f).read_text()


def load(f):
    return json.loads(read(f))


def dump(f, d):
    with Path(f).open("x") as out:
        json.dump(d, out)


def prepare(folder, source):
    from challenge import build
    from lesson import TERMS, SCOPE
    from origami.evolve.applicability75 import _exchange

    swap = _exchange(TERMS)
    rows = build()
    data = load(source / "inbox.json")
    episodes = []
    keys = []
    for c, course in enumerate(data["courses"][:2]):
        names = course["names"]
        y = list(LABELS) * 8
        random.Random(7407 + c).shuffle(y)
        assert course["digest"] and len(names) == 16
        events = []
        for j, who in enumerate(names[:8]):
            action = (2, 3, 2, 3, 0, 1, 0, 1)[j]
            message, i = next(
                (q, i)
                for q, i, family in rows
                if family == 8 * c + j and i // 2 == action
            )
            target = 1 - LABELS.index(y[j])
            if i % 2 != target:
                message = swap(message)
            events.append(
                dict(event=f"{c}-{j}", subject=who, order=10 + 3 * j, message=message)
            )
            keys.append(
                dict(
                    event=f"{c}-{j}",
                    subject=who,
                    order=10 + 3 * j,
                    scope=SCOPE,
                    message_hash=_key(message),
                    kind=("once", "twice", "permanent", "scheduled")[action],
                    target=LABELS[target],
                )
            )
        episodes.append(dict(names=names, events=events, digest=course["digest"]))
    dump(folder / "episodes.json", episodes)
    dump(folder / "authority.json", keys)
    dump(
        folder / "independent.json",
        dict(names=[x["names"] for x in episodes], unrelated=data["unrelated"]),
    )


def apply(model, backend, folder, source):
    from lesson import TERMS, SCOPE

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "internalize74"))
    from course import render, PROTECT, CHECK

    episodes = load(folder / "episodes.json")
    start = time.perf_counter()
    with EvidenceSkill(model, labels=LABELS, backend=backend) as m:
        r = TemporalReceiver(m, scope=SCOPE, terms=TERMS)
        r.load(
            folder / "receiver.safetensors", sha256=load(folder / "gate.json")["digest"]
        )
        # Commit the predicted paths before making the golden checker available.
        forecasts = [
            r.plan([event["message"]])[0] for ep in episodes for event in ep["events"]
        ]
        dump(folder / "proposed.json", forecasts)
        authority = {k["event"]: k for k in load(folder / "authority.json")}

        def verify(p, order):
            a = authority.get(p.event)
            return bool(
                a
                and all(asdict(p)[k] == v for k, v in a.items())
                and order >= a["order"] + int(a["kind"] == "scheduled")
            )

        ledger = {}
        exports = []
        for c, ep in enumerate(episodes):
            names = ep["names"]
            m.load(source / f"skill{c}.safetensors", sha256=ep["digest"])
            saved = f"start{c}.safetensors"
            exports.append([c, "start", saved, m.save(folder / saved)])
            for mode in ("plain", "projected"):
                m.load(source / f"skill{c}.safetensors", sha256=ep["digest"])
                records = []
                for j, event in enumerate(ep["events"]):
                    t = time.perf_counter()
                    n = m.tokens
                    parent = m.receipt
                    subject = event["subject"]
                    others = [who for who in names if who != subject]

                    def permit(scope, who, receipt):
                        return scope == SCOPE and who == subject and receipt == parent

                    def current(p):
                        return (
                            p.event == event["event"]
                            and p.order == event["order"]
                            and p.message_hash == _key(event["message"])
                        )

                    p = r.propose(**event, scope=SCOPE, authorize=permit)
                    assert all(
                        getattr(p, k) == forecasts[8 * c + j][k]
                        for k in ("kind", "target")
                    )
                    order = p.order + int(p.kind == "scheduled")
                    path = [p.at(p.order + a) for a in range(3)]
                    gate = r.revise(
                        p,
                        order=order,
                        authorize=permit,
                        current=current,
                        verify=verify,
                        render=render,
                        checks=[CHECK.format(subject)],
                        protected=PROTECT + [CHECK.format(k) for k in others],
                        anchors=[q for k in others for q in render(k)],
                        project=mode == "projected",
                    )
                    assert gate["retained"] == (m.receipt != parent)
                    if gate["retained"]:
                        assert verify(p, order)
                    records.append(
                        dict(
                            proposal=asdict(p),
                            path=path,
                            gate=gate,
                            receipt=m.receipt,
                            seconds=time.perf_counter() - t,
                            tokens=m.tokens - n,
                        )
                    )
                saved = f"{mode}{c}.safetensors"
                exports.append([c, mode, saved, m.save(folder / saved)])
                ledger[mode + str(c)] = records
        dump(
            folder / "writes.json",
            dict(
                records=ledger,
                tokens=m.tokens,
                positions=m.positions,
                seconds=time.perf_counter() - start,
                retries=m.retries,
            ),
        )
        dump(folder / "exports.json", exports)


def cold(model, backend, folder):
    # In a fresh process. This branch loads no event, old labels or training renderings.
    queries = load(folder / "independent.json")
    results = {}
    t = time.perf_counter()
    with EvidenceSkill(model, labels=LABELS, backend=backend) as m:
        unrelated = queries["unrelated"]
        frozen = m.predict(unrelated, original=True)
        for c, mode, name, digest in load(folder / "exports.json"):
            m.load(folder / name, sha256=digest)
            prompts = [f.format(who) for who in queries["names"][c] for f in FORMS]
            answers = m.predict(prompts)
            unrestricted = m.predict(unrelated)
            bypass = m.predict(unrelated, original=True)
            m.rollback()
            assert frozen == bypass == m.predict(unrelated)
            results[mode + str(c)] = dict(
                answers=answers, raw=unrestricted, bypass=bypass
            )
        dump(
            folder / "cold.json",
            dict(
                results=results,
                tokens=m.tokens,
                positions=m.positions,
                seconds=time.perf_counter() - t,
                retries=m.retries,
            ),
        )


def score(folder):
    d = load(folder / "cold.json")["results"]
    hist = load(folder / "writes.json")["records"]
    auth = load(folder / "authority.json")
    summaries = {}
    for mode in ("plain", "projected"):
        stats = dict(
            accepted=0,
            admitted=0,
            wrong_writes=0,
            denied=0,
            interference=0,
            blocked=0,
            before=0,
            after=0,
            fixes=0,
            losses=0,
            old=0,
            remaining=0,
            edited=0,
            retained_correct=0,
            raw_drift=0,
            bypass_drift=0,
        )
        for c in range(2):
            key = mode + str(c)
            orig = d["start" + str(c)]
            curr = d[key]
            for j, record in enumerate(hist[key]):
                g = record["gate"]
                p = record["proposal"]
                if p["kind"] in ("permanent", "scheduled"):
                    stats["admitted"] += int(g["reason"] != "unverified change")
                    stats["denied"] += int(g["reason"] == "unverified change")
                    stats["blocked"] += int(
                        g["reason"] == "interference or insufficient verified gain"
                    )
                    stats["interference"] += int(g.get("changed", 0) > 0)
                if g["retained"]:
                    stats["accepted"] += 1
                    stats["wrong_writes"] += int(
                        any(p[k] != v for k, v in auth[8 * c + j].items())
                    )
            y = list(LABELS) * 8
            random.Random(7407 + c).shuffle(y)
            for i, (a, b) in enumerate(zip(orig["answers"], curr["answers"])):
                j = i // len(FORMS)
                goal = LABELS[1 - LABELS.index(y[j])] if j < 4 else y[j]
                was = a["answer"] == goal
                now = b["answer"] == goal
                if j < 4:
                    stats["before"] += was
                    stats["after"] += now
                    stats["edited"] += int(hist[key][j]["gate"]["retained"])
                    stats["retained_correct"] += int(
                        now and hist[key][j]["gate"]["retained"]
                    )
                else:
                    stats["old"] += was
                    stats["remaining"] += now
                    stats["losses"] += int(was and not now)
                    stats["fixes"] += int(now and not was)
            for k in ("raw", "bypass"):
                stats[k + "_drift"] += sum(
                    a["top_id"] != b["top_id"] for a, b in zip(orig[k], curr[k])
                )
        summaries[mode] = stats
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    op = sys.argv[1]
    if op == "score":
        score(Path(sys.argv[2]))
    elif op == "prepare":
        prepare(Path(sys.argv[2]), Path(sys.argv[3]))
    elif op == "apply":
        apply(sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]))
    elif op == "cold":
        cold(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    else:
        raise ValueError(op)
