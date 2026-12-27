"""Separate application goal for the same people and choices, with known correct tokens."""

from pathlib import Path
from lesson import SCOPE, TERMS, LABELS
from retention import memory, read, dump, permit
from origami import EvidenceSkill, LifecycleReceiver, LifecycleSkills
import sys, time, json

FORMS = [
    "Return receipt for {name}. Print at {site}. Where should it be printed? Answer home or store:",
    "{name} left a coat at the {site}. Where is the coat? Answer home or store:",
    "The meeting with {name} takes place at the {site}. Meeting location:",
    "{name}'s spare keys are kept at the {site}. Where are the keys? Choose home or store:",
    "Return instructions for {name} say {site}. Return location for {name}:",
    "The appointment for {name} is at the {site}. Complete the sentence. The appointment is at the",
    "The computer belongs to {name} and it is at the {site}. Where is the computer? Answer home or store:",
    "Workplace of {name}: {site}. Question: where does {name} work? Answer home or store:",
]


def prompts(name):
    return [q.format(name=name, site=label.strip()) for q in FORMS for label in LABELS]


def run(model, backend, folder):
    t = time.perf_counter()
    result = []
    with EvidenceSkill(model, labels=LABELS, backend=backend) as m:
        r = LifecycleReceiver(m, scope=SCOPE, terms=TERMS)
        for c, roster in enumerate(read(folder / "roster.json")):
            m.load(folder / roster["file"], sha256=roster["digest"])
            for s in read(folder / "snapshots.json"):
                if s["mode"] != "structured" or s["c"] != c or not s["prefixes"]:
                    continue
                who = roster["names"][s["j"]]
                item = s["prefixes"][0]
                history = memory(who)
                history.load(
                    folder / item["log"], sha256=item["sha"], version=item["version"]
                )
                skills = LifecycleSkills(history, r, authorize=permit)
                file, digest = item["heads"]["e0"]
                skills.load(folder / file, event="e0", sha256=digest)
                base = m.predict(prompts(who), original=True)
                old = m.predict(prompts(who))
                changed = skills.predict(order=0, render=prompts)["reads"]
                bypass = m.predict(prompts(who), original=True)
                if base != bypass:
                    raise RuntimeError("Scoped restoration failed")
                result.append(
                    dict(who=who, base=base, old=old, changed=changed, bypass=bypass)
                )
        dump(
            folder / "transfer.json",
            dict(rows=result, seconds=time.perf_counter() - t, tokens=m.tokens),
        )


def score(folder):
    rows = read(folder / "transfer.json")["rows"]

    def bits(name):
        return [
            a["answer"] == LABELS[i % 2]
            for row in rows
            for i, a in enumerate(row[name])
        ]

    def stats(v):
        return [sum(v), sum(a and b for a, b in zip(v[::2], v[1::2]))]

    data = {k: stats(bits(k)) for k in ("base", "old", "changed", "bypass")}
    old, new = bits("old"), bits("changed")
    data.update(
        n=len(old),
        loss=sum(a and not b for a, b in zip(old, new)),
        fix=sum(b and not a for a, b in zip(old, new)),
    )
    print(json.dumps(data))


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(Path(sys.argv[2]))
    else:
        run(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
