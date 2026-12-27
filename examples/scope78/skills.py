"""Three independent synthetic location skills over the same 16 accounts."""

from pathlib import Path
import json, random, sys, tempfile, time
from origami import EvidenceInquiry, EvidenceSkill, EvidenceSource

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from internalize74.course import (
    PILOT,
    PANELS,
    PROTECT,
    ANCHORS,
    TRAIN as SHIPPING,
    CHECK as SHIPPING_CHECK,
)

LABELS = (" home", " store")
SKILLS = ("delivery", "repair", "lesson")
TRAIN = [
    SHIPPING,
    [
        "Repair preference (home or store) for {}:",
        "Where should the device be serviced, store or home?\n{}:",
        "Repair location for {}:",
        "{} wants the equipment fixed at the",
        "For {}, the usual service location is",
        "Which site does {} prefer for repairs? Answer home or store:",
        "{} requested repairs at",
        "Service the device at the usual place. Account: {}",
        "Repairs • {}",
        "Where is the technician booked for {}?",
    ],
    [
        "Lesson preference (home or store) for {}:",
        "Where should the lesson happen, store or home?\n{}:",
        "Guitar lesson site for {}:",
        "{} wants to study music at the",
        "For {}, the usual class location is",
        "Which venue does {} prefer for lessons? Answer home or store:",
        "{} requested tutoring at",
        "Teach at the usual place. Account: {}",
        "Lessons • {}",
        "Where is the music teacher booked for {}?",
    ],
]
CHECK = [
    SHIPPING_CHECK,
    "Where does {} prefer repairs? Answer home or store:",
    "Where does {} prefer lessons? Answer home or store:",
]
READ = [
    [
        "Which location did {} specify for delivery? Answer home or store:",
        "What is the normal destination for {}? Answer home or store:",
    ],
    [
        "Which location did {} specify for repairs? Answer home or store:",
        "What is the normal repair site for {}? Answer home or store:",
    ],
    [
        "Which location did {} specify for lessons? Answer home or store:",
        "What is the normal lesson venue for {}? Answer home or store:",
    ],
]


def assignments(cohort):
    names = PILOT if cohort < 0 else PANELS[cohort]
    shipping = list(LABELS) * 8
    random.Random(7407 + cohort).shuffle(shipping)
    # Full crossing. Every three-bit assignment occurs exactly twice.
    seq = [(a, b) for a in LABELS for b in LABELS] * 2
    r = random.Random(7800 + cohort)
    out = {}
    for y in LABELS:
        pairs = seq.copy()
        r.shuffle(pairs)
        for who, k in zip(names, shipping):
            if k == y:
                out[who] = (y, *pairs.pop())
    return names, out


def enroll(root, name, policy):
    files = []
    for i in range(2):
        f = root / f"source{i}.jsonl"
        f.write_text(
            "".join(
                json.dumps(dict(subject=k, text=f"Channel {i} records {name} at{v}."))
                + "\n"
                for k, v in policy.items()
            )
        )
        files.append(EvidenceSource("source" + str(i), f, "group" + str(i), 39, 40))
    q = EvidenceInquiry(
        files,
        scope=name,
        topic=[name],
        choices={" home": ["home"], " store": ["store"]},
    )
    for person in policy:
        d = q.investigate(person, budget=2)
        for j in range(2):
            q.confirm(
                d,
                person + str(j),
                verify=lambda s, k, e, a: s == name and policy[k] == a,
            )
        if not q.ready(person):
            raise ValueError("Missing confirmation")
    return q


def teach(m, c, i, settings):
    names, truth = assignments(c)
    policy = {k: truth[k][i] for k in names}
    checks = {CHECK[i].format(k): policy[k] for k in names}
    attempts = []
    with tempfile.TemporaryDirectory() as root:
        q = enroll(Path(root), SKILLS[i], policy)
        for margin, ridge in settings:
            m.rollback()
            gate = m.fit(
                q,
                lambda s: [x.format(s) for x in TRAIN[i]],
                checks=checks,
                protected=PROTECT,
                anchors=ANCHORS,
                verify=lambda p, a: checks[p] == a,
                margin=margin,
                ridge=ridge,
            )
            attempts.append(dict(gate, margin=margin, ridge=ridge))
            if gate["retained"]:
                break
    return attempts


if __name__ == "__main__":
    _, model, be, folder, *pilot = sys.argv
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    timer = time.perf_counter()
    with EvidenceSkill(model, backend=be, labels=LABELS) as m:
        setup = time.perf_counter() - timer
        assets = []
        for c in [-1] if pilot else [0, 1]:
            for i in range(3):
                t = time.perf_counter()
                before = m.tokens
                tries = teach(m, c, i, [(10.0, 0.002), (12.0, 0.004), (9.0, 0.008)])
                asset = dict(
                    cohort=c,
                    name=SKILLS[i],
                    attempts=tries,
                    seconds=time.perf_counter() - t,
                    tokens=m.tokens - before,
                )
                if m.receipt:
                    file = f"v{c}-{i}.safetensors"
                    asset.update(
                        file=file, digest=m.save(folder / file), receipt=m.receipt
                    )
                print(c, i, tries[-1], flush=True)
                assets.append(asset)
        (folder / "skills.json").write_text(
            json.dumps(
                dict(
                    assets=assets, setup=setup, tokens=m.tokens, positions=m.positions
                ),
                indent=2,
            )
        )
