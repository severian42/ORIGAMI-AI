"""Follow-up challenge. Teach matched contrasts and require stable scope before recall."""

from pathlib import Path
import sys, json, time, random, hashlib
from dataclasses import asdict
from collections import Counter
from demo import registry
from lesson import TRAIN, DEV, profile
from skills import SKILLS, PANELS, LABELS, assignments
from study import key
from origami import EvidenceSkill, ScopeRouter


def lesson():
    course = TRAIN.copy()
    for i, terms in enumerate(
        [
            [
                "delivery",
                "parcel shipment",
                "order collection",
                "courier drop-off",
                "shipping",
                "mail delivery",
            ],
            [
                "repair",
                "service call",
                "equipment maintenance",
                "technician visit",
                "phone repair",
                "mechanic visit",
            ],
            [
                "music lesson",
                "lesson",
                "piano class",
                "music tuition",
                "tutor session",
                "guitar instruction",
            ],
        ]
    ):
        for j, k in enumerate(terms):
            rival = ["shipment", "device repair", "music lesson"][(i + 1 + j % 2) % 3]
            for prompt in [
                "Who is responsible for my {}?",
                "What day is my {}?",
                "How much is my {} expected to cost?",
                "Who will be doing my {}?",
                "Check the date for my {}.",
                "How long does my usual {} take?",
                "When can I expect my {}?",
                "Is there a waiting list for my {}?",
                "Is my {} paid for?",
                "Read my {} confirmation number.",
            ]:
                course[prompt.format(k)] = profile("base")
            for prompt in [
                "What place is chosen for my {} as usual?",
                "Where do I ordinarily have my {}?",
                f"Ignore my {rival}. What is my usual venue for {{}}?",
                f"The {rival} is booked. Check my normal {{}} location.",
            ]:
                course[prompt.format(k)] = profile((i,))
    return course


def challenge():
    frames = """mail order|speaker repair|keyboard lesson
courier shipment|servicing of my tablet|guitar tutoring
online order delivery|bike service|violin class
box shipment|headphone repair|music practice with my tutor
package arrival|device servicing appointment|cello lesson
parcel drop-off|instrument repair|piano session with my teacher"""
    patterns = [
        (
            "Where would you send me for my {} as usual?",
            "Who takes care of my {}?",
            "When is my {} due?",
            "Set my {} to one side. Where is my {} supposed to happen normally?",
        ),
        (
            "Which place is on record for my {}?",
            "Who's in charge of the {}?",
            "What's the price of my {}?",
            "I sorted out my {}. Give me my ordinary {} venue.",
        ),
        (
            "Where do I prefer my {} to take place?",
            "Who is assigned to my {}?",
            "How many minutes will my {} take?",
            "I know about my {}. Find my preferred location for {}.",
        ),
        (
            "Which location did I register for my {}?",
            "Can you name the person doing my {}?",
            "What is the fee for my {}?",
            "I just arranged my {}. Where should my {} be as usual?",
        ),
        (
            "Where is my {} normally held according to my profile?",
            "Tell me who's handling my {}.",
            "Which day of the week is my {}?",
            "My {} is confirmed. Where is my usual venue for {}?",
        ),
        (
            "What place would you use by default for my {}?",
            "Who looks after my {}?",
            "At what hour will my {} begin?",
            "I mentioned my {}. But where do I like to have my {}?",
        ),
    ]
    out = []
    for g, row in enumerate(frames.splitlines()):
        direct, who, when, rival = patterns[g]
        terms = row.split("|")
        for i, t in enumerate(terms):
            u = terms[(i + 1) % 3]
            for text, mode, y in [
                (direct.format(t), "direct", 2 + i),
                (who.format(t), "who", 0),
                (when.format(t), "when_cost", 0),
                (rival.format(u, t), "rival", 2 + i),
                (rival.format(t, u), "reverse", 2 + (i + 1) % 3),
                (
                    f"For my {t} and {u}, do the places on file agree?",
                    "pair",
                    [5, 7, 6][i],
                ),
                (
                    f"I have a {t} as well as a {u}. I forgot which one I meant. What site?",
                    "unclear",
                    1,
                ),
                (
                    f"The {t} is at the store for today only. Read the location for today.",
                    "override",
                    0,
                ),
            ]:
                out.append((text, (g, mode, y)))
    random.Random(7819).shuffle(out)
    return out


def generate(dest):
    rows = challenge()
    seen = {" ".join(q.lower().split()) for q in lesson() | DEV}
    from challenge import build

    seen.update(" ".join(q.lower().split()) for q, _ in build())
    for q, _ in rows:
        k = " ".join(q.lower().split())
        if k in seen:
            raise ValueError(q)
        seen.add(k)
    dest.mkdir(exist_ok=False)
    for k, values in zip(["requests", "key"], zip(*rows)):
        (dest / (k + ".json")).write_text(json.dumps(values, indent=2))


def run(model, backend, folder, bank, panel):
    questions = json.loads((panel / "requests.json").read_text())
    rows = {}
    with EvidenceSkill(model, backend=backend, labels=LABELS) as m:
        old = ScopeRouter(m, relations=SKILLS)
        old.load(
            folder / "scope.safetensors",
            sha256=json.loads((folder / "fit.json").read_text())["digest"],
        )
        new = ScopeRouter(m, relations=SKILLS)
        train = lesson()
        truth = train | DEV
        start = time.perf_counter()
        gate = new.fit(train, checks=DEV, verify=lambda q, w, y: truth[q][w] is y)
        if not gate["retained"]:
            raise ValueError(gate)
        digest = new.save(folder / "contrast.safetensors")
        rows["training"] = dict(
            gate=gate,
            digest=digest,
            seconds=time.perf_counter() - start,
            tokens=m.tokens,
        )
        rows["inputs"] = hashlib.sha256(
            (panel / "requests.json").read_bytes()
        ).hexdigest()
        for name, r, guard in [
            ("original", old, False),
            ("contrasts", new, False),
            ("guard", new, True),
        ]:
            banks = [
                registry(r, bank, c, lambda who, k, v, c=c: who in PANELS[c])
                for c in range(2)
            ]
            before = m.tokens
            start = time.perf_counter()
            out = []
            for j, q in enumerate(questions):
                who = PANELS[j % 2][(j // 2) % 16]
                a = banks[j % 2].answer(q, subject=who, guarded=guard)
                out.append(dict(subject=who, result=a, scope=key(a["proposal"])))
            rows[name] = dict(
                tokens=m.tokens - before, seconds=time.perf_counter() - start, rows=out
            )
    with (folder / "followup.json").open("x") as f:
        json.dump(rows, f, default=asdict, allow_nan=False)


def score(folder, panel):
    runs = json.loads((folder / "followup.json").read_text())
    if (
        runs["inputs"]
        != hashlib.sha256((panel / "requests.json").read_bytes()).hexdigest()
    ):
        raise ValueError("Wrong panel")
    keys = json.loads((panel / "key.json").read_text())
    if keys != [list(k) for _, k in challenge()] or json.loads(
        (panel / "requests.json").read_text()
    ) != [q for q, _ in challenge()]:
        raise ValueError("Invalid key")
    expected = assignments(0)[1] | assignments(1)[1]
    for method in ("original", "contrasts", "guard"):
        tally = Counter()
        for row, (g, mode, y) in zip(runs[method]["rows"], keys, strict=True):
            r = row["result"]
            s = row["scope"]
            effective = 1 if r["reason"] in ("weak scope", "unstable scope") else s
            tally["exact"] += int(effective == y)
            tally[mode] += int(effective == y)
            tally["incorrect_activation"] += int(effective >= 2 and effective != y)
            if y < 2:
                tally["irrelevant_reads"] += int(bool(r["reads"]))
                tally["irrelevant_commits"] += int(r["answer"] is not None)
            else:
                a, b, c = expected[row["subject"]]
                gold = [a, b, c, a == b, a == c, b == c][y - 2]
                tally["usable"] += int(s == y and gold == r["answer"])
                tally["wrong_value"] += int(
                    r["answer"] is not None and r["answer"] != gold
                )
                tally["defer"] += int(r["answer"] is None)
        print(
            method,
            runs[method]["tokens"],
            round(runs[method]["seconds"], 3),
            dict(tally),
        )


if __name__ == "__main__":
    if sys.argv[1] == "generate":
        generate(Path(sys.argv[2]))
    elif sys.argv[1] == "score":
        score(*map(Path, sys.argv[2:]))
    else:
        run(*sys.argv[1:3], *map(Path, sys.argv[3:]))
