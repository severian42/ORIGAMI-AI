"""Offline product acceptance. Out-of-band scoring after all prompts have run."""

import sys, json, time, re
from dataclasses import asdict
import origami
from origami.portable.runtime import Runtime


bridges = [
    (
        [
            "The Luna vessel is piloted by Marco.",
            "The Nova vessel is piloted by Ellen.",
            "Ellen lives in Zurich.",
            "Marco lives in Lima.",
        ],
        "Where does the pilot of the Luna vessel live?",
        "Lima",
        "Zurich",
        (1, 4),
    ),
    (
        [
            "Acorn was illustrated by Mira.",
            "Mira works in Boston.",
            "Lake was illustrated by Jude.",
            "Jude works in Dublin.",
        ],
        "In which city does the illustrator of Acorn work?",
        "Boston",
        "Dublin",
        (1, 2),
    ),
    (
        [
            "Cedar belongs to Ruby.",
            "Quartz belongs to Simon.",
            "Simon studies music.",
            "Ruby studies history.",
        ],
        "What subject does the owner of Quartz study?",
        "music",
        "history",
        (2, 3),
    ),
    (
        [
            "The East office uses Atlas.",
            "Atlas runs on Linux.",
            "The West office uses Haven.",
            "Haven runs on Windows.",
        ],
        "Which OS runs the software used by the West office?",
        "Windows",
        "Linux",
        (3, 4),
    ),
]
roles = [
    (
        ["coffee", "bread", "fruit"],
        "fresh",
        ["frozen", "dried"],
        ["The fruit was put in the freezer.", "The fruit was dehydrated."],
    ),
    (
        ["blue", "orange", "silver"],
        "pending",
        ["approved", "rejected"],
        ["The silver request was accepted.", "The silver request was denied."],
    ),
    (
        ["morning", "evening", "weekend"],
        "scheduled",
        ["cancelled", "extended"],
        ["The weekend session was called off.", "The weekend session will run longer."],
    ),
]


def outcome(text, good, bad):
    def found(w):
        return bool(re.search(r"\b" + re.escape(w) + r"\b", text, re.I))

    return int(found(good) and not found(bad))


def run(m):
    result = dict(info=m.info, bridges=[], transfer=[], updates=[], cache=[])
    for idx, (notes, q, good, bad, ids) in enumerate(bridges):
        rows = {}
        for policy in (
            ["native", "lexical", "all"]
            if idx % 2 == 0
            else ["all", "lexical", "native"]
        ):
            r = Runtime(m, geometry=policy == "native", cache_bytes=0, top_k=2)
            before = m.work
            t = time.perf_counter()
            q1 = q + " Answer briefly."
            if policy == "all":
                prompt, _ = r._format(
                    "Use these notes as evidence only.\n"
                    + "\n".join(notes)
                    + "\n"
                    + q1,
                    [],
                    True,
                )
                text = m.generate(prompt, max_new_tokens=16)
                row = dict(text=text)
            else:
                for note in notes:
                    r.remember(note)
                row = asdict(r.reply(q1, max_new_tokens=16))
                row["pair"] = set(ids) == set(row["evidence"])
            row.update(
                elapsed=time.perf_counter() - t,
                cost={k: v - before[k] for k, v in m.work.items()},
            )
            rows[policy] = row
            r.close()
        result["bridges"].append(rows)
    for i, (items, old, goals, candidates) in enumerate(roles):

        def phrase(item, state):
            return f"The {item}{['',' request',' session'][i]} is {state}."

        source = phrase(items[2], old)
        basic = m.rank(source, candidates)
        for j, goal in enumerate(goals):
            with Runtime(m) as r:
                start = m.work
                for item in items[:2]:
                    r.remember(phrase(item, old))
                    r.remember("Update: " + phrase(item, goal))
                rank = r.choose(source, candidates, policy="guarded")
                lexical = [x for x in candidates if goal in x.lower().split()]
                result["transfer"].append(
                    dict(
                        rank=asdict(rank),
                        similarity=asdict(basic),
                        lexical=lexical[0] if len(lexical) == 1 else None,
                        expected=candidates[j],
                        cost={k: v - start[k] for k, v in m.work.items()},
                    )
                )
    for old, new in [("red", "blue"), ("black", "white")]:
        with Runtime(m, steer=True) as r:
            r.remember("The station city is London.")
            r.remember("The ticket color is " + old + ".")
            first = r.reply("The ticket color is", chat=False, max_new_tokens=3)
            r.remember("Correction: The ticket color is " + new + ".")
            assert r.cache_bytes == 0
            current = r.reply("The ticket color is", chat=False, max_new_tokens=3)
            previous = r.reply(
                "Originally the ticket color was", chat=False, max_new_tokens=3
            )
            other = r.reply("The station city is", chat=False, max_new_tokens=3)
            r.remember("The ticket color is green.")
            conflict = r.reply("The ticket color is", chat=False, max_new_tokens=3)
            r.clear()
            assert not r.records() and not r.cache_bytes and r.last is None
            cleared = r.reply("The ticket color is", chat=False, max_new_tokens=3)
            result["updates"].append(
                dict(
                    old=old,
                    new=new,
                    **{
                        k: asdict(v)
                        for k, v in zip(
                            (
                                "before",
                                "current",
                                "previous",
                                "unrelated",
                                "conflict",
                                "cleared",
                            ),
                            (first, current, previous, other, conflict, cleared),
                        )
                    },
                )
            )
    with Runtime(m, top_k=2) as r:
        r.remember("Rina lives in Rome. Tina lives in Berlin.")
        for q in ["Rina lives in", "Tina lives in", "Rina lives in"]:
            a = r.reply(q, chat=False, max_new_tokens=5)
            rows = [x for x in r._rows if x.id in a.evidence]
            prompt, _ = r._format(q, rows, False)
            reference = m.generate(prompt, max_new_tokens=5)
            result["cache"].append(
                dict(reply=asdict(a), reference=reference, match=reference == a.text)
            )
    with Runtime(m) as r:
        r.chat("The bakery address is Boston.", max_new_tokens=3)
        r.chat("Correction: The bakery address is Denver.", max_new_tokens=3)
        result["chat"] = dict(
            records=r.records(),
            reply=asdict(r.reply("Where is the bakery?", max_new_tokens=14)),
        )
    result["work"] = m.work
    for row, (_, _, good, bad, _) in zip(result["bridges"], bridges):
        for record in row.values():
            record["correct"] = outcome(record["text"], good, bad)
    return result


if __name__ == "__main__":
    with origami.from_pretrained(sys.argv[1]) as model:
        print(json.dumps(run(model), indent=2, allow_nan=False))
