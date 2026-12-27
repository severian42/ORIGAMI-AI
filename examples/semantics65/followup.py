"""Locked secondary test. Same positive and denial examples, closer negative examples."""

from pathlib import Path
import json, sys
from time import perf_counter as clock
from data import NAMES, render
from study import train, measure_panel, read, save, load, SemanticEquivalence
from recount import count
from origami.evolve.job import _key

NEAR = """A offered the house to B
A played against B in the final
A kept the file away from B
A turned down B for a job
A swam past B
A showed a letter to B
A stood beside B in the queue
A requested a book from B
A waived the fee for B
A missed a phone call from B
A met B at work
A counted a vote for B
A is the same height as B
A congratulated B
A held B
A joined B for dinner
A proposed B as chair
A is the same age as B
A opposed B for the job
A saw B at school
A listened to B speak
A framed a sketch of B""".splitlines()

# Fresh family, new direct and inverse descriptions, plausible but different action.
FRESH = """A arrested B|A took B into custody|B was detained by A under arrest|A questioned B
A applauded B|A gave B a round of applause|B received an ovation from A|A booed B
A owns a larger farm than B|A has more farmland than B|B has less farmland than A|A owns a more profitable farm than B
A loaned money to B|A advanced B a sum on credit|B obtained a loan from A|A donated money to B
A was born in the year before B|A is one birth year ahead of B|B was born the year after A|A was born in the same year as B
A awarded B a scholarship|A granted B a scholarship|B received a scholarship from A|A offered B an interview for a scholarship
A sat directly above B|A occupied the seat immediately over B|B was seated just below A|A sat directly behind B
A warned B about the storm|A alerted B to the approaching storm|B got a storm warning from A|A asked B about the storm
A is twice the age of B|A has lived twice as long as B|B is half as old as A|A is three times the age of B
A charged B for the repair|A billed B for fixing the damage|B got a repair invoice from A|A quoted B a price for the repair
A is the grandparent of B|A has B as a grandchild|B is a grandchild of A|A is the godparent of B
A forgave B|A pardoned B|B received forgiveness from A|A blamed B
A is upstream of B|A is closer to the river source than B|B is downstream from A|A is across the river from B
A asked B a question|A put a query to B|B received a question from A|A answered a question from B
A escorted B home|A saw B safely home|B was taken home by A|A visited B at home
A is a tenant of B|A rents accommodation from B|B is the landlord of A|A is a neighbor of B""".splitlines()


def prepare(data, out):
    out.mkdir(mode=0o700)
    for split in ("teach", "calibrate"):
        rows = read(data, split)
        for row in rows:
            if row["form"] != "other":
                continue
            c = row["case"]
            row["case"]["statement"] = render(
                NEAR[row["family"]],
                (c["first"], c["second"]),
                int(c["reference"].find(c["first"]) > c["reference"].find(c["second"])),
            )
        (out / (split + ".json")).write_text(json.dumps(rows, indent=2))
    rows = []
    for i, s in enumerate(FRESH):
        r, u, v, w = s.split("|")
        for j, (t, desc) in enumerate(
            zip(
                (u, v, w, "There is no truth to the statement that " + r),
                ("direct", "inverse", "other", "denied"),
            )
        ):
            names = NAMES[(i + j) % 6]
            for z in range(2):
                c = dict(
                    reference=render(r, names, i % 2),
                    statement=render(t, names, i % 2 ^ z),
                    first=names[0],
                    second=names[1],
                )
                rows.append(
                    dict(
                        case=c,
                        family=i,
                        form=desc,
                        label="other" if j >= 2 else ("same", "reversed")[z],
                    )
                )
    (out / "stress.json").write_text(json.dumps(rows, indent=2))


def experiment(data, root, m, key):
    t = clock()
    with SemanticEquivalence(m, backend="mlx") as r:
        init = clock() - t
        trained = []
        for name, source in [("original", data), ("near", root)]:
            x, lex, p, contract, costs = train(r, source)
            if name == "original" and _key(contract) != _key(
                load(root.parent / "runs" / (key + "-fit.json"))["contract"]
            ):
                raise ValueError("Primary replay failed")
            save(
                root / (key + "-" + name + ".json"),
                dict(contract=contract, costs=costs, setup=init),
            )
            trained.append((name, x, lex, p))
        for panel in ("stress", "fields"):
            rows = read(root, panel)
            for name, x, lex, p in trained:
                result = measure_panel(r, rows, x, lex, p)
                result["counts"] = {
                    a: count(rows, range(len(rows)), *v)
                    for a, v in result["margins"].items()
                }
                save(root / (key + "-" + name + "-" + panel + ".json"), result)
        print(key, "done", flush=True)


if __name__ == "__main__":
    a, b = map(Path, sys.argv[1:3])
    if len(sys.argv) == 3:
        prepare(a, b)
    else:
        for m, k in zip(sys.argv[3:], ("qwen", "smol"), strict=True):
            experiment(a, b, m, k)
