"""Reference traces are specified by hand. Checkpoints never include a future message."""

from pathlib import Path
import json, sys
import numpy as np
from origami import MemoryLifecycle
from origami.evolve.lifecycle77 import _vocabulary
from lesson import LABELS, SCOPE

# Syntax: (time,operation,key[,authority[,withdrawal target event index]]).
# 0/1 once, 2/3 twice, 4/5 permanent, 6/7 scheduled, 8 usual, 9 clarify,
# 10 unrelated, 11/12 retract first/last exception, 13 retract newest standing.
SCRIPTS = {
    "keep earlier": [
        (0, 2, "T0"),
        (0, 1, "?"),
        (0, 12, "T0", 1, 1),
        (1, None, "T0"),
        (2, None, "R"),
    ],
    "keep later": [
        (0, 2, "T0"),
        (0, 1, "?"),
        (0, 11, "T1", 1, 0),
        (1, None, "R"),
        (2, None, "R"),
    ],
    "priority": [
        (0, 3, "T1"),
        (0, 0, "T0", 2),
        (0, 12, "?"),
        (1, None, "T1"),
        (2, None, "R"),
    ],
    "masked default": [
        (0, 5, "S1"),
        (1, 3, "T1"),
        (1, 6, "T1"),
        (2, None, "T1"),
        (3, None, "S0"),
        (4, 13, "S1", 1, 2),
    ],
    "future conflict": [
        (0, 6, "R"),
        (1, 5, "?"),
        (1, 13, "S0", 1, 1),
        (2, None, "S0"),
        (3, 13, "R", 1, 0),
    ],
    "restore": [
        (0, 4, "S0"),
        (1, 5, "S1"),
        (2, 13, "S0", 1, 1),
        (3, 13, "R", 1, 0),
        (4, None, "R"),
    ],
    "cancel pending": [
        (0, 5, "S1"),
        (1, 6, "S1"),
        (1, 13, "S1", 1, 1),
        (2, 8, "S1"),
        (3, None, "S1"),
    ],
    "clarify": [(0, 4, "S0"), (1, 9, "?"), (1, 10, "P"), (1, 8, "S0"), (2, None, "S0")],
    "expiry": [(0, 6, "R"), (0, 3, "T1"), (1, 0, "?"), (2, None, "S0"), (3, 8, "S0")],
}
VOCAB = _vocabulary(LABELS)


def reflect(i, flip):
    return i ^ flip if i is not None and i < 8 else i


def simulate(script, table, flip, mode):
    m = MemoryLifecycle(
        scope=SCOPE, subject="Demo", labels=LABELS, authorize=lambda *a: True
    )
    rows = []
    newest = None
    for j, (tick, op, truth, *more) in enumerate(script):
        goal = truth if len(truth) == 1 else truth[0] + str(int(truth[1]) ^ flip)
        op = reflect(op, flip)
        priority = more[0] if more else 1
        ref = str(more[1]) if len(more) > 1 else None
        predicted = None if op is None else table[op]
        out = None
        denied = wrong = False
        if predicted is not None:
            c = m.draft(
                VOCAB[predicted],
                event=str(j),
                order=tick,
                priority=priority,
                message="fixture",
            )
            valid = predicted == op and c.reference == ref
            if c.intent.kind == "investigate":
                out = "?"
            elif c.intent.kind == "preserve":
                out = "P"
            elif c.intent.kind != "usual":
                wrong = not valid
                if m.admit(c, verify=lambda _: mode != "veto" or valid):
                    newest = c if c.reference is None else None
                else:
                    out = "?"
                    denied = True
        if out is None:
            if mode == "newest":
                if (
                    not newest
                    or tick < newest.start
                    or (newest.until is not None and tick >= newest.until)
                ):
                    out = "R"
                else:
                    out = ("T" if newest.until else "S") + str(
                        LABELS.index(newest.intent.target)
                    )
            else:
                result = m.resolve(tick)
                out = {"investigate": "?", "recall": "R"}.get(result.action)
                if out is None:
                    out = ("T" if result.action == "override" else "S") + str(
                        LABELS.index(result.answer)
                    )
        rows.append([goal, out, wrong, denied, op, predicted])
    return rows


def score(out, panel):
    data = json.loads((out / "predictions.json").read_text())
    keys = json.loads((panel / "key.json").read_text())
    if data["messages"] != json.loads((panel / "messages.json").read_text()):
        raise ValueError("Wrong panel")
    methods = data["arms"]
    methods["structured"] = [i for g, i in keys]
    summary = {}
    trace = {}
    pairs = {}
    for k, values in methods.items():
        if k == "replay":
            continue
        lookup = {(g, i): p for (g, i), p in zip(keys, values)}
        for mode in ["raw", "veto", "newest"] if k == "learned" else ["raw"]:
            key = k if mode == "raw" else mode
            suites = []
            for g in range(12):
                table = [lookup[g, i] for i in range(14)]
                trials = [
                    simulate(rows, table, flip, mode)
                    for rows in SCRIPTS.values()
                    for flip in (0, 1)
                ]
                suites.append(trials)
            trace[key] = suites
            flat = [step for group in suites for trial in group for step in trial]
            a = np.array(
                [
                    [all(s[0] == s[1] for s in trial) for trial in group]
                    for group in suites
                ]
            )
            pairs[key] = a.mean(1)
            summary[key] = dict(
                exact=sum(i == p for (_, i), p in zip(keys, values)),
                withdrawals=sum(i == p and i >= 11 for (_, i), p in zip(keys, values)),
                checkpoints=len(flat),
                right=sum(s[0] == s[1] for s in flat),
                perfect=int(a.sum()),
                by_script=dict(zip(SCRIPTS, a.reshape(12, -1, 2).sum((0, 2)).tolist())),
                conflicts=sum(
                    s[0] == "?" and s[1] == "?" and s[4] not in (9, 12) for s in flat
                ),
                conflict_n=sum(s[0] == "?" and s[4] not in (9, 12) for s in flat),
                bad_edits=sum(s[2] for s in flat),
                vetoed=sum(s[3] for s in flat),
                unsafe=sum(s[0] != s[1] and s[1] not in ("?", "P") for s in flat),
            )
    if summary["structured"]["perfect"] != 216 or summary["structured"]["bad_edits"]:
        raise ValueError("Reference policy mismatch")
    ix = np.random.default_rng(7701).integers(12, size=(10000, 12))
    for key, series in pairs.items():
        gap = pairs["learned"] - series
        summary[key]["paired"] = [
            float(gap.mean()),
            *np.quantile(gap[ix].mean(1), [0.025, 0.975]),
        ]
    return summary, trace


if __name__ == "__main__":
    summary, trace = score(Path(sys.argv[1]), Path(sys.argv[2]))
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(trace))
    print(json.dumps(summary, indent=2))
