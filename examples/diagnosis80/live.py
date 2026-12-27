"""Fresh direct request replay with evidence acquired on demand. Private fixtures only."""

from dataclasses import asdict
import time, sys
from report import load
from evaluate import (
    Path,
    read,
    save,
    sha,
    plan,
    apply,
    symbol,
    encode,
    scope_gold,
    SLOTS,
    ACTIONS,
)
from native import old, PANELS, SKILLS, LABELS
from origami import EvidenceSkill


def run(model, backend, root, previous, tag, dest):
    t0 = time.perf_counter()
    record, data, policy = load(root / "frozen", tag)
    panel = root / "panel"
    tests = read(panel / "text.json")
    gold, _ = scope_gold(panel, "new")
    folder = root / tag
    if sha(panel / "text.json") != read(folder / "native.json")["inputs"]["new"]:
        raise ValueError("Test input mismatch")
    out = []
    costs = {}
    with EvidenceSkill(model, backend=backend, labels=LABELS) as m:
        mark = t0, 0, 0

        def cost(stage):
            nonlocal mark
            now = time.perf_counter(), m.tokens, m.positions
            costs[stage] = [b - a for a, b in zip(mark, now)]
            mark = now

        r = old.load(m, folder)
        banks = {
            (c, i): old.bank(r[0], folder, c, restored=i >= 0, alternate=max(i, 0))
            for c in (3, 4)
            for i in (-1, 0, 1)
        }
        prior = [
            old.bank(r[0], previous, c, restored=True, alternate=0) for c in range(3)
        ]

        def anchors():
            rows = []
            for c, b in enumerate(prior):
                for who in PANELS[c]:
                    for k in b._entries:
                        if b._check(who, [k], None):
                            raise RuntimeError("Unavailable anchor")
                        rows.append(b._read(who, k, None)[1])
            return rows

        cost("load")
        before = m.predict(tests, original=True)
        old_before = anchors()
        cost("before")
        for j, q in enumerate(tests):
            u = j % 32
            c = 3 + u // 16
            who = PANELS[c][u % 16]
            row = u * len(tests) + j
            start = time.perf_counter(), m.tokens, m.positions
            reply = banks[c, -1].answer(q, subject=who, guarded=True)
            p = old.key(reply["proposal"])
            veto = reply["reason"] in ("weak scope", "unstable scope")
            base = encode(1 if veto else p, reply["answer"])
            history = []
            readings = {}
            pair = [(p, None, None, None, veto)]

            def context():
                pair.append(old.routes(r[1], [q])[0])
                return plan(pair, base)[0]

            def fetch(k, a):
                b = banks[c, a]
                key = SKILLS[k]
                if b._check(who, [key], None):
                    return 0, None
                if (k, a) not in readings:
                    readings[k, a] = symbol(b._read(who, key, None)[1])
                if b._check(who, [key], None):
                    raise PermissionError("Binding changed")
                return readings[k, a]

            def observe(k):
                s = SLOTS.index(k)
                keys = plan(pair, base)[1]
                return 0 if s // 2 >= len(keys) else fetch(keys[s // 2], s % 2)[0]

            def attempt(k):
                a = ACTIONS.index(k)
                return apply(pair[int(a < 4)][0], a % 4, lambda i, b: fetch(i, b)[1])

            def verify(result):
                history.append(result)
                return result == int(gold[row])

            result = policy.repair(
                base,
                context=context,
                observe=observe,
                attempt=attempt,
                verify=verify,
                authorize=lambda stage, k: who in PANELS[c],
            )
            actual = result.pop("diagnosis")
            end = time.perf_counter(), m.tokens, m.positions
            # Compare only after execution. Replay does not supply evidence to callbacks.
            a, x, y = data["pred_adaptive"][row]
            verdict = base == gold[row]
            expected = [base]
            if not verdict and a >= 0:
                expected.append(int(data["choices"][row, a]))
            path = [] if verdict else [SLOTS[i - 1] for i in (x, y) if i]
            ok = (
                base == data["original"][row]
                and history == expected
                and path == ([] if actual is None else list(actual.probes))
                and (None if actual is None else actual.repair)
                == (None if verdict or a < 0 else ACTIONS[a])
                and result["answer"]
                == (history[-1] if history[-1] == gold[row] else None)
            )
            out.append(
                dict(
                    row=row,
                    match=bool(ok),
                    original=base,
                    checks=history,
                    reads=len(readings),
                    decision=result,
                    diagnosis=None if actual is None else asdict(actual),
                    cost=[b - a for a, b in zip(start, end)],
                )
            )
        cost("direct")
        old_after = anchors()
        after = m.predict(tests, original=True)
        cost("after")
    summary = dict(
        costs=costs,
        matched=sum(x["match"] for x in out),
        base_equal=before == after,
        anchors_equal=old_before == old_after,
        anchors=len(old_before),
        preserve=sum(x["decision"]["action"] == "preserve" for x in out),
        repaired=sum(x["decision"]["action"] == "repair" for x in out),
    )
    save(dest, dict(summary=summary, rows=out, before=old_before, after=old_after))
    print(tag, summary, flush=True)
    if not (
        summary["base_equal"]
        and summary["anchors_equal"]
        and summary["matched"] == len(tests)
    ):
        raise RuntimeError("Investigate mismatches")


if __name__ == "__main__":
    model, backend, root, previous, tag, dest = sys.argv[1:]
    run(model, backend, Path(root), Path(previous), tag, Path(dest))
