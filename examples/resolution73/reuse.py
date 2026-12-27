"""Teach only from reviewed diagonal cases, then change the partner without new evidence."""

from pathlib import Path
import numpy as np
import json, time, sys
from origami import LatentComposer
from origami.evolve.operator71 import _route
from origami.evolve.resolve73 import _replay, _rebuild
from study import rows, build, case, layout, TAGS, NAMES, read
from recount import sample, result


def replay(m, root, be, model, tag):
    start = time.monotonic()
    bundle = build(root, be, model, tag)
    priors, _, words, _ = case("new", bundle)
    pack, state = bundle[4:6]
    _, y, q, accepted, attempts, _ = sample(root, be, model, tag, "new")
    i, j, _ = rows("new")
    teach = np.flatnonzero(i == j)
    test = np.flatnonzero(i != j)
    assert all(
        y[0, a] != y[0, b]
        for a in teach
        for b in test
        if words[a][0] == words[b][0] or words[a][1] == words[b][1]
    )
    record = []
    for row, layout_row in enumerate(layout(tag)):
        facts = {}
        for a in teach:
            # The caller's independent adjudication approves only the diagonal queries.
            if not accepted[row, a]:
                continue
            probe = q["active"][a]
            slot = probe["slot"]
            facts[min(slot, 2), words[a][slot], probe["index"]] = probe["answer"]
        ordered = [[*k, v] for k, v in facts.items()]
        reads = {}
        reuse = []
        for reverse in (False, True):
            p = [v[test].copy() for v in priors["mix"]]
            for n, a in enumerate(test):
                found = [
                    (slot, index, bool(reply) ^ reverse)
                    for slot, text in enumerate(words[a])
                    for (role, subject, index), reply in facts.items()
                    if role == min(slot, 2) and subject == text
                ]
                if not reverse:
                    reuse.append(len(found))
                if found:
                    try:
                        _replay(pack, [v[n] for v in p], found)
                    except ValueError:
                        if not reverse:
                            raise
                        for f, v in zip(p, priors["mix"]):
                            f[n] = v[a]
            query, keys = _rebuild(state, pack, p)
            reads["reversed" if reverse else "memory"] = [
                _route(m, NAMES, query[n : n + 32], keys[n : n + 32, layout_row])[0]
                for n in range(0, len(test), 32)
            ]
        record.append(
            dict(
                facts=ordered,
                reviewed=int(attempts[row, teach].sum()),
                reused=reuse,
                reads=reads,
            )
        )
    return dict(records=record, seconds=time.monotonic() - start)


def run(root, be, model, path):
    with LatentComposer(path, backend=be) as m:
        m.calibrate()
        for tag in TAGS:
            data = replay(m, root, be, model, tag)
            with (root / be / model / tag / "reuse.json").open("x") as f:
                json.dump(data, f, allow_nan=False)
            print(be, model, tag, len(data["records"][0]["facts"]), flush=True)


if __name__ == "__main__":
    root, be, q, s = sys.argv[1:]
    if be == "mlx":
        import mlx.core as mx

        mx.set_cache_limit(256 * 1024**2)
    for name, path in zip(("qwen", "smol"), (q, s)):
        run(Path(root), be, name, path)
