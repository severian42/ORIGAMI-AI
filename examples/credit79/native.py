"""Blinded measurement on a frozen decoder. Factor repeated requests only in this offline study."""

import sys, json, time, hashlib
from pathlib import Path
from fit import SKILLS, LABELS, PANELS, READ, ALT, read
from origami import EvidenceSkill, ScopeRouter, ScopeBank
from origami.evolve.scope78 import _focus, _choices


def key(d):
    return [(p.action, p.relations) for p in _choices(SKILLS)].index(
        (d.action, d.relations)
    )


def load(m, folder):
    routers = []
    for h in read(folder / "manifest.json")["heads"]:
        r = ScopeRouter(m, relations=SKILLS)
        r.load(folder / h["file"], sha256=h["digest"])
        routers.append(r)
    return routers


def bank(r, folder, c, *, restored, alternate, missing=-1):
    b = ScopeBank(r, authorize=lambda who, k, v: who in PANELS[c])
    for a in read(folder / "manifest.json")["assets"]:
        if a["cohort"] != c:
            continue
        i = SKILLS.index(a["name"])
        if i == missing and not restored:
            continue
        asset = a["approved" if restored else "original"]
        if not asset:
            continue
        f, h = asset
        tpl = (ALT if alternate else READ)[i]
        b.attach(
            a["name"],
            folder / f,
            sha256=h,
            render=lambda who, tpl=tpl: [x.format(who) for x in tpl],
        )
    return b


def routes(r, texts):
    # Same singleton path as ScopeBank including its optional last-clause veto.
    out = []
    for q in texts:
        p = r.plan([q])[0]
        tail = _focus(q)
        other = p
        if tail != q.rstrip("?").strip():
            other = r.plan([tail + ("?" if q.rstrip().endswith("?") else "")])[0]
        veto = key(p) >= 2 and (
            p.margin < 0.2 or key(other) != key(p) or other.margin < 0.2
        )
        out.append([key(p), p.margin, key(other), other.margin, veto])
    return out


def collect(model, backend, folder, panel):
    t = time.perf_counter()
    costs = {}
    with EvidenceSkill(model, backend=backend, labels=LABELS) as m:
        last = t, 0, 0

        def tick(name):
            nonlocal last
            z = time.perf_counter(), m.tokens, m.positions
            costs[name] = [a - b for a, b in zip(z, last)]
            last = z

        rs = load(m, folder)
        tick("load")
        texts = {s: read(panel / f"{s}-text.json") for s in ["learn", "check", "test"]}
        qs = sum(texts.values(), [])
        assert len(
            {tuple(m._net.tok.encode(q, add_special_tokens=False)) for q in qs}
        ) == len(qs)
        before = m.predict(texts["test"], original=True)
        tick("base")
        probes = {}
        for c in range(3):
            for d in [0, 1]:
                b = bank(rs[0], folder, c, restored=True, alternate=d)
                for who in PANELS[c]:
                    probes.setdefault(who, []).append(
                        {k: b._read(who, k, None)[1] for k in b._entries}
                    )
        tick("probes")
        branches = {}
        for split, v in texts.items():
            branches[split] = []
            for i, r in enumerate(rs):
                branches[split].append(routes(r, v))
                tick(split + str(i))
        after = m.predict(texts["test"], original=True)
        tick("after")
        if before != after:
            raise RuntimeError("Native output drift")
    with (folder / "native.json").open("x") as f:
        json.dump(
            dict(
                costs=costs,
                base=before,
                after=after,
                probes=probes,
                branches=branches,
                inputs={
                    s: hashlib.sha256(
                        (panel / f"{s}-text.json").read_bytes()
                    ).hexdigest()
                    for s in texts
                },
            ),
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    collect(*sys.argv[1:3], *map(Path, sys.argv[3:]))
