"""Reproduce the 7.8 head pair and teach a separately checked recovery for a missing skill."""

import json, sys, time, tempfile, hashlib, shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scope78"))
from skills import (
    SKILLS,
    LABELS,
    PANELS,
    PROTECT,
    ANCHORS,
    TRAIN,
    CHECK,
    teach,
    enroll,
    assignments,
    READ,
)
from origami import EvidenceSkill, ScopeRouter

EXTRA = [
    "Standing {task} choice for {{}}. Answer home or store:",
    "Account holder {{}}. Usual {task} place:",
    "Where should {{}} have the {task}? Choose home or store:",
    "The {task} address type requested by {{}} is",
    "Default {task} location. Customer {{}} prefers the",
    "Look up the saved {task} preference for {{}}:",
]
ALT = [
    [
        "Which site did {} choose for " + k + "? Answer home or store:",
        "For {}, the usual " + k + " venue is",
    ]
    for k in SKILLS
]


def recover(m, c, i):
    names, truth = assignments(c)
    policy = {k: truth[k][i] for k in names}
    checks = {CHECK[i].format(k): v for k, v in policy.items()}
    with tempfile.TemporaryDirectory() as root:
        q = enroll(Path(root), SKILLS[i], policy)
        rows = TRAIN[i] + [s.format(task=SKILLS[i]) for s in EXTRA]

        def render(person):
            return [s.format(person) for s in rows]

        attempts = []
        for margin, ridge in [(11.0, 0.001), (13.0, 0.004), (9.0, 0.0003)]:
            m.rollback()
            gate = m.fit(
                q,
                render,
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


def read(path):
    return json.loads(path.read_text())


def fit(model, backend, folder, previous=None):
    folder.mkdir(exist_ok=False)
    start = time.perf_counter()
    rows = []
    with EvidenceSkill(model, backend=backend, labels=LABELS) as m:
        setup = time.perf_counter() - start
        from guard import lesson
        from lesson import TRAIN as TRAIN_SCOPE, DEV

        heads = []
        for j, data in enumerate([TRAIN_SCOPE, lesson()]):
            t = time.perf_counter()
            before = m.tokens
            r = ScopeRouter(m, relations=SKILLS)
            f = ["scope.safetensors", "contrast.safetensors"][j]
            if previous:
                src = previous / f
                d = (
                    read(previous / "fit.json")["digest"]
                    if not j
                    else read(previous / "followup.json")["training"]["digest"]
                )
                r.load(src, sha256=d)
                shutil.copyfile(src, folder / f)
                report = "approved 7.8"
            else:
                truth = data | DEV
                report = r.fit(
                    data, checks=DEV, verify=lambda q, w, y: truth[q][w] is y
                )
                if not report["retained"]:
                    raise RuntimeError(report)
                d = r.save(folder / f)
            heads.append(
                dict(
                    file=f,
                    digest=d,
                    gate=report,
                    tokens=m.tokens - before,
                    seconds=time.perf_counter() - t,
                )
            )
        for c in range(3):
            for i, name in enumerate(SKILLS):
                m.rollback()
                t = time.perf_counter()
                before = m.tokens
                old = None
                if previous and c < 2:
                    a = next(
                        r
                        for r in read(previous / "bank/skills.json")["assets"]
                        if r["cohort"] == c and r["name"] == name
                    )
                    attempts = a["attempts"]
                    if a.get("file"):
                        src = previous / "bank" / a["file"]
                        m.load(src, sha256=a["digest"])
                        shutil.copyfile(src, folder / a["file"])
                        old = [a["file"], a["digest"]]
                else:
                    attempts = teach(
                        m, c, i, [(10.0, 0.002), (12.0, 0.004), (9.0, 0.008)]
                    )
                    if m.receipt:
                        f = f"v{c}-{i}.safetensors"
                        old = [f, m.save(folder / f)]
                extra = []
                new = old
                if old is None:
                    extra = recover(m, c, i)
                    if m.receipt:
                        f = f"recovered{c}-{i}.safetensors"
                        new = [f, m.save(folder / f)]
                rows.append(
                    dict(
                        cohort=c,
                        name=name,
                        attempts=attempts,
                        extra=extra,
                        original=old,
                        approved=new,
                        seconds=time.perf_counter() - t,
                        tokens=m.tokens - before,
                    )
                )
                print(
                    backend,
                    c,
                    name,
                    "prior",
                    bool(old),
                    "ready",
                    bool(new),
                    extra[-1] if extra else "",
                    flush=True,
                )
        report = dict(
            reuse=bool(previous),
            assets=rows,
            setup=setup,
            heads=heads,
            seconds=time.perf_counter() - start,
            tokens=m.tokens,
            positions=m.positions,
        )
        (folder / "manifest.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    fit(*sys.argv[1:3], *map(Path, sys.argv[3:]))
