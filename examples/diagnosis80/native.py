"""Real native probe measurement. Never read a held-out request label here."""

import sys, json, hashlib, time, shutil, importlib.util
from pathlib import Path
from panel import ROSTERS
from origami import EvidenceSkill, ScopeBank

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "credit79"))
from fit import teach, recover, SKILLS, LABELS, PANELS, READ, ALT, read

if len(PANELS) == 3:
    PANELS.extend(ROSTERS)
if len({k for roster in PANELS for k in roster}) != 80:
    raise ValueError("Account overlap")
spec = importlib.util.spec_from_file_location(
    "credit_native", Path(__file__).resolve().parents[1] / "credit79/native.py"
)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def measure(model, backend, parent, panel, folder):
    folder.mkdir(exist_ok=False)
    t0 = time.perf_counter()
    costs = {}
    text = read(panel / "text.json")
    with EvidenceSkill(str(model), backend=backend, labels=LABELS) as m:
        last = t0, 0, 0

        def mark(name):
            nonlocal last
            now = time.perf_counter(), m.tokens, m.positions
            costs[name] = [b - a for a, b in zip(last, now)]
            last = now

        heads = read(parent / "manifest.json")["heads"]
        routers = old.load(m, parent)
        for row in heads:
            shutil.copyfile(parent / row["file"], folder / row["file"])
        mark("setup")
        before = m.predict(text, original=True)
        mark("before")
        assets = []
        for c in (3, 4):
            for i, name in enumerate(SKILLS):
                m.rollback()
                attempts = teach(m, c, i, [(10.0, 0.002), (12.0, 0.004), (9.0, 0.008)])
                approved = original = None
                if m.receipt:
                    f = f"skill{c}-{i}.safetensors"
                    approved = original = [f, m.save(folder / f)]
                else:
                    attempts.extend(recover(m, c, i))
                    if m.receipt:
                        f = f"new{c}-{i}.safetensors"
                        approved = [f, m.save(folder / f)]
                assets.append(
                    dict(
                        cohort=c,
                        name=name,
                        attempts=attempts,
                        original=original,
                        approved=approved,
                    )
                )
                print(folder.name, c, name, len(attempts), bool(approved), flush=True)
        m.rollback()
        mark("training")
        (folder / "manifest.json").write_text(
            json.dumps(dict(heads=heads, assets=assets), indent=2)
        )
        probes = {}
        for c in (3, 4):
            for alt in (0, 1):
                b = old.bank(routers[0], folder, c, restored=True, alternate=alt)
                for who in PANELS[c]:
                    probes.setdefault(who, []).append(
                        {k: b._read(who, k, None)[1] for k in b._entries}
                    )
        mark("probes")
        plans = [old.routes(r, text) for r in routers]
        mark("selectors")
        after = m.predict(text, original=True)
        mark("after")
        if before != after:
            raise RuntimeError("Restoration failed")
        data = dict(
            probes=probes,
            branches={"new": plans},
            base=before,
            after=after,
            inputs={"new": sha(panel / "text.json")},
            costs=costs,
        )
        with (folder / "native.json").open("x") as f:
            json.dump(data, f, allow_nan=False)


if __name__ == "__main__":
    measure(*sys.argv[1:3], *map(Path, sys.argv[3:]))
