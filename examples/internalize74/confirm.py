"""Two locked courses for testing the scoped readout on new names."""

from pathlib import Path
import json, sys
from demo import collect, learn
from course import PANELS, PILOT, EXTRA, LABELS, CHECK
from origami import EvidenceSkill

FRESH = [
    "Ryan Samuel Scott Tom Roy Jason Colin Ian Holly Jennifer Janet Molly Angela Rebecca Joan Megan".split(),
    "Ben Alex Luke Nick Frank Bill Alan Tim Emma Nina Paula Nicole Isabel Elaine Barbara Carol".split(),
]


def prepare(model, backend, dest):
    root = Path(dest)
    directory = root / "room"
    directory.mkdir(parents=True, exist_ok=False)
    names = sum([*FRESH, *PANELS, PILOT, EXTRA], [])
    assert len(set(names)) == len(names)
    configs = []
    audit = []
    runs = collect(model, backend, [(panel, 7800 + j) for j, panel in enumerate(FRESH)])
    with EvidenceSkill(model, labels=LABELS, backend=backend) as m:
        for i, (q, checks, record) in enumerate(runs):
            m.rollback()
            result = learn(m, q, checks)
            digest = (
                m.save(directory / f"skill{i}.safetensors")
                if result["retained"]
                else None
            )
            configs.append(dict(customers=FRESH[i], receipt=m.receipt, digest=digest))
            audit.append(
                dict(
                    report=record,
                    validation=result,
                    expected=[checks[CHECK.format(k)] for k in FRESH[i]],
                )
            )
    (directory / "manifest.json").write_text(json.dumps(configs))
    (root / "audit.json").write_text(json.dumps(audit))


if __name__ == "__main__":
    prepare(*sys.argv[1:])
