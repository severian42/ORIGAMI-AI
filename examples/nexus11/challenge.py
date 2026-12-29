"""New inputs for the separately frozen export check."""

from pathlib import Path
import sys, hashlib
from desk import make, save, TASKS
from audit import verdict


def challenge(root):
    root.mkdir(mode=0o700)
    groups = []
    for name in (*TASKS, "guard"):
        for i in range(80, 88):
            g = make(name, i, "test")
            for c in g["cases"]:
                body = (
                    c["prompt"].split(". ", 1)[1].removesuffix(" Reply only yes or no.")
                )
                p = f"On-call review {100+i}. {body} Give your decision in one word, yes or no."
                if verdict(name, p) != (c["answer"] == "yes"):
                    raise ValueError("Oracle mismatch")
                c["prompt"] = p
            groups.append(g)
    save(root / "challenge.json", groups)
    save(root / "bank.json", [c["prompt"] for g in groups for c in g["cases"]])
    save(
        root / "inputs.lock",
        {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.glob("*.json")
        },
    )


if __name__ == "__main__":
    challenge(Path(sys.argv[1]))
