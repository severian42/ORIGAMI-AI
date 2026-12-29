"""A model-backed audit of a restocking rule, with SQLite as the teacher."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
from origami.api import Nexus


def main(path, folder, backend):
    folder.mkdir(mode=0o700)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE TABLE inventory (sku INTEGER PRIMARY KEY, remaining INTEGER, threshold INTEGER)"
        )
        prompts = {}

        def variant(i, side):
            sku = 100 + i * 2 + side
            limit = 5 + i % 7
            qty = limit + side - 1
            db.execute("INSERT INTO inventory VALUES(?,?,?)", (sku, qty, limit))
            prompt = f"SKU {sku} has {qty} in stock. Reorder only below {limit}. Should we reorder? Reply yes or no."
            prompts[prompt] = sku
            return prompt

        def verify(p, a):
            val = db.execute(
                "SELECT remaining < threshold FROM inventory WHERE sku=?", (prompts[p],)
            ).fetchone()[0]
            return a == ("yes" if val else "no")

        pairs = [(variant(i, 0), variant(i, 1)) for i in range(20)]
        events = [dict(group=str(i), skill="inventory") for i in range(16)]
        with Nexus.local(
            path, verify=verify, version="sqlite-1", folder=folder, backend=backend
        ) as n:
            receipt = n.investigate(events, contrast=lambda e: pairs[int(e["group"])])
            print(receipt["decision"], receipt["reason"])
            journal = n.save(folder / "private.json")
            print("Keep this journal digest separately", journal)
            print("Independent checks on four unseen pairs")
            for pair in pairs[16:]:
                print([verify(p, n.decide(p).answer) for p in pair])
            print(n.read.stats())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--backend", choices=("mlx", "hf", "auto"), default="auto")
    a = p.parse_args()
    main(a.model, a.folder, a.backend)
