"""Prepare a blind reader directory from 7.4 controls. No labels or raw logs copied."""

import sys, json, shutil, hashlib
from pathlib import Path
from lesson import TERMS
from demo import render


def prepare(requests, prior, destination):
    load = lambda f: json.loads(f.read_text())
    d = Path(prior)
    dest = Path(destination)
    dest.mkdir(exist_ok=False)
    cards = []
    for i, item in enumerate(load(d / "digests.json")):
        prompts = load(d / f"prompts{i}.json")
        names = [t.split(" has ")[1].split(" chosen?")[0] for t in prompts[:16]]
        prev = [
            t
            for t in prompts[128:176]
            if "instead of the usual route" in t or " avoid " in t
        ]
        if len(prev) != 32 or len(set(names)) != 16:
            raise ValueError("Use the 7.4 shipping panel")
        if "skill" in item:
            src = d / f"skill{i}.safetensors"
            if hashlib.sha256(src.read_bytes()).hexdigest() != item["skill"]:
                raise ValueError("Unexpected skill file")
            shutil.copyfile(src, dest / src.name)
        cards.append(dict(names=names, digest=item.get("skill"), previous=prev))
    body = dict(
        messages=load(Path(requests)),
        terms=TERMS,
        forms=render("{}"),
        courses=cards,
        unrelated=load(d / "prompts0.json")[184:],
    )
    (dest / "inbox.json").write_text(json.dumps(body))


if __name__ == "__main__":
    prepare(*sys.argv[1:])
