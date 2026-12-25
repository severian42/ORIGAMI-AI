"""Build a shared role vocabulary without using benchmark answers as features."""

from pathlib import Path
import argparse, collections, hashlib, json, random, re, sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "curriculum"))
from prepare import NAMES, LETTER, pinned, write, digest, read

VOCAB = "southwest south southeast west center east northwest north northeast".split()


def orient(s):
    keys = list(dict.fromkeys(LETTER.findall(s)))
    if len(keys) != 2:
        return None
    return (keys[0], keys[1], LETTER.sub(lambda m: "A" if m[0] == keys[0] else "B", s))


def prompts(s):
    if isinstance(s, list):

        def render(p):
            return "Steps: " + " ".join(VOCAB[i] for i in p) + "\nNet direction:"

        return [render(s), render([8 - i for i in s])]
    reverse = LETTER.sub(lambda m: "B" if m[0] == "A" else "A", s)
    return [f"{x}\nDirection of A from B:" for x in (s, reverse)]


def build(raw, root, download=False):
    root.mkdir(exist_ok=False, parents=True)
    bank = collections.defaultdict(set)
    malformed = 0
    for line in pinned(raw, "train", download).open():
        r = json.loads(line)
        if len(r["story"]) != 1:
            continue
        obj = orient(r["story"][0])
        a, b = LETTER.findall(r["question"])
        if not obj or {a, b} != set(obj[:2]):
            malformed += 1
            continue
        u, v, s = obj
        y = NAMES.index(r["label"])
        bank[s].add(y if a == u else 8 - y)
    # Expose only the strings needed for a label-free encoding pass.
    vocab = sorted(bank)
    write(root / "text.json", vocab)
    groups = collections.defaultdict(list)
    conflict = []
    for i, x in enumerate(vocab):
        if len(bank[x]) != 1:
            conflict.append(i)
            continue
        y = next(iter(bank[x]))
        groups[min(y, 8 - y)].append([i, y])
    split = collections.defaultdict(list)
    rng = random.Random(3401)
    for k, rows in sorted(groups.items()):
        rng.shuffle(rows)
        for key, part in [
            ("test", rows[:10]),
            ("dev", rows[10:18]),
            ("train", rows[18:]),
        ]:
            split[key].extend(part)
    for name, rows in split.items():
        rng.shuffle(rows)
        write(root / (name + ".json"), rows)
    write(
        root / "manifest.json",
        dict(
            files={p.stem: digest(p) for p in sorted(root.glob("*.json"))},
            ambiguous=conflict,
            malformed=malformed,
        ),
    )
    print({k: len(v) for k, v in split.items()}, malformed, conflict)


def fetch(root, key):
    p = root / (key + ".json")
    if digest(p) != read(root / "manifest.json")["files"][key]:
        raise ValueError("Changed panel")
    return read(p)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    build(a.raw, a.out, a.download)
