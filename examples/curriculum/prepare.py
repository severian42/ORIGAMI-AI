"""Prepare composition splits from pinned StepGame primitives and a separate public panel."""

from dataclasses import dataclass
from itertools import combinations_with_replacement
from pathlib import Path
import argparse, collections, hashlib, json, random, re, string

REV = "6d859381dfd518cae3f073b268aaa323bf4dcf04"
PINS = {
    "train": "774b73385c1a6995e121e87f16be790355555c4c18c01eb42464e28c6ea3482c",
    "valid": "90c7efa0de6bd2a03c9813beaf94e910be803da0e1f08e38557c21b1ad49b5a9",
    "test": "8fd1a61d36257322752f39e412d7aff1a187a555a30414a10c1bae66acd112bc",
}
NAMES = (
    "lower-left",
    "below",
    "lower-right",
    "left",
    "overlap",
    "right",
    "upper-left",
    "above",
    "upper-right",
)
V = {str(i + 1): (i % 3 - 1, i // 3 - 1) for i in range(9)}
D = [x for x in V if x != "5"]
LETTER = re.compile(r"\b[A-Z]\b")
KEYPAD = "Answer only with a number on this keypad. 7=upper-left, 8=above, 9=upper-right, 4=left, 5=overlap, 6=right, 1=lower-left, 2=below, 3=lower-right. Each relationship is one grid step."


def compose(code):
    x, y = (sum(z) for z in zip(*(V[d] for d in code)))
    return str(5 + (x > 0) - (x < 0) + 3 * ((y > 0) - (y < 0)))


def split():
    # Allocate disjoint unordered pairs. Every first step supports a counterfactual second step.
    rng = random.Random(3318)
    for _ in range(20000):
        perm = rng.sample(D, len(D))
        edge = lambda i, j: "".join(sorted([perm[i], perm[(i + j) % 8]]))
        dev = {edge(i, 1) for i in range(8)}
        test = {edge(i, 3) for i in range(8)}
        train = {a + b for a, b in combinations_with_replacement(D, 2)} - dev - test
        parts = [train, dev, test]
        if len(set(map(compose, train))) < 9:
            continue
        if all(
            len({compose(p) for p in g if a in p}) == 2 for a in D for g in (dev, test)
        ):
            return [sorted(g) for g in parts]
    raise ValueError("No admissible split")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)


def read(path):
    return json.loads(path.read_bytes())


def pinned(raw, name, download):
    path = raw / (name + ".jsonl")
    if not path.exists() and download:
        from huggingface_hub import hf_hub_download

        f = hf_hub_download(
            "michaelszx/StepGame",
            path.name,
            repo_type="dataset",
            revision=REV,
            token=False,
        )
        if digest(Path(f)) != PINS[name]:
            raise ValueError("Changed download")
        raw.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            stream.write(Path(f).read_bytes())
    if digest(path) != PINS[name]:
        raise ValueError("Different StepGame revision")
    return path


def prepare(raw, out, download=False):
    out.mkdir(parents=True, exist_ok=False)
    rand = random.Random(3345)
    pools = collections.defaultdict(list)
    for i, line in enumerate(pinned(raw, "train", download).open()):
        r = json.loads(line)
        if int(r["k_hop"]) != 1 or len(r["story"]) != 1:
            continue
        a, b = LETTER.findall(r["question"])
        text = r["story"][0]
        if set(LETTER.findall(text)) != {a, b} or a == b:
            continue
        pools[str(NAMES.index(r["label"]) + 1)].append((i, text, a, b))
    for bank in pools.values():
        rand.shuffle(bank)
    seen = set()

    def block(group, n, depth):
        result = []
        neighbors = {
            d: sorted(other for other in D if "".join(sorted([other, d])) in group)
            for d in D
        }
        starts = []

        def statement(d, s, t):
            i, text, a, b = pools[d].pop()
            return i, LETTER.sub(lambda m: s if m[0] == a else t, text)

        while len(result) < n:
            if not starts:
                starts = rand.sample(D, len(D))
            d = starts.pop()
            names = rand.sample(string.ascii_uppercase, depth + 1)
            codes = [d] if depth > 1 else []
            if depth == 3:
                possible = [
                    x
                    for x in neighbors[d]
                    if len({compose(d + x + y) for y in neighbors[x]}) >= 2
                ]
                if not possible:
                    continue
                codes.append(rand.choice(possible))
            options = D if not codes else neighbors[codes[-1]]
            valid = [
                (x, y)
                for x, y in combinations_with_replacement(options, 2)
                if compose(codes + [x]) != compose(codes + [y])
            ]
            if not valid:
                continue
            u, v = rand.choice(valid)
            stem = [statement(c, names[i], names[i + 1]) for i, c in enumerate(codes)]
            ix = rand.sample(range(depth), depth)
            items = []
            for end in (u, v):
                path = stem + [statement(end, names[-2], names[-1])]
                q = f"What is the relation of the agent {names[0]} to the agent {names[-1]}?"
                text = " ".join(path[j][1] for j in ix) + "\n" + q
                items.append(
                    dict(
                        text=text,
                        answer=compose(codes + [end]),
                        path="".join(codes + [end]),
                        ids=[i for i, t in path],
                        entities="".join(names),
                        order=ix,
                        stage=depth,
                        pair=f"{depth}.{len(result)//2}",
                    )
                )
            if any(row["text"] in seen for row in items):
                continue
            seen.update(row["text"] for row in items)
            result += items
        return result

    train, dev, test = split()
    data = {
        "train": block(train, 128, 1) + block(train, 128, 2),
        "dev": block(dev, 96, 2),
        "held": block(test, 160, 2),
        "long": block(test, 160, 3),
        "single": block(test, 80, 1),
    }
    # External check is independent of the composition construction. Keep noise and published answers.
    buckets = collections.defaultdict(list)
    for i, line in enumerate(pinned(raw, "test", download).open()):
        r = json.loads(line)
        k = int(r["k_hop"])
        if k in (1, 2, 3):
            buckets[k].append((i, r))
    for k in (1, 2, 3):
        panel = []
        for i, r in rand.sample(buckets[k], len(buckets[k])):
            text = " ".join(r["story"]) + "\n" + r["question"]
            if text in seen:
                continue
            seen.add(text)
            panel.append(dict(text=text, answer=str(NAMES.index(r["label"]) + 1), id=i))
            if len(panel) == 100:
                break
        if len(panel) != 100:
            raise ValueError("Missing public cases")
        data["public" + str(k)] = panel
    manifest = {}
    for name, rows in data.items():
        p = out / (name + ".json")
        write(p, rows)
        manifest[name] = digest(p)
        print(name, len(rows))
    write(out / "manifest.json", manifest)


def load(root, name):
    p = root / (name + ".json")
    if digest(p) != read(root / "manifest.json")[name]:
        raise ValueError("Changed cases")
    return read(p)


def prompt(text, arch):
    return (
        ("<|begin_of_text|>" if arch == "s3" else "")
        + "<|im_start|>system\n"
        + KEYPAD
        + "<|im_end|>\n<|im_start|>user\n"
        + text
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    prepare(a.raw, a.out, a.download)
