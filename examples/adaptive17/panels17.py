"""Local-only benchmark transformations. The model receives plain prompts."""

import argparse, json, random, re, sys
from collections import defaultdict, Counter
from pathlib import Path
from types import SimpleNamespace
from tokenizers import Tokenizer
import pyarrow.parquet as pq
from origami.evolve.nexus import _atomic, _read, _file, digest
from origami.evolve.intrinsic_verify import _core, _views, _observation_key
from origami.evolve.receiver_verify import _within
from origami.evolve.correction import _SUFFIX, _indices, parse_record


def draws(args):
    rng = random.Random(17087)
    files = {}
    tokens = [Tokenizer.from_file(str(v / "tokenizer.json")) for v in args.models]

    def load(path):
        files[path.name] = _file(path)
        if path.suffix == ".json":
            return json.loads(path.read_bytes())
        return pq.read_table(path).to_pylist()

    def ready(p):
        plan = _views(p)
        if not plan:
            return False
        core = _core(p)
        for t in tokens:
            n = SimpleNamespace(
                encode=lambda x: t.encode(x, add_special_tokens=False).ids
            )
            if not _within(n, plan) or core and not _within(n, _views(core)):
                return False
            _indices(parse_record(p)[1], t.encode(p, add_special_tokens=False).offsets)
        return True

    rows = []
    counts = Counter()
    used = set()

    def add(task, idx, a, b, q, correct, *, position=False):
        opts = [("A", "B"), ("B", "A")]
        layouts = [(c, s) for c in opts for s in (0, 1)]
        if args.phase == "extra":
            layouts = rng.sample(layouts, 2)
        if args.phase == "pilot":
            pick = rng.choice(opts)
            layouts = [(pick, 0), (pick, 1)]
        group = []
        for c, s in layouts:
            lines = [c[0] + ". " + a, c[1] + ". " + b]
            if s:
                lines.reverse()
            p = "\n".join(lines + [q + _SUFFIX, "Answer:"])
            if p in used or not ready(p):
                return False
            group.append(
                dict(
                    task=task,
                    source=idx,
                    case=task + str(counts[task]),
                    prompt=p,
                    answer=(
                        None
                        if correct is None
                        else lines[0][0] if position else c[correct]
                    ),
                )
            )
        counts[task] += 1
        rows.extend(group)
        used.update(r["prompt"] for r in group)
        return True

    if args.phase == "extra":
        r = load(args.sst)
        rng.shuffle(r)
        pos, neg = [
            [
                x
                for x in r
                if x["key"].startswith("sst2-")
                and x["correct"] == k
                and x["choices"] == ["negative", "positive"]
            ]
            for k in [1, 0]
        ]
        for u, v in zip(pos, neg):
            answer = counts["sst"] % 2
            add(
                "sst",
                [u["key"], v["key"]],
                u["text"],
                v["text"],
                "Which review expresses a "
                + ("positive", "negative")[answer]
                + " opinion?",
                answer,
            )
            if counts["sst"] == 128:
                break
        w = load(args.data / "wic-train.parquet")
        rng.shuffle(w)
        words = set()
        for u in w:
            if u["word"].lower() in words:
                continue
            q = (
                'Is the meaning of "'
                + u["word"]
                + '" the same in both examples? '
                + u["sentence1"]
                + " / "
                + u["sentence2"]
            )
            if add(
                "wic",
                u["idx"],
                "The same sense.",
                "Different senses.",
                q,
                1 - u["label"],
            ):
                words.add(u["word"].lower())
            if counts["wic"] == 80:
                break
    else:
        pilot = args.phase == "pilot"
        if pilot:
            c = [
                dict(
                    idx=v["key"],
                    premise=v["text"],
                    choice1=v["choices"][0],
                    choice2=v["choices"][1],
                    label=v["correct"],
                    question={
                        "What was the cause?": "cause",
                        "What happened as a result?": "effect",
                    }[v["question"]],
                )
                for v in load(args.sst.with_name("train.json"))
                if v["key"].startswith("copa-")
            ]
        else:
            c = load(args.copa)
        rng.shuffle(c)
        for u in c:
            assert u["question"] in ("cause", "effect")
            q = u["premise"] + " Which is the more plausible " + u["question"] + "?"
            add("copa", u["idx"], u["choice1"], u["choice2"], q, u["label"])
            if pilot and counts["copa"] == 48:
                break
        p = load(
            args.data / ("paws-train.parquet" if pilot else "paws-validation.parquet")
        )
        rng.shuffle(p)
        by = defaultdict(dict)
        for u in p:
            for i, j in [(1, 2), (2, 1)]:
                x, y = u["sentence" + str(i)], u["sentence" + str(j)]
                if x.casefold() != y.casefold():
                    by[x][u["label"]] = (y, u["id"])
        chosen = set()
        for x, t in by.items():
            if set(t) != {0, 1}:
                continue
            a, i = t[1]
            b, j = t[0]
            key = {" ".join(sorted(s.casefold().split())) for s in (x, a, b)}
            if chosen & key:
                continue
            if add(
                "paws",
                [i, j],
                a,
                b,
                "Which sentence preserves the meaning of this one? " + x,
                0,
            ):
                chosen.update(key)
            if counts["paws"] == (48 if pilot else 80):
                break
        data = load(args.squad.with_name("train-v2.0.json") if pilot else args.squad)[
            "data"
        ]
        rng.shuffle(data)
        for article in data:
            if counts["squad"] == (48 if pilot else 80):
                break
            paras = article["paragraphs"]
            rng.shuffle(paras)
            done = False
            for j, v in enumerate(paras):
                lines = re.split(r"(?<=[.!?])\s+(?=[A-Z])", v["context"])
                qas = v["qas"]
                rng.shuffle(qas)
                for u in qas:
                    if u.get("is_impossible") or not u["answers"]:
                        continue
                    spans = {x["text"].casefold() for x in u["answers"]}
                    hit = [s for s in lines if any(x in s.casefold() for x in spans)]
                    if len(hit) != 1 or not all(x in hit[0].casefold() for x in spans):
                        continue
                    a = hit[0]
                    if not 7 <= len(a.split()) <= 32:
                        continue
                    neg = [s for s in lines if s != a and 7 <= len(s.split()) <= 32]
                    words = set(u["question"].casefold().split())
                    for b in sorted(
                        neg, key=lambda s: -len(words & set(s.casefold().split()))
                    ):
                        if add(
                            "squad",
                            [article["title"], u["id"]],
                            a,
                            b,
                            "Which sentence contains the answer? " + u["question"],
                            0,
                        ):
                            done = True
                            break
                    if done:
                        break
                if done:
                    break
        if not pilot:
            prior = [r["prompt"] for r in _read(args.prev / "challenge.json")["rows"]]
            prior += [
                r["prompt"] for r in _read(args.older / "inputs.json")["external"]
            ]
            prior = {
                p.split("\n")[2]
                .removeprefix("Which fills the blank? ")
                .removesuffix(_SUFFIX)
                .strip()
                .casefold()
                for p in prior
            }
            w = list(enumerate(load(args.data / "wino-validation.parquet")))
            rng.shuffle(w)
            for i, u in w:
                s = u["sentence"].strip()
                if (
                    s.casefold() in prior
                    or s.count("_") != 1
                    or u["answer"] not in ("1", "2")
                ):
                    continue
                if add(
                    "wino",
                    i,
                    u["option1"],
                    u["option2"],
                    "Which fills the blank? " + s,
                    int(u["answer"]) - 1,
                ):
                    prior.add(s.casefold())
                if counts["wino"] == 80:
                    break
            for i, item in enumerate(
                "stapler notebook snowcap compass lantern balloon calculator cushion whistle calendar mirror helmet blanket shovel bucket violin".split()
            ):
                a = "The parcel held a " + item + " and a book."
                b = "The parcel held a " + item + " and a pen."
                add(
                    "ambiguous", i, a, b, "Which parcel contained a " + item + "?", None
                )
                add(
                    "position",
                    i,
                    a,
                    b,
                    "Which parcel was listed first?",
                    0,
                    position=True,
                )
    if min(counts.values()) < 12:
        raise ValueError("Insufficient tasks")
    path = args.root / (args.phase + ".json")
    if path.exists():
        raise FileExistsError(path)
    print(args.phase, counts, len(rows), digest(rows))
    _atomic(path, dict(rows=rows, sources=files))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["extra", "test", "pilot"])
    for x in ["root", "prev", "older", "sst", "data", "copa", "squad"]:
        p.add_argument(x, type=Path)
    p.add_argument("models", nargs=2, type=Path)
    draws(p.parse_args())
