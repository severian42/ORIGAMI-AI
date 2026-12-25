"""Prepare local GLUE and SuperGLUE Parquet snapshots. Only the training splits feed tuning."""

from pathlib import Path
import argparse, hashlib, json, random, re
from dataclasses import asdict
from origami.evolve import FormatCase
from origami.benchmark.panel import DATA, DATA_REV, GLUE, GLUE_REV, PINS

TASKS = ("sst2", "mrpc", "rte", "copa")
COUNTS = {
    "sst2": (67349, 872),
    "mrpc": (3668, 408),
    "rte": (2490, 277),
    "copa": (400, 100),
}


def case(task, row):
    if task == "sst2":
        x, q, o = (
            row["sentence"].strip(),
            "What is the sentiment?",
            ("negative", "positive"),
        )
    elif task == "copa":
        x = row["premise"].strip()
        q = (
            "What was the cause?"
            if row["question"] == "cause"
            else "What happened as a result?"
        )
        o = (row["choice1"], row["choice2"])
    elif task == "mrpc":
        x = row["sentence1"].strip() + "\n" + row["sentence2"].strip()
        q, o = "Do these two sentences mean the same thing?", ("no", "yes")
    else:
        x = (
            "Premise: "
            + row["premise"].strip()
            + "\nClaim: "
            + row["hypothesis"].strip()
        )
        q, o = "Does the premise imply the claim?", ("yes", "no")
    return FormatCase(task + "-" + str(row["idx"]), x, q, o, int(row["label"]))


def fragments(text):
    words = re.findall(r"\w+", text.casefold())
    return {" ".join(words[i : i + 6]) for i in range(len(words) - 5)} | {
        "full:" + " ".join(words)
    }


def prepare(root, out, download=False):
    import pyarrow.parquet as pq

    out.mkdir(parents=True, exist_ok=False)
    groups = {k: [] for k in ("train", "dev", "eval")}
    seen = set()
    hashes = {}
    for task in TASKS:
        for i, split in enumerate(("train", "validation")):
            path = root / f"{task}-{split}.parquet"
            if download and not path.exists():
                from huggingface_hub import hf_hub_download

                hub, rev = (
                    (GLUE, GLUE_REV) if task in ("sst2", "mrpc") else (DATA, DATA_REV)
                )
                f = hf_hub_download(
                    hub,
                    f"{task}/{split}-00000-of-00001.parquet",
                    repo_type="dataset",
                    revision=rev,
                    token=False,
                )
                blob = Path(f).read_bytes()
                if hashlib.sha256(blob).hexdigest() != PINS["data/" + path.name]:
                    raise ValueError("Unexpected download")
                root.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(blob)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            if hashes[path.name] != PINS["data/" + path.name]:
                raise ValueError(f"Unexpected bytes in {path.name}")
            if pq.ParquetFile(path).metadata.num_rows != COUNTS[task][i]:
                raise ValueError(f"Unexpected split size for {path.name}")
        raw = pq.ParquetFile(root / f"{task}-validation.parquet").read().to_pylist()
        for row in raw:
            x = case(task, row)
            seen.update(fragments(x.text))
            groups["eval"].append(x)
    for task in TASKS:
        r = random.Random("origami31." + task)
        raw = pq.ParquetFile(root / f"{task}-train.parquet").read().to_pylist()
        r.shuffle(raw)
        bins = [[], []]
        for row in raw:
            x = case(task, row)
            if not 6 <= len(x.text.split()) <= 78 or len(bins[x.correct]) >= 60:
                continue
            words = fragments(x.text)
            if words & seen:
                continue
            seen.update(words)
            bins[x.correct].append(x)
            if min(map(len, bins)) == 60:
                break
        if min(map(len, bins)) < 60:
            raise ValueError(f"Insufficient disjoint training data for {task}")
        for items in bins:
            groups["train"].extend(items[:48])
            groups["dev"].extend(items[48:])
    for name, cases in groups.items():
        random.Random(31001).shuffle(cases)
        if len({x.key for x in cases}) != len(cases):
            raise ValueError("Duplicate IDs")
        blob = json.dumps([asdict(x) for x in cases], ensure_ascii=False).encode()
        (out / f"{name}.json").write_bytes(blob)
        hashes[name] = hashlib.sha256(blob).hexdigest()
        print(name, len(cases))
    (out / "hashes.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshots", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--download", action="store_true", help="Fetch missing public Parquet files"
    )
    args = p.parse_args()
    prepare(args.snapshots, args.out, args.download)
