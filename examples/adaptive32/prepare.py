"""Prepare the 3.2 public benchmark locally. The only network path requires --download."""

import argparse, hashlib, json, random, re
from pathlib import Path
from dataclasses import asdict
from origami.evolve import FormatCase

SOURCES = {
    "paws": (
        "google-research-datasets/paws",
        "161ece9501cf0a11f3e48bd356eaa82de46d6a09",
        "labeled_final",
        "8dc9ad3e5f30ad9a86b290fe236d528ef23a5751fec9a35d99cbacf68ba277cf",
        "7760d829453764ba342a6f562809a8ed21c2c3eec3fd9ffa544089f145d42f6d",
    ),
    "wic": (
        "aps/super_glue",
        "3de24cf8022e94f4ee4b9d55a6f539891524d646",
        "wic",
        "d6d2231730f52800dba48219790ee9b76381bbba7c99ea76047081631877ec80",
        "22cc5df62bf76c8ed47ea0c92b4bb1bce698984ac1c10493250365d3419ac6da",
    ),
    "wino": (
        "allenai/winogrande",
        "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
        "winogrande_xl",
        "5d8c38ad12b9a6c88f79b6e00aaf0f40781f93d4f94816f6cff2b67625d67399",
        "f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1",
    ),
}


def make(task, split, i, r):
    key = f"{task}-{split}-{i}"
    if task == "wino":
        return FormatCase(
            key,
            r["sentence"],
            "Which option fills the blank?",
            (r["option1"], r["option2"]),
            int(r["answer"]) - 1,
        )
    q = (
        "Do both sentences say the same thing?"
        if task == "paws"
        else f"Does the word '{r['word']}' have the same meaning in both sentences?"
    )
    return FormatCase(
        key, r["sentence1"] + "\n" + r["sentence2"], q, ("no", "yes"), r["label"]
    )


def grams(x):
    words = re.findall(r"\w+", x.text.casefold())
    return {tuple(words[i : i + 6]) for i in range(len(words) - 5)} | {tuple(words)}


def prepare(raw, out, download):
    import pyarrow.parquet as pq

    out.mkdir(parents=True, exist_ok=False)
    panels = {k: [] for k in ("train", "dev", "eval")}
    seen = set()
    for task, (repo, rev, folder, train, val) in SOURCES.items():
        for split, sha in [("validation", val), ("train", train)]:
            path = raw / f"{task}-{split}.parquet"
            if not path.exists() and download:
                from huggingface_hub import hf_hub_download

                f = hf_hub_download(
                    repo,
                    f"{folder}/{split}-00000-of-00001.parquet",
                    revision=rev,
                    repo_type="dataset",
                    token=False,
                )
                blob = Path(f).read_bytes()
                if hashlib.sha256(blob).hexdigest() != sha:
                    raise ValueError("Unexpected source revision")
                raw.mkdir(exist_ok=True, parents=True)
                with path.open("xb") as stream:
                    stream.write(blob)
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError("Source changed")
            rows = pq.ParquetFile(path).read().to_pylist()
            order = list(range(len(rows)))
            random.Random("evolve32:" + task + split).shuffle(order)
            counts = [0, 0]
            n = 0
            for i in order:
                x = make(task, split, i, rows[i])
                ids = grams(x)
                if seen & ids or "<|" in x.text:
                    continue
                if split == "validation":
                    panels["eval"].append(x)
                    n += 1
                else:
                    if counts[x.correct] >= 24:
                        continue
                    panels["train" if counts[x.correct] < 8 else "dev"].append(x)
                    counts[x.correct] += 1
                seen.update(ids)
                if n == 100 or min(counts) == 24:
                    break
            if n != 100 and min(counts) != 24:
                raise ValueError("Incomplete split")
    hashes = {}
    for k, examples in panels.items():
        random.Random(3203).shuffle(examples)
        blob = json.dumps(list(map(asdict, examples)), ensure_ascii=False).encode()
        (out / (k + ".json")).write_bytes(blob)
        hashes[k] = hashlib.sha256(blob).hexdigest()
        print(k, len(examples), hashes[k])
    (out / "hashes.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    prepare(a.raw, a.out, a.download)
