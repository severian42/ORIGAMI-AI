"""Immutable input inventory, task rendering and order-balanced minibatches."""

from pathlib import Path
import shutil
import numpy as np
from ..integrated.runtime import digest

MODEL = "HuggingFaceTB/SmolLM2-135M"
MODEL_REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DATA = "aps/super_glue"
DATA_REV = "3de24cf8022e94f4ee4b9d55a6f539891524d646"
COUNTS = {"cb": (250, 56), "copa": (400, 100)}
FILES = {
    "data/cb-train.parquet": "a338d1276fd0248fd4d6648917ef7181f994d85d141b3a2a4fc6a659d69f3a8a",
    "data/cb-validation.parquet": "36cf71dba8a314d36266b71bb136e3bad9e20c46b8983cf44d4a13d9031d0951",
    "data/copa-train.parquet": "8e243c3a2428837f5725f19885ddf3a83eecb6874474606a2ca1d1e6dd5bd6d7",
    "data/copa-validation.parquet": "247a7f586c5cc706eb18a15ad20f1a5b543b9c7af0df4161df138a25edc95d67",
    "model/config.json": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
    "model/generation_config.json": "2056c988e990b0d13670f63f2f3b87b3b6d07edaf7a3416998ba27dab2d8a059",
    "model/model.safetensors": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
    "model/special_tokens_map.json": "e786b595b9a23148bf1630df78d9037a048ea671e48bfd3549a1e3c233742bb3",
    "model/tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "model/tokenizer_config.json": "4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424",
}


def prepare(directory, *, download=False, model_only=False):
    """Populate only missing inputs, require explicit retrieval and pin bytes."""
    if type(download) is not bool or type(model_only) is not bool:
        raise ValueError("Use explicit Boolean download and model flags")
    root = Path(directory)
    for name, sha in FILES.items():
        if model_only and not name.startswith("model/"):
            continue
        path = root / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(
                    f"Missing {name}. Call prepare(..., download=True) first."
                )
            from huggingface_hub import hf_hub_download

            if name.startswith("model/"):
                src = hf_hub_download(MODEL, path.name, revision=MODEL_REV, token=False)
            else:
                task, split = path.stem.split("-")
                src = hf_hub_download(
                    DATA,
                    f"{task}/{split}-00000-of-00001.parquet",
                    repo_type="dataset",
                    revision=DATA_REV,
                    token=False,
                )
            if digest(src) != sha:
                raise ValueError(f"Unexpected Hub content for {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f, open(src, "rb") as inp:
                shutil.copyfileobj(inp, f)
        if digest(path) != sha:
            raise ValueError(f"Input differs from the pinned bytes for {name}")
    return root


def task_parts(task, row):
    if task == "sst2":
        return row[
            "sentence"
        ].strip() + "\nIs the movie review negative or positive?", [
            "Negative",
            "Positive",
        ]
    if task == "mrpc":
        return row["sentence1"] + "\n" + row[
            "sentence2"
        ] + "\nDo the two sentences mean the same thing?", ["No", "Yes"]
    if task == "rte":
        return row["premise"] + "\nDoes the passage imply this claim? " + row[
            "hypothesis"
        ], ["Yes", "No"]
    if task == "copa":
        question = {
            "cause": "What was the cause?",
            "effect": "What happened as a result?",
        }[row["question"]]
        choices = [row["choice1"], row["choice2"]]
    elif task == "cb":
        question = "Does the passage imply this claim? " + row["hypothesis"]
        choices = ["Yes", "No", "Unclear"]
    else:
        raise ValueError("Unsupported benchmark task")
    return row["premise"] + "\n" + question, choices


def questions(task, row):
    question, choices = task_parts(task, row)
    lead = question + "\n"

    def present(values):
        return lead + "".join(f"{c}. {v}\n" for c, v in zip("ABC", values)) + "Answer:"

    return [present(choices[i:] + choices[:i]) for i in range(len(choices))]


def load(root, task, validation=False):
    import pyarrow.parquet as pq

    part = "validation" if validation else "train"
    rows = pq.read_table(root / "data" / f"{task}-{part}.parquet").to_pylist()
    k = 3 if task == "cb" else 2
    if (
        len(rows) != COUNTS[task][int(validation)]
        or len({r["idx"] for r in rows}) != len(rows)
        or len({r["premise"] for r in rows}) != len(rows)
        or any(r["label"] not in range(k) for r in rows)
    ):
        raise ValueError("Unexpected task rows")
    return rows


def encode(tok, task, rows):
    items = [
        [tok.encode(s, add_special_tokens=False).ids for s in questions(task, r)]
        for r in rows
    ]
    k = len(items[0])
    ids = []
    for c in "ABC"[:k]:
        start = tok.encode("Answer:", add_special_tokens=False).ids
        both = tok.encode("Answer: " + c, add_special_tokens=False).ids
        if both[:-1] != start:
            raise ValueError("Expected a single appended label token")
        ids.append(both[-1])
    if len(set(ids)) != k or max(len(x) for a in items for x in a) > 512:
        raise ValueError("Unsupported labels or context. No silent truncation.")
    return items, np.array(ids, dtype=np.int32)


def batches(items, batch, seed=None):
    order = sorted(range(len(items)), key=lambda i: max(map(len, items[i])))
    groups = [order[i : i + batch] for i in range(0, len(items), batch)]
    if seed is not None:
        np.random.default_rng(seed).shuffle(groups)
    for group in groups:
        rows = [x for j in group for x in items[j]]
        lengths = np.array(list(map(len, rows)), np.int32)
        size = (int(max(lengths)) + 15) // 16 * 16
        x = np.zeros((len(rows), size), np.int32)
        for i, row in enumerate(rows):
            x[i, : len(row)] = row
        yield group, x, lengths - 1
