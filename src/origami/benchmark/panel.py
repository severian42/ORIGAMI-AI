"""One joint training split, with connected groups for paired resampling."""

from pathlib import Path
import numpy as np

from .data import (
    FILES,
    DATA,
    MODEL as SMALL,
    MODEL_REV as SMALL_REV,
    DATA_REV,
    digest,
    encode,
)

MODEL = "HuggingFaceTB/SmolLM2-360M"
REV = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
GLUE = "nyu-mll/glue"
GLUE_REV = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
TASKS = ("sst2", "mrpc", "rte", "cb", "copa")
PRIMARY = TASKS[:3]
COUNTS = dict(
    sst2=(67349, 872), mrpc=(3668, 408), rte=(2490, 277), cb=(250, 56), copa=(400, 100)
)
SOURCE = dict(
    sst2=["sentence"],
    mrpc=["sentence1", "sentence2"],
    rte=["premise", "hypothesis"],
    cb=["premise", "hypothesis"],
    copa=["premise"],
)
PINS = {
    **FILES,
    "model/config.json": "34f7801487078de7e434e19162c497e5cc6ff397080e40e8586627cb68a5168a",
    "model/model.safetensors": "7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f",
    "data/rte-train.parquet": "16c83717da2e5b14cfd75e88b6331ac88d8cbf8f4fcd8bc48941c67ac8e9b3a9",
    "data/rte-validation.parquet": "b3740aac80522a9a86e9d926287b813531eeabdead967399b1fd899c640fac76",
    "data/mrpc-train.parquet": "61fd41301e0e244b0420c4350a170c8e7cf64740335fc875a4af2d79af0df0af",
    "data/mrpc-validation.parquet": "33c007dbf5bfa8463d87a13e6226df8c0fcf2596c2cd39d0f3bb79754e00f50f",
    "data/sst2-train.parquet": "66a253e67968acfabcbe49dbe9da964b42ac1c851c40ab760e8c8942efdb3229",
    "data/sst2-validation.parquet": "a1371f3b3a7b0bcefa8388799a9359dc3ce76c349cc0079507a7991364fd2a9b",
    **{
        p.replace("model/", "small/"): s
        for p, s in FILES.items()
        if p.startswith("model/")
    },
}
ARMS = ("ce", "consistency", "joint")
MODELS = ("small", "frozen", *ARMS)


def prepare_panel(directory, *, download=False, backbone=None):
    """Verify all bytes. An explicit download only fetches known public files."""
    if type(download) is not bool:
        raise ValueError("Use a Boolean download flag")
    if backbone not in (None, "small", "model"):
        raise ValueError("Use both checkpoints, small or model")
    root = Path(directory)
    for name, sha in PINS.items():
        if (
            backbone
            and name.endswith("model.safetensors")
            and not name.startswith(backbone + "/")
        ):
            continue
        path = root / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(name)
            from huggingface_hub import hf_hub_download
            import shutil

            if name.startswith("data/"):
                task, part = path.stem.split("-")
                repo, rev = (
                    (GLUE, GLUE_REV) if task in ("sst2", "mrpc") else (DATA, DATA_REV)
                )
                source = hf_hub_download(
                    repo,
                    f"{task}/{part}-00000-of-00001.parquet",
                    revision=rev,
                    repo_type="dataset",
                    token=False,
                )
            else:
                repo, rev = (
                    (MODEL, REV) if name.startswith("model/") else (SMALL, SMALL_REV)
                )
                source = hf_hub_download(repo, path.name, revision=rev, token=False)
            if digest(source) != sha:
                raise ValueError("Upstream checksum differs for " + name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(source, "rb") as inp, path.open("xb") as out:
                shutil.copyfileobj(inp, out)
        if digest(path) != sha:
            raise ValueError("Wrong input " + name)
    return root


def rows(root, task, validation=False, *, blind=False):
    import pyarrow.parquet as pq

    part = "validation" if validation else "train"
    path = root / "data" / f"{task}-{part}.parquet"
    columns = [
        name for name in pq.read_schema(path).names if not (blind and name == "label")
    ]
    records = pq.read_table(path, columns=columns).to_pylist()
    if len(records) != COUNTS[task][int(validation)] or len(
        {r["idx"] for r in records}
    ) != len(records):
        raise ValueError("Check row identities")
    if not blind and any(
        r["label"] not in range(3 if task == "cb" else 2) for r in records
    ):
        raise ValueError("Unexpected label")
    return records


def keys(task, row):
    return {" ".join(row[k].casefold().split()) for k in SOURCE[task]}


def partition(root, seed, smoke=False):
    excluded = set()
    out = {}
    for t in TASKS:
        for r in rows(root, t, True, blind=True):
            excluded.update(keys(t, r))
    rng = np.random.default_rng(seed)
    # Allocate the smallest datasets first, and never reuse a normalized source.
    for t in ("cb", "copa", "rte", "mrpc", "sst2"):
        data = rows(root, t)
        n, d = (
            (12, 6)
            if smoke
            else ((199, 50) if t == "cb" else (256, 64 if t == "copa" else 96))
        )
        chosen = []
        skipped = 0
        for i in rng.permutation(len(data)):
            k = keys(t, data[i])
            if excluded.intersection(k):
                skipped += 1
                continue
            chosen.append(int(i))
            excluded.update(k)
            if len(chosen) == n + d:
                break
        if len(chosen) != n + d:
            raise ValueError(f"Not enough disjoint rows on {t}, got {len(chosen)}")
        out[t] = dict(fit=chosen[:n], dev=chosen[n:], skipped=skipped)
    return out


def dataset(root, split, part):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(root / "model/tokenizer.json"))
    data = {}
    for t in TASKS:
        if part == "validation":
            rec = rows(root, t, True, blind=True)
        elif part in ("fit", "dev"):
            train = rows(root, t)
            rec = [train[i] for i in split[t][part]]
        else:
            raise ValueError("Bad split")
        x, ids = encode(tok, t, rec)
        data[t] = (
            x,
            ids,
            None if part == "validation" else np.array([r["label"] for r in rec]),
        )
    return data


def batches(items, budget=2048):
    """Pack all views of one question together, bounding padded tokens per update."""
    if not items or budget < 1:
        raise ValueError("Empty batch or invalid token budget")
    groups = []
    for k in sorted({len(item) for item in items}):
        ix = sorted(
            (i for i, a in enumerate(items) if len(a) == k),
            key=lambda i: max(map(len, items[i])),
        )
        g = []
        for i in ix:
            width = (max(map(len, items[i])) + 15) // 16 * 16
            if width * k > budget:
                raise ValueError("A single question exceeds the budget")
            if g and (len(g) + 1) * width * k > budget:
                groups.append(g)
                g = []
            g.append(i)
        if g:
            groups.append(g)
    for group in groups:
        flattened = [a for i in group for a in items[i]]
        lengths = np.array([len(v) for v in flattened], dtype=np.int32)
        x = np.zeros((len(lengths), ((int(lengths.max()) + 15) // 16) * 16), np.int32)
        for i, row in enumerate(flattened):
            x[i, : len(row)] = row
        yield group, x, lengths - 1
