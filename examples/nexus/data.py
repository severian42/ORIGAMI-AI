"""Validate the exact NEXUS panel. Explicit --download fetches public datasets only."""

import argparse
from pathlib import Path
import shutil
from origami.benchmark.panel import GLUE, GLUE_REV, PINS, DATA, DATA_REV, digest
from origami.benchmark.science import prepare_science


def prepare(root, download=False):
    root = Path(root)
    for task in ("sst2", "mrpc", "copa"):
        for split in ("train", "validation") if task != "copa" else ("validation",):
            name = f"data/{task}-{split}.parquet"
            dest = root / name
            if not dest.exists() and download:
                from huggingface_hub import hf_hub_download

                repo, rev = (DATA, DATA_REV) if task == "copa" else (GLUE, GLUE_REV)
                f = hf_hub_download(
                    repo,
                    f"{task}/{split}-00000-of-00001.parquet",
                    repo_type="dataset",
                    revision=rev,
                    token=False,
                )
                if digest(f) != PINS[name]:
                    raise ValueError("Unexpected public data version")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(f, "rb") as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            if digest(dest) != PINS[name]:
                raise ValueError(name)
    prepare_science(root, download=download)
    return root / "data"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    print(prepare(a.directory, a.download))
