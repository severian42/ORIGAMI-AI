"""Out-of-domain and unseen-choice-count transfer. No ARC calibration."""

from pathlib import Path
from time import perf_counter
import gc
import numpy as np

from .convergence import TASKS, dataset, network, work, charge, digest, write, read_json
from .trial import location, verify_run, locked, limited_mlx
from .panel import batches, keys, rows, MODELS
from .train import aligned
from .receiver import center

SCIENCE = "allenai/ai2_arc"
SCIENCE_REV = "210d026faf9955653af8916fad021475a3f00453"
SCIENCE_PINS = {
    "ARC-Easy": (
        570,
        "ed890ff1e4cef7a7140d3a30dcea3ed2c9d467c6458f447ad9ef0176d8dcbb74",
    ),
    "ARC-Challenge": (
        299,
        "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05",
    ),
}


def prepare_science(root, *, download=False):
    if type(download) is not bool:
        raise ValueError("Use a Boolean download flag")
    root = Path(root)
    for task, (_, sha) in SCIENCE_PINS.items():
        file = root / "data" / (task + "-validation.parquet")
        if not file.exists():
            if not download:
                raise FileNotFoundError(file.name)
            from huggingface_hub import hf_hub_download
            import shutil

            src = hf_hub_download(
                SCIENCE,
                task + "/validation-00000-of-00001.parquet",
                revision=SCIENCE_REV,
                repo_type="dataset",
                token=False,
            )
            if digest(src) != sha:
                raise ValueError("Upstream ARC checksum mismatch")
            file.parent.mkdir(parents=True, exist_ok=True)
            with open(src, "rb") as f, file.open("xb") as g:
                shutil.copyfileobj(f, g)
        if digest(file) != sha:
            raise ValueError("ARC checksum mismatch")
    return root


def science_rows(root, task, *, blind=True):
    import pyarrow.parquet as pq

    names = ["id", "question", "choices"]
    if not blind:
        names.append("answerKey")
    records = pq.read_table(
        root / "data" / (task + "-validation.parquet"), columns=names
    ).to_pylist()
    if len(records) != SCIENCE_PINS[task][0] or len({r["id"] for r in records}) != len(
        records
    ):
        raise ValueError("Check ARC identities")
    return records


def arc_input(tok, record):
    options = record["choices"]["text"]
    k = len(options)
    if not 3 <= k <= 5:
        raise ValueError("Expected 3 to 5 choices")
    items = []
    for r in range(k):
        opts = options[r:] + options[:r]
        prompt = (
            record["question"]
            + "\n"
            + "".join(f"{c}. {s}\n" for c, s in zip("ABCDE", opts))
            + "Answer:"
        )
        seq = tok.encode(prompt, add_special_tokens=False).ids
        if len(seq) > 512:
            raise ValueError("Long ARC prompt")
        items.append(seq)
    return items


def anchor_weights(anchors, labels, seed):
    """Learn whether the option in slot A is correct using training contrasts only."""
    rng = np.random.default_rng(seed)
    gram = rhs = None
    for t in TASKS:
        h = anchors["fit_" + t].astype(float)
        n, k, d = h.shape
        y = labels[t]
        if y.shape != (n,) or ((y < 0) | (y >= k)).any():
            raise ValueError("Check target labels")
        x = center(h, 1).reshape(-1, d)
        target = np.stack(
            [center(np.eye(k)[z]).reshape(-1) for z in (y, rng.permutation(y))], axis=1
        )
        gram = x.T @ x if gram is None else gram + x.T @ x
        rhs = x.T @ target if rhs is None else rhs + x.T @ target
    penalty = 0.03 * np.trace(gram) / len(gram)
    if penalty <= 0:
        raise ValueError("Degenerate anchor features")
    return np.linalg.solve(gram + penalty * np.eye(len(gram)), rhs)


def unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1.0e-12)


def science_scores(h, head, coeff):
    """Row r of each cyclic panel has original answer r in position A."""
    if not np.isfinite(h).all() or h.shape[1:] != head.shape:
        raise ValueError("Invalid rotations")
    z = h.astype(float) @ head.T
    mean = center(aligned(z).mean(1))
    slot = center(center(z)[:, :, 0])
    decoded = center(h.astype(float), 1) @ coeff
    probe = decoded[:, :, 0]
    return dict(
        first=z[:, 0],
        mean=mean,
        native_A=slot,
        transferred=probe,
        shuffled=decoded[:, :, 1],
        blend=unit(mean) + unit(probe),
    )


def run_science(inputs, output):
    root, out, conf, info = verify_run(inputs, output)
    locked(out)
    if conf["smoke"] or not info["converged"]:
        raise ValueError("No public score in smoke mode")
    return limited_mlx(_science)(root, out, conf, backend=conf["backend"])


def _science(root, out, conf, *, backend):
    from tokenizers import Tokenizer

    prepare_science(root)
    folder = out / "science"
    folder.mkdir(exist_ok=True)
    levels = digest(out / "decisions.json")
    tok = Tokenizer.from_file(str(root / "model/tokenizer.json"))
    ids = []
    prefix = tok.encode("Answer:", add_special_tokens=False).ids
    for c in "ABCDE":
        seq = tok.encode("Answer: " + c, add_special_tokens=False).ids
        if seq[:-1] != prefix:
            raise ValueError("ARC label must add one token")
        ids.append(seq[-1])
    if len(set(ids)) != 5:
        raise ValueError("Labels collide")
    items = []
    fit = dataset(root, conf["partition"], "fit")
    labels = {t: p[2] for t, p in fit.items()}
    excluded = set()
    for t in TASKS:
        train = rows(root, t)
        for j in conf["partition"][t]["fit"] + conf["partition"][t]["dev"]:
            excluded.update(keys(t, train[j]))
    for task in SCIENCE_PINS:
        for r in science_rows(root, task):
            if " ".join(r["question"].casefold().split()) in excluded:
                raise ValueError("Science question occurred during fit or development")
            items.append(arc_input(tok, r))
    ids = np.array(ids, dtype=np.int32)
    results = {}
    for arm in MODELS:
        path = folder / (arm + ".json")
        if path.exists():
            results[arm] = read_json(path)
            if results[arm]["lock"] != levels:
                raise ValueError("Stale predictions")
            continue
        print("Blind science", arm, flush=True)
        start = perf_counter()
        ledger = work()
        with np.load(
            out / "readouts" / arm / "anchors.npz", allow_pickle=False
        ) as anchors:
            w = anchor_weights(anchors, labels, conf["seed"])
        net = network(location(root, out, arm), arm, conf, ids)
        head = net.weights().astype(float)
        ledger["setup"] = perf_counter() - start
        preds = {}
        for g, x, at in batches(items, conf["budget"]):
            k = len(items[g[0]])
            states = net.read(x, at).reshape(len(g), k, -1)
            charge(ledger, x, at)
            for name, vote in science_scores(states, head[:k], w).items():
                p = preds.setdefault(name, np.full(len(items), -1))
                p[g] = vote.argmax(1)
        del net
        gc.collect()
        if any((a < 0).any() for a in preds.values()):
            raise ValueError("Missing decisions")
        ledger["seconds"] = perf_counter() - start
        results[arm] = dict(
            predictions={k: p.tolist() for k, p in preds.items()},
            work=ledger,
            lock=levels,
        )
        write(path, results[arm])
    report = science_metrics(root, results, levels)
    write(out / "science.json", report)
    return report


def science_metrics(root, results, levels):
    from .validation import require_keys, votes, SCIENCE_METHODS

    require_keys(results, MODELS, "science models")
    for d in results.values():
        if d["lock"] != levels:
            raise ValueError("Stale science predictions")
        require_keys(d["predictions"], SCIENCE_METHODS, "science methods")
    # Look up original letter or numeric keys only after predictions from all arms are saved.
    start = 0
    summary = {}
    for task in SCIENCE_PINS:
        data = science_rows(root, task, blind=False)
        truth = np.array([r["choices"]["label"].index(r["answerKey"]) for r in data])
        end = start + len(truth)
        for d in results.values():
            for v in d["predictions"].values():
                votes(v, sum(n for n, _ in SCIENCE_PINS.values()), 5, "science")
                if any(
                    j >= len(r["choices"]["label"]) for j, r in zip(v[start:end], data)
                ):
                    raise ValueError("Invalid science option")
        summary[task] = {}
        for arm, d in results.items():
            summary[task][arm] = {
                k: int((truth == v[start:end]).sum())
                for k, v in d["predictions"].items()
            }
        start = end
    report = dict(
        scores=summary,
        counts={k: n for k, (n, _) in SCIENCE_PINS.items()},
        work={a: d["work"] for a, d in results.items()},
        lock=levels,
    )
    return report
