"""Freeze policies first, evaluate official validation in a separate pass."""

import gc, json
from pathlib import Path
from time import perf_counter
import numpy as np
from .data import prepare, load, encode, digest, FILES
from .train import ARMS, write, work, read
from .engines import Apple, Torch
from .receiver import compile_receiver, OrderReceiver


def get(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compile_run(inputs, output):
    start = perf_counter()
    root = prepare(inputs)
    output = Path(output)
    config = get(output / "config.json")
    if config["inputs"] != FILES or not (output / "trained.json").exists():
        raise ValueError("Incomplete training")
    if (output / "decisions.json").exists():
        raise FileExistsError("Policy choices are already frozen")
    rows = load(root, config["task"])
    a, b = config["fit_indices"], config["dev_indices"]
    if len(set(a + b)) != len(a + b) or (
        not config["smoke"] and sorted(a + b) != list(range(len(rows)))
    ):
        raise ValueError("Duplicated or missing identities")
    y = np.array([r["label"] for r in rows])
    policies = {}
    for arm in ARMS:
        p = output / arm
        if digest(p / "states.npz") != get(p / "work.json")["states_sha256"]:
            raise ValueError("Changed observations")
        with np.load(p / "states.npz", allow_pickle=False) as z:
            model, metrics = compile_receiver(
                z["fit"], y[a], z["dev"], y[b], z["head"], config["seed"]
            )
        model.save(p / "receiver.npz")
        metrics["receiver_sha256"] = digest(p / "receiver.npz")
        policies[arm] = metrics

    def best(arms):
        return max(
            [[arm, k] for arm in arms for k in ("first", "mean", "ridge")],
            key=lambda key: policies[key[0]]["dev"][key[1]],
        )

    result = dict(
        policies=policies,
        conventional=best(("ce", "consistency")),
        frozen=best(("frozen",)),
        config_sha256=digest(output / "config.json"),
        seconds=perf_counter() - start,
    )
    write(output / "decisions.json", result)
    return result


def metrics(y, p, k):
    f = []
    for i in range(k):
        f.append(
            2
            * np.sum((y == i) & (p == i))
            / max(1, int((y == i).sum() + (p == i).sum()))
        )
    return dict(
        correct=int(sum(y == p)),
        total=len(y),
        accuracy=float(np.mean(y == p)),
        macro_f1=float(np.mean(f)),
    )


def paired(y, p, q):
    delta = (y == p).astype(float) - (y == q)
    draws = np.random.default_rng(394).choice(delta, (5000, len(y))).mean(axis=1)
    return dict(
        gain=float(delta.mean()),
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        fixes=int((delta > 0).sum()),
        harms=int((delta < 0).sum()),
    )


def evaluate(inputs, output):
    """Keep the same bounded GPU buffer policy for scoring as for training."""
    from .engines import limited_mlx

    backend = get(Path(output) / "config.json")["backend"]
    return limited_mlx(_evaluate)(inputs, output, backend=backend)


def _evaluate(inputs, output, *, backend):
    """Open validation after training decisions have been serialized. No test-time fitting."""
    from tokenizers import Tokenizer

    start = perf_counter()
    root = prepare(inputs)
    output = Path(output)
    lock = get(output / "decisions.json")
    conf = get(output / "config.json")
    if (
        conf["inputs"] != FILES
        or lock["config_sha256"] != digest(output / "config.json")
        or (output / "report.json").exists()
    ):
        raise ValueError("Mismatched or already scored run")
    task = conf["task"]
    train = load(root, task)
    if conf["smoke"]:
        used = set(conf["fit_indices"] + conf["dev_indices"])
        rows = [r for i, r in enumerate(train) if i not in used][:8]
    else:
        rows = load(root, task, True)
        if {r["premise"] for r in rows} & {r["premise"] for r in train}:
            raise ValueError("Repeated validation premise")
    tok = Tokenizer.from_file(str(root / "model/tokenizer.json"))
    items, ids = encode(tok, task, rows)
    if ids.tolist() != conf["label_ids"]:
        raise ValueError("Different tokenizer")
    engine = Apple if conf["backend"] == "mlx" else Torch
    predictions = {}
    costs = {}
    for arm in ARMS:
        t = perf_counter()
        p = output / arm
        folder = root / "model" if arm == "frozen" else p
        history = get(p / "work.json")
        if (
            digest(p / "receiver.npz") != lock["policies"][arm]["receiver_sha256"]
            or digest(folder / "model.safetensors") != history["weights_sha256"]
        ):
            raise ValueError("Mismatched model or receiver")
        model = engine(folder, ids, conf["lr"], conf["device"])
        rx = OrderReceiver.load(p / "receiver.npz")
        if not np.array_equal(rx.head, model.weights()):
            raise ValueError("Receiver interface mismatch")
        count = work()
        count["setup"] = perf_counter() - t
        h = read(model, items, conf["batch"], count)
        vote, scale = rx.score(h)
        count["clipped"] = int((scale < 1).sum())
        count["seconds"] = perf_counter() - t
        costs[arm] = dict(evaluation=count, training=history)
        predictions[arm] = {key: v.argmax(1) for key, v in vote.items()}
        del model
        gc.collect()
    y = np.array([r["label"] for r in rows])
    scores = {
        arm: {key: metrics(y, v, len(ids)) for key, v in choices.items()}
        for arm, choices in predictions.items()
    }

    def pick(keys):
        return predictions[keys[0]][keys[1]]

    overall = predictions["origami"]["selected"]
    comparisons = {
        k: paired(y, overall, pick(lock[k])) for k in ("conventional", "frozen")
    }
    comparisons["native_frozen"] = paired(y, overall, predictions["frozen"]["first"])
    comparisons["training_at_mean"] = paired(
        y, predictions["origami"]["mean"], predictions["ce"]["mean"]
    )
    comparisons["inference_at_origami"] = paired(
        y, overall, predictions["origami"]["mean"]
    )
    comparisons["inverse_vs_direct_ridge"] = paired(
        y, predictions["origami"]["inverse"], predictions["origami"]["ridge"]
    )
    write(
        output / "predictions.json",
        dict(
            idx=[r["idx"] for r in rows],
            gold=y.tolist(),
            predictions={
                a: {k: v.tolist() for k, v in row.items()}
                for a, row in predictions.items()
            },
        ),
    )
    report = dict(
        task=task,
        backend=conf["backend"],
        split="train-smoke" if conf["smoke"] else "validation",
        seed=conf["seed"],
        scores=scores,
        comparisons=comparisons,
        selection=lock,
        costs=costs,
        train_seconds=get(output / "trained.json")["seconds"],
        eval_seconds=perf_counter() - start,
    )
    write(output / "report.json", report)
    return report


def predict(inputs, output, rows, *, arm="origami"):
    """Answer new, unlabeled CB or COPA rows using a compiled local run."""
    from .engines import limited_mlx

    backend = get(Path(output) / "config.json")["backend"]
    return limited_mlx(_predict)(inputs, output, rows, arm, backend=backend)


def _predict(inputs, output, rows, arm, *, backend):
    from tokenizers import Tokenizer

    if arm not in ARMS or not rows or any("label" in r for r in rows):
        raise ValueError("Choose an existing arm and pass unlabeled rows")
    t = perf_counter()
    output = Path(output)
    config = get(output / "config.json")
    lock = get(output / "decisions.json")
    if config["inputs"] != FILES or lock["config_sha256"] != digest(
        output / "config.json"
    ):
        raise ValueError("Mismatched configuration")
    root = prepare(inputs, model_only=True)
    task = config["task"]
    tok = Tokenizer.from_file(str(root / "model/tokenizer.json"))
    items, ids = encode(tok, task, rows)
    folder = root / "model" if arm == "frozen" else output / arm
    path = output / arm / "receiver.npz"
    if (
        ids.tolist() != config["label_ids"]
        or digest(path) != lock["policies"][arm]["receiver_sha256"]
        or digest(folder / "model.safetensors")
        != get(output / arm / "work.json")["weights_sha256"]
    ):
        raise ValueError("Different checkpoint, receiver or tokenizer")
    net = (Apple if backend == "mlx" else Torch)(
        folder, ids, config["lr"], config["device"]
    )
    rx = OrderReceiver.load(path)
    if not np.array_equal(rx.head, net.weights()):
        raise ValueError("Receiver interface mismatch")
    count = work()
    h = read(net, items, config["batch"], count)
    votes, scale = rx.score(h)
    answers = []
    for i, r in enumerate(rows):
        names = (
            ["Yes", "No", "Unclear"] if task == "cb" else [r["choice1"], r["choice2"]]
        )
        answers.append(
            {k: names[v[i].argmax()] for k, v in votes.items() if k != "shuffled"}
        )
    count["seconds"] = perf_counter() - t
    return dict(
        policy=rx.policy, answers=answers, inverse_scale=scale.tolist(), work=count
    )
