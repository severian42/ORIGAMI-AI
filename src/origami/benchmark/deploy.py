"""Serve a locked task receiver with local weights alone, without evaluation data."""

from pathlib import Path
from time import perf_counter

import numpy as np

from .convergence import digest, read_json, network
from .data import task_parts, encode
from .panel import TASKS, MODELS, PINS, batches
from .readouts import PanelReceiver, CANDIDATES
from .train import aligned
from .trial import locked


def export_receiver(
    output, task, destination, *, arm="joint", transfer=False, experimental=False
):
    """Export only learned coefficients and compatibility metadata. Never ship training rows."""
    output = Path(output)
    path = Path(destination)
    if task not in TASKS or arm not in MODELS or type(transfer) is not bool:
        raise ValueError("Unknown task or arm")
    if transfer and arm not in ("small", "frozen"):
        raise ValueError("Choose a frozen source")
    if transfer and experimental is not True:
        raise ValueError(
            "Score agreement cannot approve transfer. For research only, explicitly pass experimental=True."
        )
    lock = locked(output)
    config = read_json(output / "panel.json")
    if config["inputs"] != PINS:
        raise ValueError("Wrong pinned input versions")
    if config["smoke"]:
        raise ValueError("Smoke runs cannot be deployed")
    if not read_json(output / "trained.json")["converged"]:
        raise ValueError("Unconverged trial")
    model = "small" if arm == "small" else "model"
    weight = (
        PINS[model + "/model.safetensors"]
        if arm in ("small", "frozen")
        else read_json(output / arm / "work.json")["weights"]
    )
    if transfer:
        r = read_json(output / "transfer.json")
        if r["predictions"] != digest(output / "transfer-predictions.json") or r[
            "lock"
        ] != digest(output / "decisions.json"):
            raise ValueError("Stale transfer")
        bridge = r["methods"][arm][task]
        if not bridge["accepted"]:
            raise ValueError("Transfer declined. Use the source's own receiver.")
        import warnings

        from .transfer import verify_maps

        predictions = read_json(output / "transfer-predictions.json")
        verify_maps(output, r["methods"], predictions, arms=(arm,), tasks=(task,))
        votes = predictions[arm][task]["bridge"]
        if max(np.bincount(votes)) >= 0.95 * len(votes):
            warnings.warn(
                "Class collapse. One option received at least 95% of transferred decisions.",
                UserWarning,
                stacklevel=2,
            )

        warnings.warn(
            "Experimental score transfer. Passing a response-error test does not ensure useful answers. "
            "Check class frequencies and a labeled target set before deployment."
            + (
                " The mismatched control also passed."
                if bridge["mispaired_accepted"]
                else ""
            ),
            UserWarning,
            stacklevel=2,
        )
        src = output / "bridges" / (arm + "-" + task + ".npz")
        if digest(src) != bridge["sha256"]:
            raise ValueError("Changed bridge")
    else:
        src = output / "readouts" / arm / (task + ".npz")
        if digest(src) != lock["hashes"][arm][task + ".npz"]:
            raise ValueError("Changed receiver")
    with np.load(src, allow_pickle=False) as z:
        return _pack(path, dict(z), task, arm, transfer, weight, model)


def _pack(path, data, task, arm, transfer, weight, model):
    with path.open("xb") as f:
        np.savez(
            f,
            **data,
            task=task,
            arm=arm,
            transfer=transfer,
            weights=weight,
            config=PINS[model + "/config.json"],
            tokenizer=PINS[model + "/tokenizer.json"],
        )
    return path


class PanelSession:
    """One local model plus one label- and task-specific exported receiver."""

    def __init__(self, checkpoint, artifact, *, backend, device="auto"):
        from tokenizers import Tokenizer

        if backend not in ("mlx", "torch"):
            raise ValueError("Use mlx or torch")
        root = Path(checkpoint)
        with np.load(artifact, allow_pickle=False) as z:
            data = dict(z)
        self.task = str(data.pop("task").item())
        self.arm = str(data.pop("arm").item())
        if self.task not in TASKS or self.arm not in MODELS:
            raise ValueError("Unknown receiver")
        for name, key in (
            ("config.json", "config"),
            ("tokenizer.json", "tokenizer"),
            ("model.safetensors", "weights"),
        ):
            if digest(root / name) != str(data.pop(key).item()):
                raise ValueError("Wrong model files for receiver")
        self.transfer = bool(data.pop("transfer").item())
        self.tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        k = 3 if self.task == "cb" else 2
        ids = np.array(
            [
                self.tok.encode(" " + c, add_special_tokens=False).ids[-1]
                for c in "ABC"[:k]
            ],
            np.int32,
        )
        self.ids = ids
        self.net = network(
            root, self.arm, dict(backend=backend, device=device, lr=1e-5), ids
        )
        self.rx = None
        if not np.array_equal(self.net.weights(), data["head"]):
            raise ValueError("Wrong label head")
        if self.transfer:
            self.coef, self.bias = data["coef"], data["bias"]
            if self.coef.shape != data["head"].T.shape or self.bias.shape != (k,):
                raise ValueError("Transfer coefficient mismatch")
            self.method = "transferred_mean"
        else:
            data["policy"] = str(data["policy"].item())
            if data["policy"] not in CANDIDATES:
                raise ValueError("Unknown policy")
            self.rx = PanelReceiver(**data)
            self.method = self.rx.policy

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.net = None

    def predict(self, row, *, inspect=False):
        """Return a constrained answer. The input should contain prompt fields only."""
        if type(inspect) is not bool:
            raise ValueError("Use a boolean inspection flag")
        if self.net is None:
            raise RuntimeError("Closed panel")
        if not isinstance(row, dict) or "label" in row or "answerKey" in row:
            raise ValueError("Pass one unlabeled task record")
        start = perf_counter()
        items, ids = encode(self.tok, self.task, [row])
        if not np.array_equal(ids, self.ids):
            raise ValueError("Label token mismatch")
        if not inspect and self.method in ("plain", "first"):
            items = [items[0][:1]]
        _, x, at = next(batches(items))
        h = self.net.read(x, at).astype(float)
        first = h[0] @ self.net.weights().T
        if self.transfer:
            scores = aligned((h @ self.coef + self.bias)[None]).mean(1)[0]
        elif self.method == "first":
            scores = first
        elif self.method == "plain":
            scores = h[0] @ self.rx.plain + self.rx.bias
        elif self.method == "mean":
            scores = aligned((h @ self.rx.head.T)[None]).mean(1)[0]
        else:
            scores = self.rx.scores(h[None])[self.method][0]
        if not np.isfinite(scores).all():
            raise ArithmeticError("Invalid readout")
        options = task_parts(self.task, row)[1]
        result = dict(
            answer=options[int(scores.argmax())],
            first=options[int(first.argmax())],
            method=self.method,
            views=len(h),
            tokens=int(sum(at + 1)),
        )
        if inspect:
            result["inspection"] = inspect_states(
                h, self.net.weights(), scores, options
            )
        result["seconds"] = perf_counter() - start
        return result


def inspect_states(h, head, scores, options):
    """Expose choice order, observability and inverse control on this answer only."""
    from .diagnostics import observable_motion
    from .receiver import inverse, center

    h, head, scores = (np.asarray(x, dtype=float) for x in (h, head, scores))
    before = h @ head.T
    target, scale = inverse(h[:1], head, scores[None])
    after = target[0] @ head.T
    diff = target[0] - h[0]
    return dict(
        options=list(options),
        first_centered=center(before[0]).tolist(),
        order_answers=[
            options[(i + int(v.argmax())) % len(options)] for i, v in enumerate(before)
        ],
        requested_centered=center(scores).tolist(),
        geometry=observable_motion(h[None], head),
        projected_centered=center(after).tolist(),
        projected_answer=options[int(after.argmax())],
        clipped=bool(scale[0] < 1),
        relative_norm=float(np.linalg.norm(diff) / max(1e-15, np.linalg.norm(h[0]))),
        max_score_error=float(abs(center(after) - center(scores)).max()),
    )
