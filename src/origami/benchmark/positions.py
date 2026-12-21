"""Exploratory ARC robustness replay. Keep it separate from original selection and scores."""

import argparse
import gc
from pathlib import Path
from time import perf_counter
import numpy as np
from .panel import batches
from .convergence import limited_mlx, network, work, charge, write, read_json, digest
from .trial import verify_run, locked, location, effects
from .science import SCIENCE_PINS, prepare_science, science_rows, arc_input


def by_position(logits):
    """Every option occupies each position once. Reindex by option, then by letter."""
    z = np.asarray(logits, float)
    if (
        z.ndim != 3
        or z.shape[1] != z.shape[2]
        or not 2 <= z.shape[1] <= 5
        or not np.isfinite(z).all()
    ):
        raise ValueError("Expected full cyclic scores for each question")
    k = z.shape[1]
    i = np.arange(k)
    # In order r, position j contains original choice (r+j) mod k.
    v = z - z.mean(axis=-1, keepdims=True)
    return v[:, (i[:, None] - i[None, :]) % k, i]


def replay_positions(inputs, output, destination):
    root, out, cfg, _ = verify_run(inputs, output)
    locked(out)
    prepare_science(root)
    dest = Path(destination)
    if read_json(out / "science.json")["lock"] != digest(out / "decisions.json"):
        raise ValueError("Require a matching completed science run")
    dest.mkdir(parents=True, mode=0o700, exist_ok=False)
    return limited_mlx(_positions)(root, out, cfg, dest, backend=cfg["backend"])


def _positions(root, out, cfg, dest, *, backend):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(root / "model/tokenizer.json"))
    ids = np.array(
        [tok.encode("Answer: " + x, add_special_tokens=False).ids[-1] for x in "ABCDE"],
        np.int32,
    )
    names = ["mean", *list("ABCDE")]
    problems = [r for t in SCIENCE_PINS for r in science_rows(root, t)]
    results = {}
    counts = {}
    for arm in ("ce", "joint"):
        original = read_json(out / "science" / (arm + ".json"))["predictions"]
        start = perf_counter()
        net = network(location(root, out, arm), arm, cfg, ids)
        head = net.weights().astype(float)
        cost = work()
        results[arm] = {}
        for orientation in ("original", "reversed"):
            print(arm, orientation, flush=True)
            items = []
            for r in problems:
                choices = r["choices"]["text"]
                if orientation == "reversed":
                    choices = choices[::-1]
                items.append(
                    arc_input(
                        tok, dict(question=r["question"], choices=dict(text=choices))
                    )
                )
            votes = {m: np.full(len(items), -1) for m in names}
            for group, x, at in batches(items, cfg["budget"]):
                k = len(items[group[0]])
                h = net.read(x, at).reshape(len(group), k, -1)
                charge(cost, x, at)
                z = h.astype(float) @ head[:k].T
                positioned = by_position(z)
                scores = {
                    "mean": positioned.mean(-1),
                    **{
                        letter: positioned[:, :, j]
                        for j, letter in enumerate("ABCDE"[:k])
                    },
                }
                for name, v in scores.items():
                    answer = v.argmax(1)
                    votes[name][group] = (
                        answer if orientation == "original" else k - 1 - answer
                    )
            if orientation == "original":
                for name, key in [("mean", "mean"), ("A", "native_A")]:
                    if not np.array_equal(votes[name], original[key]):
                        raise ArithmeticError(
                            "Original predictions changed. Check numerical precision."
                        )
            results[arm][orientation] = votes
            write(
                dest / (arm + "-" + orientation + ".json"),
                {m: z.tolist() for m, z in votes.items()},
            )
        del net
        gc.collect()
        cost["seconds"] = perf_counter() - start
        counts[arm] = cost

    summary = {}
    offset = 0
    for i, t in enumerate(SCIENCE_PINS):
        rows = science_rows(root, t, blind=False)
        truth = np.array([r["choices"]["label"].index(r["answerKey"]) for r in rows])
        indices = np.arange(offset, offset + len(rows))
        offset += len(rows)
        summary[t] = {}
        for j, name in enumerate(names):
            keep = np.array([len(r["choices"]["text"]) >= j for r in rows])
            if not keep.any():
                continue
            ix = indices[keep]
            y = truth[keep]
            groups = np.unique(
                np.array([" ".join(r["question"].casefold().split()) for r in rows])[
                    keep
                ],
                return_inverse=True,
            )[1]
            stats = {"n": len(ix)}
            for a, b in results.items():
                p, q = b["original"][name][ix], b["reversed"][name][ix]
                if min(p.min(), q.min()) < 0:
                    raise ValueError("Missing prediction")
                stats[a] = dict(
                    original=int(sum(p == y)),
                    reversed=int(sum(q == y)),
                    changed=int(sum(p != q)),
                    both_correct=int(sum((p == y) & (q == y))),
                )
            if name in ("mean", "A"):
                stats["paired"] = {
                    o: effects(
                        y,
                        results["joint"][o][name][ix],
                        results["ce"][o][name][ix],
                        groups,
                        cfg["seed"] + 80 + i,
                    )[0]
                    for o in ("original", "reversed")
                }
            summary[t][name] = stats
    report = dict(
        exploratory=True,
        lock=digest(out / "decisions.json"),
        scores=summary,
        costs=counts,
    )
    write(dest / "positions.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    replay_positions(args.inputs, args.run, args.destination)
    print(args.destination / "positions.json")


class ChoiceSession:
    """Explore new multiple-choice questions on a local trained panel checkpoint.

    Reports competing perspectives without choosing a winner from validation data.
    """

    def __init__(self, output, *, backend, arm="joint", device="auto"):
        from tokenizers import Tokenizer
        from .panel import ARMS

        out = Path(output)
        locked(out)
        if backend not in ("torch", "mlx") or arm not in ARMS:
            raise ValueError("Choose a trained arm and torch or mlx")
        info = read_json(out / "trained.json")
        if (
            not info["converged"]
            or digest(out / arm / "work.json") != info["logs"][arm]
        ):
            raise ValueError("Require intact converged run")
        path = location(None, out, arm)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        ids = np.array(
            [
                self.tokenizer.encode("Answer: " + c, add_special_tokens=False).ids[-1]
                for c in "ABCDE"
            ],
            np.int32,
        )
        self.net = network(
            path, arm, dict(backend=backend, lr=1.0e-5, device=device), ids
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.net = None

    def compare(self, question, choices):
        if self.net is None:
            raise RuntimeError("Session is closed")
        if (
            not isinstance(choices, (tuple, list))
            or not 3 <= len(choices) <= 5
            or any(
                not isinstance(s, str) or not s.strip() or len(s) > 4096
                for s in (question, *choices)
            )
            or len(set(s.casefold().strip() for s in choices)) != len(choices)
        ):
            raise ValueError("Provide one question and three to five distinct answers")
        start = perf_counter()
        choices = list(choices)
        items = arc_input(
            self.tokenizer, {"question": question, "choices": {"text": choices}}
        )
        _, tokens, last = next(batches([items], budget=2560))
        states = self.net.read(tokens, last).astype(float)
        logits = states @ self.net.weights()[: len(choices)].T
        by_slot = by_position(logits[None])[0]
        avg = by_slot.mean(1)
        return dict(
            first=choices[int(logits[0].argmax())],
            mean=choices[int(avg.argmax())],
            by_letter={k: choices[int(v.argmax())] for k, v in zip("ABCDE", by_slot.T)},
            options=choices,
            centered_scores=by_slot.tolist(),
            views=len(items),
            tokens=int((last + 1).sum()),
            seconds=perf_counter() - start,
        )


if __name__ == "__main__":
    main()
