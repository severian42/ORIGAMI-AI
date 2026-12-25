"""Equal teaching data, including a second implementation of the same program prior."""

import argparse, time, random
from pathlib import Path
from itertools import product
import numpy as np
from worlds import read, write, sha, records, SYMBOLS, TASKS
from origami.evolve.dynamics import discover_dynamics, _learn


def split(path, key):
    return read(path / (key + ".json")), read(path / (key + ".truth"))


def panels(path):
    return dict(
        verification=records(*split(path, "verify")),
        protected=records(*split(path, "protect")),
    )


def rank(pred, y):
    good = np.array(pred) == y
    return [int(good.reshape(-1, 2).all(1).sum()), int(good.sum())]


def select(trials, d, y):
    table = []
    for desc, f in trials:
        table.append(dict(recipe=desc, score=rank(f(d), y)))
    best = max(range(len(table)), key=lambda i: table[i]["score"])
    return trials[best][1], dict(choice=table[best], trials=table)


def conventional(w, y):
    # Standard constraint satisfaction. Enumerate the same finite prior
    # independently and choose the first compatible solution. No certificate.
    ops = []
    for u, v, t, b, a in product((-1, 1), (-1, 1), (0, 1), (-1, 0, 1), (-1, 0, 1)):
        ops.append([[u * (1 - t), u * t, a], [v * t, v * (1 - t), b], [0, 0, 1]])
    ops = np.array(ops, np.int16)
    grid = np.indices((72,) * 3, dtype=np.int16).reshape(3, -1).T
    for backward in [False, True]:
        pool = grid
        for s, target in zip(w, y):
            state = np.zeros((len(pool), 3), np.int16)
            state[:, 2] = 1
            for token in s[::-1] if backward else s:
                state = np.einsum("bij,bj->bi", ops[pool[:, token]], state)
            pool = pool[(state[:, 0] > 0) == target]
            if not len(pool):
                break
        if len(pool):
            matrices = ops[pool[0]]

            def predict(rows):
                out = []
                for s in rows:
                    v = np.array([0, 0, 1])
                    for i in s[::-1] if backward else s:
                        v = matrices[i] @ v
                    out.append(int(v[0] > 0))
                return out

            return predict, dict(backward=backward, matrices=matrices.tolist())
    raise ValueError("No program in class")


def hankel(w, y, d, t):
    prefix = [s for n in range(3) for s in product(range(3), repeat=n)]
    labels = dict(zip(map(tuple, w), y))

    def block(mid):
        return np.array(
            [[2 * labels[p + mid + s] - 1 for s in prefix] for p in prefix], float
        )

    h = block(())
    u, s, v = np.linalg.svd(h, full_matrices=False)

    def model(r, lam):
        scale = np.sqrt(s[:r] + lam)
        a = u[:, :r] / scale
        b = v[:r, :].T / scale
        init = h[0] @ b
        end = a.T @ h[:, 0]
        acts = [a.T @ block((i,)) @ b for i in range(3)]

        def readout(rows):
            out = []
            for word in rows:
                x = init
                for token in word:
                    x = x @ acts[token]
                out.append(int(x @ end > 0))
            return out

        return readout

    return select(
        [
            ([r, lam], model(r, lam))
            for r in range(1, 1 + int((s > 1e-8).sum()))
            for lam in (0.0, 0.05, 0.3, 1.0)
        ],
        d,
        t,
    )


def design(w, mode):
    a = np.zeros((len(w), 39 + (30 if mode == "position" else 0)))
    for j, seq in enumerate(w):
        for k, v in enumerate(seq):
            a[j, v] += 1
            if mode == "bag":
                continue
            if k > 0:
                a[j, 3 + 3 * seq[k - 1] + v] += 1
            if k > 1:
                a[j, 12 + 9 * seq[k - 2] + 3 * seq[k - 1] + v] += 1
            if mode == "position":
                a[j, 39 + 3 * int(5 * k / len(seq)) + v] += 1
                if k < 5:
                    a[j, 54 + 3 * k + v] += 1
    return np.column_stack(
        [a / np.maximum(1, np.linalg.norm(a, axis=1, keepdims=True)), np.ones(len(a))]
    )


def ridge(w, y, d, t, bag=False):
    def fit(mode, degree, lam):
        x = design(w, mode)
        alpha = np.linalg.solve(
            (x @ x.T) ** degree + lam * np.eye(len(x)), 2 * np.array(y) - 1
        )
        return lambda seq: (((design(seq, mode) @ x.T) ** degree) @ alpha > 0).astype(
            int
        )

    return select(
        [
            ([m, i, l], fit(m, i, l))
            for m in (("bag",) if bag else ("grams", "position"))
            for i in (1, 2, 3)
            for l in (0.001, 0.1, 1.0)
        ],
        d,
        t,
    )


def neural(w, y, d, t, kind):
    import torch
    from torch import nn
    import torch.nn.functional as F

    torch.set_num_threads(1)

    def encode(rows, reverse):
        x = np.full((len(rows), 1 + max(map(len, rows))), 3)
        for j, seq in enumerate(rows):
            x[j, : len(seq)] = seq[::-1] if reverse else seq
        return torch.tensor(x), torch.tensor(list(map(len, rows)))

    class Net(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.start = nn.Parameter(torch.randn(n) * 0.1)
            self.end = nn.Linear(n, 1)
            if kind == "gru":
                self.rnn = nn.GRU(3, n, batch_first=True)
            else:
                self.maps = nn.Parameter(
                    torch.eye(n).repeat(3, 1, 1) * 0.8
                    + torch.randn(3, n, n) * (0.45 / n**0.5)
                )
                self.b = nn.Parameter(torch.randn(3, n) * 0.1)

        def forward(self, data):
            x, length = data
            h = self.start.expand(len(x), -1)
            if kind == "gru":
                z, _ = self.rnn(
                    F.one_hot(x, 4)[:, :, :3].float(), h.unsqueeze(0).contiguous()
                )
                path = torch.cat([h[:, None, :], z], dim=1)
                h = path[torch.arange(len(x)), length]
            else:
                for idx in x.T[:-1]:
                    a = idx.clamp(max=2)
                    v = (self.maps[a] @ h[..., None]).squeeze(-1) + self.b[a]
                    h = torch.where((idx < 3)[:, None], v, h)
            return self.end(h)[:, 0]

    targets = torch.tensor(y, dtype=torch.float)
    options = []
    top = None
    for n, lr, rev in product(
        (24, 64) if kind == "gru" else (2, 6), (0.01, 0.04), (False, True)
    ):
        torch.manual_seed(390)
        model = Net(n)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.001)
        train = encode(w, rev)
        dev = encode(d, rev)
        for i in range(1, 301):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(train), targets)
            if not torch.isfinite(loss):
                raise ArithmeticError("Invalid optimizer")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if i not in (25, 50, 100, 200, 300):
                continue
            with torch.no_grad():
                pred = model(dev) > 0
                score = rank(pred.int().numpy(), t)
                row = dict(
                    recipe=[n, lr, rev, i],
                    score=score,
                    train=int(((model(train) > 0) == targets).sum()),
                )
                options.append(row)
                if top is None or score > top["score"]:
                    top = row
                    state = {k: v.clone() for k, v in model.state_dict().items()}
    n, _, rev, _ = top["recipe"]
    best = Net(n)
    best.load_state_dict(state)

    @torch.no_grad()
    def predict(rows):
        z = best(encode(rows, rev))
        if not torch.isfinite(z).all():
            raise ArithmeticError("Divergent")
        return (z > 0).int().tolist()

    return predict, dict(choice=top, trials=options)


def run(root, out):
    out.mkdir(exist_ok=False)
    for task in (*TASKS, "overwrite"):
        path = root / task
        w, y = split(path, "train")
        started = time.perf_counter()
        rec = discover_dynamics(SYMBOLS, observations=records(w, y), **panels(path))
        elapsed = time.perf_counter() - started
        rec.verify()
        write(out / (task + "_discovery.json"), rec.report)
        if task == "overwrite":
            if rec.accepted:
                raise ValueError("Failed negative control")
            continue
        d, t = split(path, "dev")

        def apply(rows, order=SYMBOLS):
            return [rec.predict([order[i] for i in seq])["answer"] for seq in rows]

        assert rec.accepted

        def fit(arm):
            if arm == "receiver":
                return apply, dict(queries=rec.report["checks"])
            if arm == "permuted":
                return (
                    lambda rows: apply(rows, (SYMBOLS[0], SYMBOLS[2], SYMBOLS[1])),
                    {},
                )
            if arm == "constraint":
                return conventional(w, y)
            if arm == "spectral":
                return hankel(w, y, d, t)
            if arm in ("ridge", "bag"):
                return ridge(w, y, d, t, arm == "bag")
            return neural(w, y, d, t, arm)

        for arm in (
            "receiver",
            "constraint",
            "permuted",
            "bag",
            "ridge",
            "spectral",
            "affine",
            "gru",
        ):
            start = time.perf_counter()
            fn, info = fit(arm)
            info.update(
                seconds=elapsed if arm == "receiver" else time.perf_counter() - start,
                dev=rank(fn(d), t),
            )
            pred = {}
            for name in ("near", "far", "protect", "verify"):
                inputs = read(path / (name + ".json"))
                tic = time.perf_counter()
                pred[name] = dict(
                    y=np.asarray(fn(inputs)).tolist(), seconds=time.perf_counter() - tic
                )
                if arm == "permuted":
                    assert (
                        apply(inputs)
                        == read(out / (task + "_receiver.json"))["pred"][name]["y"]
                    )
            write(out / (task + "_" + arm + ".json"), dict(fit=info, pred=pred))
            print(task, arm, round(info["seconds"], 2), info["dev"], flush=True)
    write(out / "seal.json", {p.name: sha(p) for p in out.glob("*.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.root, a.out)
