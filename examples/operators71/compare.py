"""Independent models on the same teaching triples. No end-to-end claims from cached timing."""

import time, sys, json
from pathlib import Path
import numpy as np
from design import bundle, labels, check, read
from origami.evolve.operator71 import _fit, _predict, _ridge, _blocks, _pad

TAGS = ("00", "01", "10", "11", "wic")
SEED = 71173


def candidates(task):
    strengths = (0.001, 0.08, 1.0)
    return dict(
        operator=[
            dict(rank=r, ridge=d, shrink=s, aligned=task == "wic", refine=f)
            for f in (0, 3)
            for r in (1, 3, 8)
            for d in strengths
            for s in (0.015, 1.0)
        ],
        additive=[dict(ridge=d) for d in (1e-5, 0.001, 0.01, 0.08, 1.0, 10.0)],
        product=[
            dict(ridge=d, main=a)
            for a in (False, True)
            for d in (1e-4, 0.001, 0.01, 0.1, 1.0, 10.0)
        ],
        raw=[
            dict(ridge=d, main=a)
            for a in (False, True)
            for d in (1e-4, 0.001, 0.01, 0.1, 1.0, 10.0)
        ],
        rbf=[dict(ridge=d, gamma=g) for d in strengths for g in (0.1, 0.5, 2.0, 8.0)],
        factor=[
            dict(width=w, epochs=e, wd=d)
            for w in (3, 4, 6, 8, 12, 24)
            for e in (20, 70, 150)
            for d in (0.001, 0.1)
        ],
        mlp=[
            dict(width=w, epochs=e, wd=d)
            for w in (48, 128)
            for e in (20, 70)
            for d in (0.001, 0.1)
        ],
        **(
            dict(pair=[dict(raw=q, ridge=d) for q in (False, True) for d in strengths])
            if task == "wic"
            else {}
        ),
    )


def direct(q, keys):
    a = q.astype("d")
    b = keys.astype("d")
    return np.einsum(
        "nd,nkd->nk", a, b / np.linalg.norm(b, axis=2, keepdims=True)
    ).argmax(1)


def grams(a, b, raw=False):
    out = []
    for k in ("raw1", "raw2") if raw else ("x", "z"):
        x = a[k]
        z = b[k]
        mu = x.mean(0)

        def unit(t):
            t = t - mu
            return t / np.maximum(1e-9, np.linalg.norm(t, axis=1, keepdims=True))

        u = unit(x)
        v = unit(z)
        out.append((u @ u.T).astype("d"))
        out.append((v @ u.T).astype("d"))
    return out


def dual(gram, test, y, ridge):
    mean = gram.mean(0)
    g = gram - mean[None, :] - mean[:, None] + mean.mean()
    g.flat[:: len(g) + 1] += max(1e-9, ridge * g.trace() / len(g))
    center = y.mean(0)
    return center + (
        test - test.mean(1, keepdims=True) - mean[None, :] + mean.mean()
    ) @ np.linalg.solve(g, y - center)


def train(kind, opt, a, b, y, cache):
    x, z = a["x"].astype("d"), a["z"].astype("d")
    l, r = b["x"].astype("d"), b["z"].astype("d")
    y = y.astype("d")
    if kind == "operator":
        state, info = _fit(x, z, y, **opt)
        return _predict(state, l, r), state, info
    if kind in ("product", "raw", "rbf"):
        raw = kind == "raw"
        if raw not in cache:
            cache[raw] = grams(a, b, raw)
        p, u, q, v = cache[raw]

        def kernel(s, t):
            if kind == "rbf":
                return np.exp(opt["gamma"] * (s + t - 2))
            return s * t + (s + t if opt["main"] else 0.0)

        pred = dual(kernel(p, q), kernel(u, v), y, opt["ridge"])
    elif kind == "additive":
        w, c = _ridge(np.column_stack([x, z]), y, opt["ridge"])
        pred = np.column_stack([l, r]) @ w + c
    elif kind == "pair":

        def blocks(s):
            v, w = (s["raw1"], s["raw2"]) if opt["raw"] else (s["x"], s["z"])
            v = v.astype("d")
            w = w.astype("d")
            return [v * w, abs(v - w), np.sum(v * w, axis=1, keepdims=True)]

        gram = np.zeros((len(x), len(x)))
        test = np.zeros((len(l), len(x)))
        for left, right in zip(blocks(a), blocks(b)):
            m = left.mean(0)
            scale = 1e-9 + np.var(left, axis=0).sum()
            gram += (left - m) @ (left - m).T / scale
            test += (right - m) @ (left - m).T / scale
        pred = dual(gram, test, y, opt["ridge"])
    elif kind in ("mlp", "factor"):
        import torch
        from torch import nn

        torch.set_num_threads(1)
        torch.manual_seed(SEED)
        t = torch.tensor(np.column_stack([x, z]), dtype=torch.float32)
        te = torch.tensor(np.column_stack([l, r]), dtype=torch.float32)
        mu, sd = t.mean(0), t.std(0).clamp(min=1e-4)
        goal = torch.tensor(y, dtype=torch.float32)
        net = nn.Sequential(
            nn.Linear(t.shape[1], opt["width"]),
            nn.GELU(),
            nn.Linear(opt["width"], goal.shape[1]),
        )
        if kind == "factor":

            class Factor(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.left = nn.Linear(x.shape[1], opt["width"])
                    self.right = nn.Linear(z.shape[1], opt["width"])
                    self.head = nn.Linear(opt["width"] ** 2 + t.shape[1], goal.shape[1])

                def forward(self, u):
                    h, j = u.chunk(2, dim=1)
                    products = self.left(h)[:, :, None] * self.right(j)[:, None, :]
                    return self.head(torch.cat((u, products.flatten(1)), dim=1))

            net = Factor()
        adam = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=opt["wd"])
        for _ in range(opt["epochs"]):
            for j in torch.randperm(len(t)).split(128):
                adam.zero_grad()
                loss = (net((t[j] - mu) / sd) - goal[j]).square().mean()
                loss.backward()
                adam.step()
        with torch.no_grad():
            pred = net((te - mu) / sd).numpy()
    else:
        raise ValueError(kind)
    return pred, None, None


def control(a, b, y, state, opt):
    # Use the same ridge solve with unsupervised axes at the selected rank.
    out = dict(state)
    for view, name, center in [("x", "left", "x0"), ("z", "right", "z0")]:
        x = a[view] - state[center]
        d, v = np.linalg.eigh(x.T @ x / len(x))
        n = state[name].shape[1]
        out[name] = v[:, ::-1][:, :n] / np.sqrt(d[::-1][:n] + opt["shrink"] * d[-1])
    d = _blocks(out, a["x"], a["z"])
    i = a["x"].shape[1]
    sizes = [i, i, out["left"].shape[1] * out["right"].shape[1]]
    if opt["aligned"]:
        sizes.extend([i, i, 1])
    div = np.concatenate(
        [
            np.full(v.shape[1], max(1e-7, np.sqrt(np.var(v, axis=0).sum())))
            for v in np.split(d, np.cumsum(sizes)[:-1], axis=1)
        ]
    )
    w, c = _ridge(d / div, y, opt["ridge"])
    out.update(w=w / div[:, None], offset=c)
    return _predict(out, b["x"], b["z"])


def prepare(root, path, tag, part):
    a = bundle(root, path, tag, "train")
    b = bundle(root, path, tag, part)
    t = labels(root, tag, "train")
    return a, b, a["keys"][np.arange(len(t)), t].astype("d")


def tune(root, path, folder):
    folder.mkdir(exist_ok=False, parents=True)
    records = {}
    for task, tags in [("grid", TAGS[:-1]), ("wic", TAGS[-1:])]:
        opts = candidates(task)
        trials = {kind: [[] for opt in configs] for kind, configs in opts.items()}
        for tag in tags:
            a, b, y = prepare(root, path, tag, "dev")
            answers = labels(root, tag, "dev")
            cache = {}
            for kind, configs in opts.items():
                for idx, opt in enumerate(configs):
                    t = time.perf_counter()
                    pred, _, _ = train(kind, opt, a, b, y, cache)
                    assert np.isfinite(pred).all()
                    ids = direct(pred, b["keys"])
                    trials[kind][idx].append(
                        dict(
                            tag=tag,
                            correct=int(sum(answers == ids)),
                            n=len(ids),
                            seconds=time.perf_counter() - t,
                            predictions=ids.tolist(),
                        )
                    )
            print(tag, flush=True)
        summary = {}
        for kind, choices in trials.items():
            scores = [sum(c["correct"] for c in runs) for runs in choices]
            best = int(np.argmax(scores))
            summary[kind] = dict(
                option=opts[kind][best],
                score=scores[best],
                n=sum(c["n"] for c in choices[best]),
            )
        rival = max(
            [k for k in opts if k != "operator"], key=lambda k: summary[k]["score"]
        )
        records[task] = dict(selected=summary, rival=rival, trials=trials, configs=opts)
        print(path.name, task, summary, rival, flush=True)
    (folder / "development.json").write_text(json.dumps(records, allow_nan=False))


def evaluate(root, path, folder):
    development = read(folder, "development")
    for tag in TAGS:
        sel = development["wic" if tag == "wic" else "grid"]
        a, b, y = prepare(root, path, tag, "test")
        preds = {}
        timing = {}
        cache = {}
        for kind, row in sel["selected"].items():
            t = time.perf_counter()
            pred, state, info = train(kind, row["option"], a, b, y, cache)
            timing[kind] = time.perf_counter() - t
            preds[kind] = pred
            if kind == "operator":
                core, book, opts = state, info, row["option"]
        t = time.perf_counter()
        preds["pca"] = control(a, b, y, core, opts)
        shuffled, _ = _fit(
            a["x"], a["z"], y[np.random.default_rng(SEED).permutation(len(y))], **opts
        )
        preds["shuffled"] = _predict(shuffled, b["x"], b["z"])
        preds["no_interaction"] = _predict(core, b["x"], b["z"], False)
        for k in ("x", "z"):
            inp = [
                np.broadcast_to(core[v + "0"], b[v].shape) if v == k else b[v]
                for v in ("x", "z")
            ]
            preds["no_" + k] = _predict(core, *inp)
        timing["controls"] = time.perf_counter() - t
        preds["selected"] = preds[sel["rival"]]
        assert all(np.isfinite(x).all() for x in preds.values())
        np.savez(folder / (tag + "-pred.npz"), **preds, keys=b["keys"])
        np.savez(folder / (tag + "-weights.npz"), **core)
        (folder / (tag + "-fit.json")).write_text(
            json.dumps(dict(about=book, rival=sel["rival"], seconds=timing))
        )
        print(tag, flush=True)


if __name__ == "__main__":
    stage, root, source, dest = sys.argv[1:]
    assert stage in ("develop", "test")
    check(Path(root))
    for model in ["qwen", "smol"]:
        (tune if stage == "develop" else evaluate)(
            Path(root), Path(source) / model, Path(dest) / model
        )
