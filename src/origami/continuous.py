"""Experimental persistent training for the 0.2 studies. One session owns one task."""

import hashlib
import json
import os
import resource
import tempfile
import time
from pathlib import Path

import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Session:
    def __init__(self, task, seed=42, *, fast_probe=False):
        self.task = task
        self.seed = seed
        self.step = 0
        self.history = []
        self.rng = [
            np.random.default_rng([seed, i]) for i in range(len(task.sizes) + 1)
        ]
        self.queues = [[] for _ in task.sizes]
        self.language = hasattr(task, "torch")
        if self.language:
            torch = task.torch
            task.train([1] * len(task.sizes), 0, seed)
            self.opt = torch.optim.AdamW(task.params, lr=task.lr, weight_decay=0.0)
            identity = [
                task.info,
                task.eval_batch,
                [
                    hashlib.sha256(w.cpu().numpy().tobytes()).hexdigest()
                    for w in task.start
                ],
            ]
        else:
            task.train([1] * len(task.sizes), 0, seed)
            identity = [
                task.info,
                [
                    (str(a.dtype), a.shape, hashlib.sha256(a.tobytes()).hexdigest())
                    for split in task.data.values()
                    for a in split
                ],
            ]
        self.probe = None
        if fast_probe:
            if not self.language:
                raise ValueError("Fast probe requires a language model")
            from .probe import label_probe

            self.probe = label_probe(task)
            identity.append("label-only-v1")
        self.key = digest([2, identity, seed, task.sources, task.skills])

    def sync(self):
        if self.language and self.task.device == "mps":
            self.task.torch.mps.synchronize()

    def _draw(self, counts):
        batch = []
        for i, n in enumerate(counts):
            q = self.queues[i]
            while len(q) < n:
                q.extend(self.rng[i].permutation(self.task.sizes[i]).tolist())
            batch.extend((i, q.pop()) for _ in range(n))
        self.rng[-1].shuffle(batch)
        return batch

    def window(self, counts, steps):
        if (
            len(counts) != len(self.queues)
            or any(type(x) != int or x < 0 for x in counts)
            or sum(counts) == 0
            or type(steps) != int
            or steps < 1
        ):
            raise ValueError("Invalid counts or steps")
        t = self.task
        self.sync()
        start = time.perf_counter()
        draws = []
        losses = []
        total = labels = 0
        if self.language:
            t.model.train()
        for _ in range(steps):
            batch = self._draw(counts)
            draws.append(batch)
            rows = [t.pool[i][j] for i, j in batch]
            if self.language:
                total += sum(len(x) for x, p in rows)
                labels += sum(len(x) - p for x, p in rows)
                self.opt.zero_grad(set_to_none=True)
                loss = t.loss(rows).mean()
                if not t.torch.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                loss.backward()
                t.torch.nn.utils.clip_grad_norm_(t.params, 1.0, error_if_nonfinite=True)
                self.opt.step()
                losses.append(float(loss.detach()))
            else:
                x, y, _ = t.data["train"]
                a = x[rows]
                logits = a @ t.W
                idx = (np.arange(len(rows)), y[rows])
                losses.append(
                    float((np.logaddexp.reduce(logits, axis=1) - logits[idx]).mean())
                )
                p = np.exp(logits - logits.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                p[idx] -= 1
                t.W -= t.lr * (a.T @ p) / len(rows)
            self.step += 1
        self.sync()
        return dict(
            step=self.step,
            counts=list(counts),
            examples=steps * sum(counts),
            tokens=total,
            supervised=labels,
            train_s=time.perf_counter() - start,
            losses=losses,
            draws=[digest(b) for b in draws],
            rss_high=resource.getrusage(0).ru_maxrss,
        )

    def measure(self, split="probe"):
        t = self.task
        self.sync()
        start = time.perf_counter()
        if self.probe is not None and split == "probe":
            rows = [row for skill in t.skills for row in t.val["probe"][skill]]
            result = dict(
                label=self.probe().tolist(),
                examples=len(rows),
                tokens=sum(len(x) for x, p in rows),
                supervised=len(rows),
            )
        elif self.language:
            result = _completion_metrics(t, split)
        else:
            result = dict(loss=list(t.evaluate(split).values()))
        self.sync()
        result["eval_s"] = time.perf_counter() - start
        return result

    def save(self, path):
        path = Path(path)
        state = dict(
            key=self.key,
            step=self.step,
            history=self.history,
            queues=self.queues,
            streams=[g.bit_generator.state for g in self.rng],
        )
        t = self.task
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            if self.language:
                torch = t.torch
                bundle = dict(
                    metadata=json.dumps(state),
                    optimizer=self.opt.state_dict(),
                    weights=[p.detach().cpu() for p in t.params],
                    cpu=torch.get_rng_state(),
                )
                if t.device == "mps":
                    bundle["mps"] = torch.mps.get_rng_state()
                if t.device == "cuda":
                    bundle["cuda"] = torch.cuda.get_rng_state()
                torch.save(bundle, tmp)
            else:
                with tmp.open("wb") as f:
                    np.savez(f, metadata=json.dumps(state), weights=t.W)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def resume(self, path):
        t = self.task
        if self.language:
            bundle = t.torch.load(path, map_location="cpu", weights_only=True)
        else:
            with np.load(path, allow_pickle=False) as f:
                bundle = dict(f)
        state = json.loads(str(bundle["metadata"]))
        if self.key != state["key"]:
            raise ValueError("Session seed, model, configuration or data mismatch")
        if self.language:
            with t.torch.no_grad():
                for p, v in zip(t.params, bundle["weights"], strict=True):
                    p.copy_(v)
            self.opt.load_state_dict(bundle["optimizer"])
            t.torch.set_rng_state(bundle["cpu"])
            if "mps" in bundle:
                t.torch.mps.set_rng_state(bundle["mps"])
            if "cuda" in bundle:
                t.torch.cuda.set_rng_state(bundle["cuda"])
        else:
            t.W = bundle["weights"]
        self.step = state["step"]
        self.history = state["history"]
        self.queues = state["queues"]
        for rng, s in zip(self.rng, state["streams"], strict=True):
            rng.bit_generator.state = s
        return self


def _completion_metrics(t, split):
    """Separate final EOS from all preceding completion tokens. Exact = greedy label sequence."""
    torch = t.torch
    t.model.eval()
    out = dict(
        loss=[], label=[], eos=[], accuracy=[], examples=0, tokens=0, supervised=0
    )
    with torch.no_grad():
        for skill in t.skills:
            rows = t.val[split][skill]
            metrics = []
            for i in range(0, len(rows), t.eval_batch):
                batch = rows[i : i + t.eval_batch]
                n = max(len(x) for x, p in batch)
                ids = torch.tensor(
                    [x + [t.pad] * (n - len(x)) for x, p in batch], device=t.device
                )
                pos = torch.arange(n, device=t.device)[None, :]
                lengths = torch.tensor([len(x) for x, p in batch], device=t.device)[
                    :, None
                ]
                logits = t.model(
                    input_ids=ids,
                    attention_mask=(pos < lengths).long(),
                    use_cache=False,
                ).logits
                prefixes = torch.tensor([p for x, p in batch], device=t.device)[:, None]
                live = (pos[:, 1:] >= prefixes) & (pos[:, 1:] < lengths)
                target = ids[:, 1:].masked_fill(~live, -100)
                ce = torch.nn.functional.cross_entropy(
                    logits[:, :-1].transpose(1, 2).float(),
                    target,
                    reduction="none",
                    ignore_index=-100,
                )
                label_mask = live & (pos[:, 1:] < lengths - 1)
                if any(len(x) - p < 2 for x, p in batch):
                    raise ValueError("Expected label tokens followed by EOS")
                correct = (
                    ((logits[:, :-1].argmax(-1) == target) | ~label_mask).all(1).float()
                )
                metrics.extend(
                    torch.stack(
                        [
                            ce.sum(1) / live.sum(1),
                            (ce * label_mask).sum(1) / label_mask.sum(1),
                            (ce * (live & ~label_mask)).sum(1),
                            correct,
                        ],
                        1,
                    ).unbind()
                )
                out["examples"] += len(batch)
                out["tokens"] += sum(len(x) for x, p in batch)
                out["supervised"] += sum(len(x) - p for x, p in batch)
            for name, value in zip(
                ("loss", "label", "eos", "accuracy"),
                torch.stack(metrics).mean(0).cpu().tolist(),
            ):
                out[name].append(value)
    return out
