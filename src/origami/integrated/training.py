"""Local LoRA training with common task measurements, adaptive pair loss and protected selection."""

from pathlib import Path
import json, math, time, hashlib
import numpy as np
from .memory import Memory
from .data import rows, render, distinct, identity
from .assessment import Report, Policy, grouped
from .chat import chat
from .runtime import digest
from .model import Model


def encode(model, r, policy):
    e = model.engine
    mem = Memory(r["documents"]) if r["documents"] else model.memory
    prompt = render(r, mem.retrieve(r["prompt"], policy.k, policy.method))
    if model.use_chat:
        if r["choices"]:
            prompt = (
                chat(
                    e.kind,
                    "Use the evidence and select the best answer. Give just the letter.\n"
                    + prompt.removesuffix("\nAnswer:"),
                )
                + "Answer:"
            )
        else:
            prompt = chat(e.kind, prompt)
    x = e.encode(prompt)
    y = [e.letters[r["answer"]]] if r["choices"] else e.encode(r["answer"])
    if not x or not y or len(x) + len(y) - 1 > e.max_length:
        raise ValueError(f'Check prompt, target or context size for {r["id"]}')
    return x + y[:-1], y


def collate(e, examples):
    # MLX vector attention on short inputs lacks a backward pass. Causal right
    # padding selects the full kernel. Padding positions are excluded from targets.
    length = max(32, max(len(x) for x, _ in examples))
    if length * len(examples) > 8192 or sum(len(y) for _, y in examples) > 2048:
        raise ValueError(
            "Reduce batch size or context. Limit 8192 input and 2048 target positions per batch"
        )
    x = e.mx.array([seq + [0] * (length - len(seq)) for seq, _ in examples])
    ix = [
        (j, i, t)
        for j, (seq, answers) in enumerate(examples)
        for i, t in zip(range(len(seq) - len(answers), len(seq)), answers)
    ]
    return (x, *(e.mx.array(v) for v in zip(*ix)))


def language_loss(e, m, x, which, at, y):
    h = m.model(x)[which, at]
    logits = m.model.embed_tokens.as_linear(h).astype(e.mx.float32)
    return logits, e.nn.losses.cross_entropy(logits, y)


def text_report(model, data, policy):
    """Full-vocabulary teacher-forced token NLL and exact greedy-prefix accuracy."""
    e = model.engine
    mx = e.mx
    if policy.views != 1:
        raise ValueError("Use a one-view policy for text evaluation")
    start = time.perf_counter()
    items = []
    total = 0
    padded = 0
    for i in range(0, len(data), min(e.batch, 4)):
        group = data[i : i + min(e.batch, 4)]
        inputs = [encode(model, r, policy) for r in group]
        x, w, a, y = collate(e, inputs)
        z, loss = language_loss(e, e.net, x, w, a, y)
        pred = mx.argmax(z, axis=1)
        e.sync(pred, loss)
        losses = np.asarray(loss)
        ids = np.asarray(pred)
        total += sum(len(s) for s, t in inputs)
        padded += x.size
        for j, (r, (_, target)) in enumerate(zip(group, inputs)):
            pos = np.asarray(w) == j
            nll = float(losses[pos].mean())
            if not math.isfinite(nll):
                raise FloatingPointError("Invalid loss")
            items.append(
                dict(
                    id=r["id"],
                    identity=identity(r),
                    group=r["group"],
                    skill=r["skill"],
                    correct=ids[pos].tolist() == target,
                    choices=[],
                    target=target,
                    selected=ids[pos].tolist(),
                    nll=nll,
                    variation=0.0,
                    stable=True,
                    drift=0.0,
                )
            )
    return Report(
        policy,
        items,
        dict(
            total=time.perf_counter() - start,
            positions=total,
            padded=padded,
            passes=len(items),
            mode="teacher_forced",
        ),
    )


def batches(data, steps, batch_size, seed):
    rng = np.random.default_rng(seed)
    clusters = list(grouped(range(len(data)), [r["group"] for r in data]).values())
    if max(map(len, clusters)) > batch_size:
        raise ValueError("Batch must fit the largest group")
    queue = []
    for _ in range(steps):
        if not queue:
            queue = rng.permutation(len(clusters)).tolist()
        pack = []
        while queue and len(pack) + len(clusters[queue[0]]) <= batch_size:
            pack.extend(clusters[queue.pop(0)])
        yield pack


def pair_indices(batch, broken):
    left = []
    right = []
    for group in grouped(range(len(batch)), [r["group"] for r in batch]).values():
        for j in group[1:]:
            if (
                batch[group[0]]["choices"]
                and batch[group[0]]["choices"] == batch[j]["choices"]
            ):
                left.append(group[0])
                right.append(j)
    # Permute correspondence while retaining the original target contrasts.
    return left, right, [(i + 1) % len(batch) for i in right] if broken else right


def objective(e, method, weight, batch):
    mx = e.mx
    left, right, seen = pair_indices(batch, method == "broken")
    paired = method in ("relational", "broken") and left and weight > 0
    if paired:
        p, q = mx.array(left), mx.array(seen)
        first = mx.array([batch[i]["answer"] for i in left])
        second = mx.array([batch[i]["answer"] for i in right])
        order = mx.arange(len(left))
        valid = (
            mx.arange(8)[None, :]
            < mx.array([len(batch[i]["choices"]) for i in left])[:, None]
        )

    def f(m, x, which, at, y):
        z, ce = language_loss(e, m, x, which, at, y)
        aux = mx.array(0.0)
        if method == "hard":
            weights = mx.stop_gradient(mx.softmax(mx.minimum(ce, 8.0) * 0.45, axis=0))
            aux = (ce * weights).sum() - ce.mean()
        if paired:
            labels = z[:, mx.array(e.letters)]
            zp, zq = labels[p], labels[q]
            # Same answer should retain its distribution. For changed answers require
            # improvement of the true log-odds contrast as the evidence changes.
            delta = zp - zq
            gap = delta[order, first] - delta[order, second]
            pa = mx.softmax(mx.where(valid, zp, -1e9), axis=1)
            pb = mx.softmax(mx.where(valid, zq, -1e9), axis=1)
            aux = mx.where(
                first == second, ((pa - pb) ** 2).sum(1), mx.logaddexp(0.0, 2.0 - gap)
            ).mean()
        return ce.mean() + weight * aux, ce.mean(), aux

    return e.nn.value_and_grad(e.net, f)


def quality(report, protect, reference, max_harm):
    ok = all(
        report.skills[k]["accuracy"]
        >= reference.skills[k]["accuracy"] - max_harm - 1e-10
        for k in protect
    )
    focus = [v for k, v in report.skills.items() if k not in protect] or list(
        report.skills.values()
    )
    return ok, tuple(
        float(np.mean([v[k] for v in focus])) * (1 if k != "nll" else -1)
        for k in ("complete", "accuracy", "nll")
    )


class Trainer:
    def __init__(self, model):
        self.model = model
        self.report_data = None

    @classmethod
    def from_pretrained(cls, model, **kwargs):
        return cls(Model.from_pretrained(model, **kwargs))

    def report(self):
        if self.report_data is None:
            raise ValueError("Train first")
        return self.report_data

    def train(
        self,
        dataset,
        *,
        validation=None,
        out="origami-adapter",
        protect=(),
        steps=24,
        batch_size=8,
        rank=8,
        layers=4,
        seed=42,
        learning_rate=0.0004,
        method="auto",
        weight=0.35,
        relational_analysis=True,
        adaptive_training=True,
        max_harm=0.0,
        interval=8,
        policy=None,
    ):
        """Apply LoRA once. Select a checkpoint on independent validation, including step zero."""
        import mlx.optimizers as optim

        start = time.perf_counter()
        e = self.model.engine
        mx = e.mx
        if e.adapter is not None:
            raise ValueError("Start from a frozen base")
        if not (
            steps > 0
            and batch_size >= 1
            and interval >= 1
            and 0 < learning_rate < 1
            and 0 <= weight <= 5
            and 0 <= max_harm <= 1
        ):
            raise ValueError("Invalid training settings")
        data = rows(dataset)
        if validation is None:
            if protect:
                raise ValueError(
                    "Supply independent validation examples of every protected skill"
                )
            groups = sorted({r["group"] for r in data})
            if len(groups) < 5:
                raise ValueError(
                    "Provide validation or at least five independent groups"
                )
            held = set(
                np.random.default_rng(seed).permutation(groups)[
                    : max(1, len(groups) // 5)
                ]
            )
            valid = [r for r in data if r["group"] in held]
            data = [r for r in data if r["group"] not in held]
        else:
            valid = rows(validation)
        distinct(data, valid)
        if len({bool(r["choices"]) for r in data + valid}) != 1:
            raise ValueError("Use all choice or all text rows")
        if set(protect) - {r["skill"] for r in valid}:
            raise ValueError("Missing protected skills in validation")
        pairs = bool(pair_indices(data, False)[0])
        if method == "auto":
            method = (
                "relational"
                if pairs and relational_analysis
                else "hard" if adaptive_training else "ce"
            )
        if method not in ("ce", "hard", "relational", "broken"):
            raise ValueError("Unknown objective")
        if method in ("relational", "broken") and not pairs:
            raise ValueError("Supply grouped examples with aligned choices")
        pol = policy or Policy("full", 3, 1, "native")
        if pol.views != 1:
            raise ValueError("Use a single-view training policy")
        raw = [encode(self.model, r, pol) for r in data]
        schedule = list(batches(data, steps, batch_size, seed))
        dest = Path(out)
        dest.mkdir(parents=True, exist_ok=False)
        info = dict(
            base=e.fingerprint,
            config=dict(rank=rank, layers=layers, seed=seed),
            method=method,
            learning_rate=learning_rate,
            steps=steps,
            interval=interval,
            weight=weight,
            batch_size=batch_size,
            policy=pol.name,
            protect=list(protect),
            max_harm=max_harm,
            adaptive=adaptive_training,
            chat=self.model.use_chat,
            relational_analysis=relational_analysis,
            splits=[
                hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
                for d in (data, valid)
            ],
        )
        e.attach(rank, layers, seed)
        try:
            ref = self.model.analyze(valid, policy=pol)
            best = e.snapshot()
            _, metric = quality(ref, protect, ref, max_harm)
            best_step = 0
            monitor = [dict(step=0, skills=ref.skills, ok=True, selected=True)]
            log = []
            mass = weight if method != "ce" else 0.0
            opt = optim.AdamW(learning_rate=learning_rate, weight_decay=0.01)
            calc = time.perf_counter()
            for step, indices in enumerate(schedule, 1):
                mini = [data[j] for j in indices]
                x, w, a, y = collate(e, [raw[j] for j in indices])
                fn = objective(e, method, mass, mini)
                (v, ce, aux), g = fn(e.net, x, w, a, y)
                g, norm = optim.clip_grad_norm(g, 1.0)
                opt.update(e.net, g)
                e.sync(v, ce, aux, norm, e.net.trainable_parameters(), opt.state)
                vals = [float(q.item()) for q in (v, ce, aux, norm)]
                if not np.isfinite(vals).all():
                    raise FloatingPointError("Non-finite training step")
                log.append(
                    dict(
                        step=step,
                        rows=indices,
                        padded=x.size,
                        targets=y.size,
                        value=vals[0],
                        ce=vals[1],
                        aux=vals[2],
                        grad=vals[3],
                        weight=mass,
                    )
                )
                if step % interval == 0 or step == steps:
                    rep = self.model.analyze(valid, policy=pol)
                    ok, candidate = quality(rep, protect, ref, max_harm)
                    better = ok and candidate > metric
                    if better:
                        best = e.snapshot()
                        best_step = step
                        metric = candidate
                    monitor.append(
                        dict(step=step, skills=rep.skills, ok=ok, selected=better)
                    )
                    if adaptive_training and method != "ce":
                        # Reduce intervention when the protected task drops, or when
                        # all measured counterfactual relations already hold.
                        unmet = [
                            1 - v[key]
                            for v in rep.skills.values()
                            for key in ("responsive", "preserved")
                            if v[key] is not None
                        ]
                        scale = (
                            (
                                min(1.0, 0.2 + 2 * max(unmet))
                                if unmet
                                else min(1.0, 0.3 + 2 * (1 - rep.overall["accuracy"]))
                            )
                            if ok
                            else 0.0
                        )
                        mass = weight * scale
            compute = time.perf_counter() - calc
            e.restore(best)
            file = dest / "weights.safetensors"
            mx.save_safetensors(str(file), best)
            info.update(
                selected_step=best_step,
                sha256=digest(file),
                monitor=monitor,
                training=log,
                trainable=sum(v.size for v in best.values()),
                compute=compute,
                seconds=time.perf_counter() - start,
                validation_positions=ref.work["padded"] * len(monitor),
                peak=mx.get_peak_memory(),
            )
            with (dest / "adapter.json").open("x") as f:
                json.dump(info, f, indent=1, allow_nan=False)
            self.report_data = info
            return info
        except BaseException:
            e.detach()
            raise
