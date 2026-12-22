"""Optional pre-commit protection for deterministic response paths."""

from dataclasses import dataclass
import copy
from time import perf_counter
import numpy as np


@dataclass(frozen=True)
class Preservation:
    """Explicitly opt in. Observe is diagnostic only. Reverse is a negative control."""

    policy: str = "predictive"
    preview: float = 0.25
    max_repair: float = 0.025

    def __post_init__(self):
        if self.policy not in (
            "predictive",
            "invariant",
            "distant",
            "backtrack",
            "observe",
            "reverse",
            "oracle",
        ):
            raise ValueError("Unknown preservation policy")
        for x, lo, hi in [(self.preview, 0.05, 0.45), (self.max_repair, 0.0, 0.1)]:
            if type(x) not in (int, float) or not lo <= x <= hi:
                raise ValueError("Invalid preview or repair bound")


def inverse_head(h, positive, negative, shortfall, limit):
    """Minimum-norm ridge solution to a set of simultaneous logit-difference constraints."""
    h = np.asarray(h, dtype=float)
    target = np.asarray(shortfall, dtype=float)
    if (
        target.ndim != 1
        or np.shape(positive) != target.shape
        or np.shape(negative) != target.shape
        or not np.isfinite(h).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Check finite inputs and token pairs")
    ids, ix = np.unique(np.concatenate([positive, negative]), return_inverse=True)
    n = len(target)
    ix = ix.reshape(-1)
    if (
        h.ndim != 2
        or len(h) != n
        or len(ix) != 2 * n
        or not n
        or n > 64
        or not np.isfinite(limit)
        or limit < 0
    ):
        raise ValueError("Bad margin system")
    s = np.zeros((n, len(ids)))
    s[np.arange(n), ix[:n]] = 1.0
    s[np.arange(n), ix[n:]] -= 1.0
    gram = (s @ s.T) * (h @ h.T)
    gram.flat[:: n + 1] += 1e-4 * max(1e-12, float(gram.trace() / n))
    a = np.linalg.solve(gram, target)
    delta = (s.T * a) @ h
    norm = float(np.linalg.norm(delta))
    if not np.isfinite(norm):
        raise FloatingPointError("Invalid correction")
    return ids, delta * min(1.0, limit / max(norm, 1e-15))


def margins(logits, labels):
    import torch

    # Subtract the strongest competing token, allowing the rival to change at every probe.
    top, ids = torch.topk(logits, 2, dim=1)
    mask = (ids[:, 0] == labels).long()
    i = torch.arange(len(labels), device=labels.device)
    return logits[i, labels] - top[i, mask], ids[i, mask]


def summarize(values, lengths):
    cuts = np.cumsum([0, *lengths[:-1]])
    return np.minimum.reduceat(values, cuts)


def mistakes(scores):
    return np.flatnonzero(scores <= 0).tolist()


class PendingAdamW:
    """One optimizer for a disposable copy. Committed moments are never mutated by a rejected step."""

    def __init__(self, model, lr):
        import torch

        self.model = model
        self.copy = copy.deepcopy(model).eval().requires_grad_(False)
        self.live = list(model.parameters())
        self.params = list(self.copy.parameters())
        if len(self.params) != len(self.live) or any(
            p.data_ptr() == q.data_ptr() for p, q in zip(self.live, self.params)
        ):
            raise ValueError("Unsafe shared proposal storage")
        self.opt = torch.optim.AdamW(
            self.params, lr=lr, weight_decay=0.01, foreach=False
        )
        self.pending = False

    def propose(self):
        import torch

        if self.pending:
            raise RuntimeError("Resolve the previous proposal")
        self.previous = self.opt.state
        self.opt.state = type(self.previous)(dict)
        with torch.no_grad():
            for p, q in zip(self.live, self.params):
                if p.grad is None:
                    raise ValueError("Missing gradient")
                q.copy_(p)
                q.grad = p.grad.detach()
                if q in self.previous:
                    self.opt.state[q] = {
                        k: v.clone() for k, v in self.previous[q].items()
                    }
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.raw = [q.clone() for q in self.params]
        self.pending = True

    def stage(self, fraction):
        import torch

        if not self.pending or not 0 < fraction <= 1:
            raise ValueError("No pending step or invalid step length")
        with torch.no_grad():
            for p, q, r in zip(self.live, self.params, self.raw):
                if fraction == 1:
                    q.copy_(r)
                else:
                    torch.lerp(p, r, fraction, out=q)

    def finish(self, accept):
        import torch

        if not self.pending:
            raise RuntimeError("No pending proposal")
        if accept:
            with torch.no_grad():
                for p, q in zip(self.live, self.params):
                    p.copy_(q)
        else:
            self.opt.state = self.previous
        self.previous = None
        self.raw = None
        self.pending = False


class Preflight:
    """Score greedy paths on a separate network, while the original weights remain fixed."""

    def __init__(self, trainer, config, protected):
        import torch

        start = perf_counter()
        self.cfg = config
        self.device = trainer.device
        rows = [v for examples in protected.values() for v in examples]
        if not rows or len(rows) > 128:
            raise ValueError("Use 1 to 128 protection prompts")
        ids = []
        before = trainer._decode(rows, paths=ids)
        self.before = before
        pairs = [
            (r[0], v)
            for r, v, text in zip(rows, ids, before, strict=True)
            if r[2] == text
        ]
        if not pairs:
            raise ValueError("No correct baseline path to preserve")
        self.coverage = {}
        self.paths = []
        i = 0
        for name, examples in protected.items():
            n = sum(
                r[2] == text for r, text in zip(examples, before[i : i + len(examples)])
            )
            if not n:
                raise ValueError("No correct baseline in protected skill " + name)
            self.coverage[name] = [n, len(examples)]
            self.paths.extend(
                [name, j]
                for j, (r, text) in enumerate(
                    zip(examples, before[i : i + len(examples)]), 1
                )
                if r[2] == text
            )
            i += len(examples)
        if len(pairs) * trainer.cfg.steps > 32768:
            raise ValueError("Reduce steps or protection prompts to bound the trace")
        self.lengths = [len(y) for x, y in pairs]
        width = max(len(x) + len(y) - 1 for x, y in pairs)
        if (
            width * len(pairs) > 8192
            or sum(self.lengths) * trainer.net.config.vocab_size > 24000000
        ):
            raise ValueError("Reduce the number or length of protected prompts")
        self.tokens = torch.tensor(
            [x + y[:-1] + [0] * (width - len(x) - len(y) + 1) for x, y in pairs],
            device=self.device,
        )
        pos = [
            (i, len(x) - 1 + j) for i, (x, y) in enumerate(pairs) for j in range(len(y))
        ]
        self.at = tuple(torch.tensor(pos, device=self.device).T.unbind())
        self.target = torch.tensor([k for _, y in pairs for k in y], device=self.device)
        self.steps = []
        self.passes = 0
        self.tx = PendingAdamW(trainer.net, trainer.cfg.lr)
        self.current, _ = self.read()
        self.old = self.scores(self.current)
        if mistakes(self.old):
            raise ValueError("Baseline generation and batched path disagree or tie")
        self.setup = perf_counter() - start

    def read(self):
        import torch

        self.passes += 1
        with torch.no_grad():
            net = self.tx.copy
            h = net.model(input_ids=self.tokens, use_cache=False).last_hidden_state[
                self.at
            ]
            z = net.lm_head(h).float()
            if not torch.isfinite(z).all().item():
                raise FloatingPointError("Non-finite path scores")
            return z, h

    def scores(self, z):
        return summarize(margins(z, self.target)[0].cpu().numpy(), self.lengths)

    def forecast(self, probe, h, *, exact=False):
        import torch

        future = (
            probe if exact else self.current + (probe - self.current) / self.cfg.preview
        )
        margin, rivals = margins(future, self.target)
        m = margin.cpu().numpy()
        if not np.isfinite(m).all():
            raise FloatingPointError("Non-finite margin forecast")
        predicted = summarize(m, self.lengths)
        # Commit the forecast before querying the outcome of the full proposal.
        self.contrasts = 0
        risk = np.flatnonzero(m <= 0.0)
        correction = None
        if len(risk):
            ix = risk[np.argsort(m[risk])[:64]]
            rows = torch.as_tensor(ix, device=self.device)
            now = (
                self.current[rows, self.target[rows]] - self.current[rows, rivals[rows]]
            )
            demand = np.maximum(0.05, now.cpu().numpy() * 0.4) - m[ix]
            if self.cfg.policy in ("invariant", "distant"):
                from .invariant import local_system

                system = local_system(
                    h.cpu().numpy(),
                    self.target.cpu().numpy(),
                    rivals.cpu().numpy(),
                    ix,
                    demand,
                    [k for k, _ in self.paths],
                    self.lengths,
                    placebo=self.cfg.policy == "distant",
                )
                self.contrasts = len(system[0]) - len(ix)
            else:
                system = (
                    h[rows].cpu().numpy(),
                    self.target[rows].cpu().numpy(),
                    rivals[rows].cpu().numpy(),
                    demand,
                )
            correction = inverse_head(*system, self.cfg.max_repair)
        return predicted, correction

    def step(self):
        import torch

        start = perf_counter()
        p = self.cfg.preview
        self.tx.propose()
        self.tx.stage(p)
        quarter, h = self.read()
        q = self.scores(quarter)
        predicted, correction = self.forecast(quarter, h)
        record = dict(
            current=self.old.tolist(), forecast=predicted.tolist(), preview=q.tolist()
        )
        self.tx.stage(1.0)
        full, full_h = self.read()
        actual = self.scores(full)
        policy = self.cfg.policy
        repair_norm = 0.0
        if policy == "oracle":
            _, correction = self.forecast(full, full_h, exact=True)
        if policy == "backtrack":
            self.tx.stage(0.5)
            alternative = "half"
        else:
            alternative = "repair"
            if correction is not None:
                ids, delta = correction
                if policy == "reverse":
                    delta = -delta
                w = self.tx.copy.lm_head.weight
                with torch.no_grad():
                    ix = torch.as_tensor(ids, device=w.device)
                    w[ix] = w[ix] + torch.as_tensor(
                        delta, dtype=w.dtype, device=w.device
                    )
                repair_norm = float(np.linalg.norm(delta))
        alt, _ = self.read()
        a = self.scores(alt)
        # The teacher-forced check is authoritative. Ties fail closed.
        if policy == "observe" or not mistakes(actual):
            action = "full"
            self.tx.stage(1.0)
            accepted, values = full, actual
        elif not mistakes(a):
            action = alternative
            accepted, values = alt, a
        elif not mistakes(q):
            action = "preview"
            self.tx.stage(p)
            accepted, values = quarter, q
        else:
            action = "skip"
            accepted, values = self.current, self.old
        self.tx.finish(action != "skip")
        self.current, self.old = accepted, values
        record.update(
            full=actual.tolist(),
            alternative=a.tolist(),
            action=action,
            repair_norm=repair_norm,
            contrast_rows=self.contrasts,
            seconds=perf_counter() - start,
        )
        self.steps.append(record)

    def report(self):
        return dict(
            policy=self.cfg.policy,
            preview=self.cfg.preview,
            max_repair=self.cfg.max_repair,
            coverage=self.coverage,
            paths=self.paths,
            passes=self.passes,
            positions=self.passes * self.tokens.numel(),
            path_tokens=len(self.target),
            setup_seconds=self.setup,
            steps=self.steps,
        )
