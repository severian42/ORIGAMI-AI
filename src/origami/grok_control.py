"""Post-fit control for full-batch modular-addition experiments. Torch imported lazily."""

from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class Action:
    """All fields act after the shared fit checkpoint. Changes preserve Adam moments."""

    name: str
    lr: float = 0.01
    decay: float = 1.0
    shrink: float = 0.0
    within: float = 0.0
    smooth: float = 0.0
    mode: str = "none"
    period: int = 25
    keep: int = 2
    strength: float = 0.5
    pairing: tuple = ()

    def __post_init__(self):
        if self.mode not in {
            "none",
            "matched",
            "independent",
            "wrong",
            "shared",
            "tie",
        }:
            raise ValueError("Unknown projection")
        if self.period < 1 or self.keep < 1 or not 0 <= self.strength <= 1:
            raise ValueError("Invalid projection settings")
        if (
            not 0 <= self.smooth < 1
            or self.lr <= 0
            or min(self.decay, self.within, self.shrink) < 0
        ):
            raise ValueError("Invalid optimization settings")


def spectra(weight):
    """Two adjacent equal odd-length one-hot input blocks."""
    import torch

    if weight.ndim != 2 or weight.shape[1] % 2 or weight.shape[1] // 2 % 2 == 0:
        raise ValueError("Expected two equal odd-size operand blocks")
    return torch.fft.rfft(weight.reshape(len(weight), 2, -1), dim=-1, norm="ortho")


def project_(weight, action):
    """Interpolate toward the chosen sparse subspace. DC is preserved."""
    import torch

    with torch.no_grad():
        if action.mode == "none":
            return
        if action.mode == "tie":
            blocks = weight.view(len(weight), 2, -1)
            blocks.lerp_(blocks.mean(1, keepdim=True), action.strength)
            return
        f = spectra(weight)
        energy = f[:, :, 1:].abs().square()
        if action.keep > energy.shape[-1]:
            raise ValueError("More frequencies requested than available")
        if action.pairing:
            pairing = list(action.pairing)
            if sorted(pairing) != list(range(energy.shape[-1])):
                raise ValueError("Frequency pairing must be a permutation")
            energy[:, 1] = energy[:, 1, pairing]
        if action.mode == "wrong":
            energy[:, 1] = energy[:, 1].roll(1, -1)
        if action.mode == "independent":
            score = energy
        elif action.mode == "shared":
            # Same support in both operands, chosen by energy pooled across operands.
            score = energy.sum(1, keepdim=True)
        else:
            # Product is proportional to the mixed interaction's energy on that pair.
            score = energy.prod(1, keepdim=True)
        idx = score.topk(action.keep, dim=-1).indices
        mask = torch.zeros_like(score).scatter_(-1, idx, 1.0).expand_as(energy)
        if action.mode == "wrong":
            mask = mask.clone()
            mask[:, 1] = mask[:, 1].roll(-1, -1)
        if action.pairing:
            mask = mask.clone()
            mask[:, 1, pairing] = mask[:, 1].clone()
        f[:, :, 1:] *= mask
        target = torch.fft.irfft(f, n=weight.shape[1] // 2, norm="ortho").reshape_as(
            weight
        )
        weight.lerp_(target, action.strength)


def regularized_loss(logits, labels, action):
    from torch.nn import functional as F
    from .grok import centered_logits, relation_penalty

    loss = F.cross_entropy(logits, labels, label_smoothing=action.smooth)
    if action.shrink:
        loss = loss + action.shrink * centered_logits(logits).square().mean()
    if action.within:
        loss = loss + action.within * relation_penalty(logits, labels)
    return loss


def recover_pairing(inputs, labels):
    """Recover the cyclic slope from training collisions. Refuse an ambiguous law."""
    x = inputs.detach().cpu().numpy()
    y = labels.detach().cpu().numpy()
    if x.ndim != 2 or x.shape[1] % 2 or y.shape != (len(x),) or len(x) < 2:
        raise ValueError("Expected paired one-hot inputs and row labels")
    p = x.shape[1] // 2
    blocks = x.reshape(len(x), 2, p)
    if (
        p < 3
        or p % 2 == 0
        or not np.all((blocks == 0) | (blocks == 1))
        or not np.all(blocks.sum(2) == 1)
    ):
        raise ValueError("Expected two odd-sized one-hot blocks")
    a, b = blocks.argmax(2).T
    _, first, group = np.unique(y, return_index=True, return_inverse=True)
    da = a - a[first[group]]
    db = b - b[first[group]]
    possible = np.flatnonzero(((da + np.arange(p)[:, None] * db) % p == 0).all(1))
    if len(possible) != 1:
        raise ValueError("No unique cyclic slope consistent with training groups")
    slope = int(possible[0])
    values = (a + slope * b) % p
    if np.gcd(p, slope) != 1 or len(np.unique(values)) != len(first):
        raise ValueError("Expected distinct classes on an invertible cyclic law")
    freq = slope * np.arange(1, p // 2 + 1) % p
    return slope, tuple((np.minimum(freq, p - freq) - 1).tolist())


def diagnostics(net, x, y, monitor, pairing, action):
    """Preview a projection without modifying any live parameter."""
    import torch
    from torch.nn.functional import linear, cross_entropy

    with torch.no_grad():
        w = net[0].weight.detach().clone()
        project_(w, action)

        def read(z):
            return net[2](linear(z, w, net[0].bias).square())

        logits = read(x)
        val = read(monitor[0])
        basic = [
            len(x) / (w.shape[1] // 2) ** 2,
            w.shape[1] // 2,
            len(w),
            cross_entropy(logits, y).item(),
            cross_entropy(val, monitor[1]).item(),
            (val.argmax(1) == monitor[1]).float().mean().item(),
            logits.std().item(),
            w.norm().item(),
        ]
        power = spectra(w)[:, :, 1:].abs().square()
        a, b = power[:, 0], power[:, 1, list(pairing)]
        products = a * b
        energy = products.sum() / (a.sum(1) * b.sum(1)).sum().clamp_min(1e-12)
        return basic, [
            energy.item(),
            products.sum(0).std(unbiased=False).item(),
            (products.sum(0) > 0).float().mean().item(),
        ]


class GrokController:
    """One decision after memorization, then periodic weight interventions.

    For the squared MLP benchmark only. A calibrated model is optional.
    """

    def __init__(self, actions, calibration=None, *, augmented=True):
        self.actions = list(actions)
        if not self.actions or len({a.name for a in self.actions}) != len(self.actions):
            raise ValueError("Supply uniquely named actions")
        self.calibration = calibration
        self.augmented = augmented
        self.selected = None

    def decide(self, net, x, y, monitor):
        from dataclasses import replace

        slope, pairing = recover_pairing(x, y)
        results = []
        for candidate in self.actions:
            action = (
                replace(candidate, pairing=pairing)
                if candidate.mode in ("matched", "shared", "wrong")
                else candidate
            )
            base, extra = diagnostics(net, x, y, monitor, pairing, action)
            record = dict(name=action.name, base=base, extra=extra)
            if self.calibration is not None:
                model = self.calibration["augmented" if self.augmented else "basic"][
                    action.name
                ]
                record.update(predict(model, base + extra if self.augmented else base))
            results.append(record)
        if self.calibration is None:
            if len(results) != 1:
                raise ValueError("Multiple actions require calibration")
            best = 0
        else:
            best = min(range(len(results)), key=lambda i: results[i]["updates"])
        self.selected = self.actions[best]
        if self.selected.mode in ("matched", "shared", "wrong"):
            self.selected = replace(self.selected, pairing=pairing)
        return dict(
            slope=slope, pairing=pairing, forecasts=results, selected=self.selected.name
        )

    def before_step(self, net, optimizer, offset):
        if self.selected is None:
            raise RuntimeError("Call decide at the fit checkpoint first")
        a = self.selected
        for group in optimizer.param_groups:
            group.update(lr=a.lr, weight_decay=a.decay)
        if a.mode != "none" and offset % a.period == 0:
            project_(net[0].weight, a)

    def loss(self, logits, labels):
        if self.selected is None:
            raise RuntimeError("Call decide first")
        return regularized_loss(logits, labels, self.selected)


def fit_forecaster(features, targets):
    """Standardized multioutput ridge with an unpenalized intercept."""
    x = np.array(features, float)
    y = np.array(targets, float)
    scale = np.maximum(x.std(0), 1e-6)
    z = (x - x.mean(0)) / scale
    coef = np.linalg.solve(z.T @ z + 5 * np.eye(z.shape[1]), z.T @ (y - y.mean(0)))
    return {
        k: v.tolist()
        for k, v in dict(
            mean=x.mean(0), scale=scale, coef=coef, intercept=y.mean(0)
        ).items()
    }


def predict(model, features):
    z = (np.array(features) - model["mean"]) / model["scale"]
    steps, prob = z @ model["coef"] + model["intercept"]
    return dict(updates=float(max(0, steps)), prob=float(np.clip(prob, 0, 1)))
