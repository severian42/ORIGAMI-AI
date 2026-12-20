"""Action-conditional timing of the 0.3 spectral harness. Experimental, single group."""

from dataclasses import dataclass
import math
import numpy as np

ACTIONS = ("off", "early", "late")
START = {"off": None, "early": 50, "late": 100}


def margin(logits, target):
    """True-class logit minus best rival. Positive means strict agreement."""
    scores, idx = logits.topk(2, dim=1)
    rival = scores[:, 0].where(idx[:, 0] != target, scores[:, 1])
    return logits.gather(1, target[:, None]).flatten() - rival


def measure(logits, target):
    import torch
    from torch.nn.functional import cross_entropy

    with torch.no_grad():
        d = margin(logits, target)
        return [
            float(cross_entropy(logits, target)),
            float((d > 0).float().mean()),
            float(d.kthvalue(1 + int(0.1 * len(d))).values),
            float(d.mean()),
        ]


def context(frac, train, probe, first):
    plain = [frac, *train, train[0] - first[0][0]]
    return {
        "constant": [1.0],
        "fraction": [frac],
        "plain": plain,
        "joint": plain + probe + [probe[0] - first[1][0], probe[2] - first[1][2]],
    }


def fit_action_model(inputs, outcomes, penalty=10.0):
    """Separate columns for each potential outcome. Column order follows ACTIONS."""
    x = np.array(inputs, float)
    y = np.array(outcomes, float)
    scale = np.maximum(x.std(0), 1e-6)
    z = (x - x.mean(0)) / scale
    w = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - y.mean(0)))
    return dict(
        mean=x.mean(0).tolist(),
        scale=scale.tolist(),
        intercept=y.mean(0).tolist(),
        weights=w.tolist(),
    )


def forecast(model, features):
    z = np.clip((np.asarray(features) - model["mean"]) / model["scale"], -3, 3)
    return (z @ model["weights"] + model["intercept"]).tolist()


@dataclass(frozen=True)
class GateRecipe:
    decay: float
    strength: float
    period: int = 10

    def __post_init__(self):
        if (
            not all(math.isfinite(x) and x > 0 for x in (self.decay, self.strength))
            or type(self.period) != int
            or self.period < 1
        ):
            raise ValueError("Invalid filter parameters")


class RelationalGate:
    """One cold-start forecast at update 50. Re-evaluate release every 25 updates.
    Calls to observe() take summaries of train and inferred-probe predictions only.
    """

    def __init__(
        self,
        model,
        optimizer,
        recipe,
        action_model=None,
        *,
        force=None,
        release="predict",
        fixed=None
    ):
        from ._v03.grokking import GrokkingHarness

        if len(optimizer.param_groups) != 1:
            raise ValueError("Expected one optimizer group")
        if force is not None and force not in ACTIONS:
            raise ValueError("Unknown action")
        if release not in ("predict", "never", "fixed", "plateau"):
            raise ValueError("Unknown release")
        if release == "fixed" and fixed is None:
            raise ValueError("Supply a release step")
        self.harness = GrokkingHarness(
            model,
            optimizer,
            strength=0.0,
            every=recipe.period,
            release_val_acc=None,
            label_free_release=release == "plateau",
        )
        self.recipe = recipe
        self.action_model = action_model
        self.action = force
        self.release = release
        self.fixed = fixed
        self.started = None
        self.exits = []
        self.restarts = []
        self.last = None
        self.bad = 0
        self.log = []
        self.costs = None

    def step(self, loss):
        return self.harness.step(train_loss=float(loss))

    def observe(self, step, train, probe=None, features=None):
        h = self.harness
        if (
            step != h.step_count
            or not step
            or step % 25
            or (self.log and step <= self.log[-1]["step"])
        ):
            raise ValueError(
                "Observe after an increasing multiple of 25 optimizer steps"
            )
        if step == 50 and self.action is None:
            if self.action_model is None or features is None:
                raise ValueError("Missing timing forecast")
            self.costs = forecast(self.action_model, features)
            self.action = ACTIONS[int(np.argmin(self.costs))]
        if step >= 50 and self.action is None:
            raise ValueError("Missing step-50 decision")
        qhat = None
        op = "wait"
        if self.action and START[self.action] == step:
            self.started = step
            h.strength = self.recipe.strength
            h.optimizer.param_groups[0]["weight_decay"] = self.recipe.decay
            op = "activate"
        if self.release == "plateau":
            h.evaluate(step, train_loss=train[0])
        if self.started is not None and step > self.started:
            if self.release == "predict":
                if probe is None or self.last is None:
                    raise ValueError("Missing probe measurements")
                qhat = probe[2] + 0.5 * (probe[2] - self.last[2])
                if (
                    not h.released
                    and train[1] >= 0.99
                    and probe[1] >= 0.72
                    and qhat >= 0
                ):
                    h.released = True
                    self.bad = 0
                elif h.released:
                    self.bad = self.bad + 1 if probe[1] < 0.80 else 0
                    if self.bad >= 2:
                        h.released = False
                        self.restarts.append(step)
                        op = "resume"
            elif self.release == "fixed" and step >= self.fixed:
                h.released = True
            if h.released and len(self.exits) == len(self.restarts):
                self.exits.append(step)
                op = "release"
        self.last = probe
        self.log.append(dict(step=step, op=op, qhat=qhat, released=h.released))
