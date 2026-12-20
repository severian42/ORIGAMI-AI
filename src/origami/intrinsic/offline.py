"""CPU reconstruction and vector synthesis on previously measured geometry."""

import hashlib, json
from .packs import pack
import numpy as np
from .metric import reconstruct
from .records import Relation
from .curve import synthesize
from .session import fit_direction


class Profile:
    """Use only with the measurement convention and checkpoint that generated the readings."""

    def __init__(self, model="smol"):
        if model not in ("smol", "lfm"):
            raise ValueError("Select smol or lfm")
        p = pack(f"{model}_continuous.npz")
        self.id = hashlib.sha256(p.read_bytes()).hexdigest()
        with np.load(p, allow_pickle=False) as z:
            self.checkpoint = str(z["fingerprint"])
            self._metric = json.loads(str(z["model"]))
            self._curves = {k: z[k] for k in ("mixed", "local")}

    def recover(self, features):
        x = np.asarray(features, dtype=float)
        if (
            x.shape != (35,)
            or not np.isfinite(x).all()
            or abs(x).max() > 1.0001
            or (x[27:] < 0).any()
        ):
            raise ValueError("Expected 27 finite cosine and eight overlap measurements")
        _, p = reconstruct(x[None], self._metric)
        return Relation(self.id, tuple(map(float, p[0])))

    def vectors(self, *records, mode="mixed"):
        if (
            mode not in self._curves
            or not 1 <= len(records) <= 2
            or any(not isinstance(r, Relation) or r.profile != self.id for r in records)
        ):
            raise ValueError("Use one or two matching records with local or mixed")
        levels = [r.score / 9 for r in records]
        out = synthesize([levels + [0.0] * (2 - len(records))], self._curves[mode])[0]
        if len(records) == 1:
            out[1] = 0.0
        return out


def demo():
    # Only the aggregate product is provided to the fitter.
    rng = np.random.default_rng(773)
    signs = rng.choice([-1.0, 1.0], (192, 2))
    samples = rng.normal(0.0, 0.04, (192, 2, 2, 15))
    samples[:, :, 1, 7] += 0.65 * signs
    joint = signs.prod(1)
    d = fit_direction(samples[:96], joint[:96], samples[96:144], joint[96:144])
    actual = np.sign(d.project(samples[144:]).prod(1))
    return dict(
        backend="NumPy",
        model_calls=0,
        recovered_band=int(np.argmax(np.abs(d.weights))),
        synthetic_joint_recovery=dict(
            correct=int((actual == joint[144:]).sum()), total=48
        ),
    )
