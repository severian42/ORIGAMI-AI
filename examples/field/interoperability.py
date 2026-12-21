"""Transfer a release state between two decoders. The target receiver stays fixed."""

import argparse
import numpy as np
import origami


SERVICES = (
    "billing search access routing cache storage images support events analytics catalog monitor "
    "identity orders imports exports reports alerts archive checkout notifications mail streaming "
    "queue metrics accounts logs assets scheduler audit reviews payments"
).split()
STATES = ["planned", "running", "failed", "completed"]


def capture(name, backend, texts, device="auto"):
    with origami.from_pretrained(name, backend=backend, device=device) as m:
        result = m.states(texts, layer=m.layers[-1])
        print(m.info["backend"], result.shape, m.work)
        return result.astype(float)


def run(
    source,
    target,
    source_backend,
    target_backend,
    source_device="auto",
    target_device="auto",
):
    groups = [s for s in SERVICES for _ in STATES]
    x = capture(
        source,
        source_backend,
        [f"The {s} migration is {v}. Current state:" for s in SERVICES for v in STATES],
        device=source_device,
    )
    z = capture(
        target,
        target_backend,
        [
            f"Service {s}. Deployment status is {v}. Status:"
            for s in SERVICES
            for v in STATES
        ],
        device=target_device,
    )
    # Separate service names at every stage. No prompt from any evaluation
    # service contributes to centroids, bridge fitting, tuning or confirmation.
    split = ["fit"] * 64 + ["tune"] * 16 + ["confirm"] * 16
    centroids = z[:64].reshape(16, 4, -1).mean(0)
    receiver = (centroids - centroids.mean(0)).T

    def accuracy(h):
        pred = ((h[:, None] - centroids) ** 2).sum(-1).argmin(1)
        return int(np.sum(pred == np.arange(len(h)) % 4))

    def trial(view):
        bridge = origami.fit_bridge(
            view, z[:96], split=split, groups=groups[:96], receiver=receiver
        )
        mapped = bridge.transform(x[96:])
        print(
            bridge.method,
            "accepted",
            bridge.accepted,
            "held",
            None if mapped is None else accuracy(mapped),
        )
        return bridge.accepted

    print("Native centroid receiver", accuracy(z[96:]), "of", len(z) - 96)
    print("Paired fit")
    trial(x[:96])
    print("Control with incorrect state pairings inside each training service")
    rng = np.random.default_rng(39)
    wrong = x[:96].copy()
    for i in range(0, 64, 4):
        wrong[i : i + 4] = wrong[i + rng.permutation(4)]
    trial(wrong)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("target")
    p.add_argument("--source-backend", choices=["auto", "hf", "mlx"], default="auto")
    p.add_argument("--target-backend", choices=["auto", "hf", "mlx"], default="auto")
    p.add_argument("--source-device", default="auto")
    p.add_argument("--target-device", default="auto")
    a = p.parse_args()
    run(
        a.source,
        a.target,
        a.source_backend,
        a.target_backend,
        a.source_device,
        a.target_device,
    )
