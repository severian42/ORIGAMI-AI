"""Run the NumPy-only diagnostics with invented data and no checkpoint."""

import numpy as np
import origami


def main():
    rng = np.random.default_rng(11)
    x, z = rng.normal(size=(2, 240, 8))
    y = x[:, 0] * z[:, 1] + 0.3 * z[:, 2]
    result = origami.xray(
        x,
        z,
        y,
        split=["fit"] * 160 + ["tune"] * 40 + ["test"] * 40,
        groups=[str(i) for i in range(len(x))],
    )
    print("Selected", result["selected"], "held-out MSE reduction", result["gain"])

    # Salience and evaluation queries are disjoint. Values remain uncompressed.
    k = rng.normal(size=(256, 16))
    v = rng.normal(size=(256, 12))
    q = rng.normal(size=(96, 16))
    scores = q[:48] @ k.T / 4
    attention = np.exp(scores - scores.max(1, keepdims=True))
    weights = (attention / attention.sum(1, keepdims=True)).sum(0)
    for name, w in (("uniform", None), ("salience", weights)):
        codec = origami.SalienceQuantizer(bits=3, n_subspaces=2).fit(k, w)
        packet = codec.pack(k)
        assert np.allclose(
            codec.scores(q[48:], packet), q[48:] @ codec.unpack(packet).T
        )
        print(name, codec.evaluate_functional_vs_geometric(q[48:], k, values=v))


if __name__ == "__main__":
    main()
