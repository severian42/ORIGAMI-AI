import numpy as np
import pytest
from origami.relational_spectrum import equal_motion, spectral_map


def test_spherical_cap():
    rng = np.random.default_rng(32131)
    clipped = 0
    for _ in range(300):
        s = rng.lognormal(size=15)
        ref = s * rng.uniform(0.5, 1, len(s))
        g = rng.normal(size=len(s))
        x = equal_motion(s, ref, g)
        assert min(x) >= 0
        assert np.linalg.norm(x) == pytest.approx(np.linalg.norm(ref), rel=1e-10)
        assert np.linalg.norm(x - s) == pytest.approx(np.linalg.norm(ref - s), rel=1e-9)
        assert g @ (x - ref) >= -1e-10
        # Independent dual certificate on the positive support.
        keep = x > 0
        coefs, *_ = np.linalg.lstsq(np.stack([s, x], axis=1)[keep], g[keep], rcond=None)
        residue = g - coefs[0] * s - coefs[1] * x
        assert coefs[1] > 0 and max(abs(residue[keep])) < 1e-8 and max(residue) < 1e-8
        clipped += int(not keep.all())
    assert clipped > 25


def grams(a, b, G):
    T = lambda v: v.transpose(0, 2, 1)
    return T(a) @ a, b @ T(b), T(a) @ G @ T(b)


@pytest.mark.parametrize("mode", ["fixed", "guided", "reverse", "identity", "scalar"])
def test_real_product(mode):
    rng = np.random.default_rng(19001)
    a, b, G = [rng.normal(size=(3, *shape)) for shape in [(20, 6), (6, 13), (20, 13)]]
    R, log, d = spectral_map(*grams(a, b, G), 0.13, mode)
    x = a @ b
    new = a @ R @ b
    norm = np.linalg.norm(x)
    assert np.linalg.norm(new) / norm == pytest.approx(log["norm_ratio"], abs=1e-6)
    assert np.linalg.norm(x - new) / norm == pytest.approx(
        log["relative_step"], abs=1e-6
    )
    U, s, V = np.linalg.svd(x, full_matrices=False)
    np.testing.assert_allclose(s[:, :6], d[0, :, ::-1], atol=1e-10)
    dg = np.einsum("nik,nij,nkj->nk", U[:, :, :6], G, V[:, :6, :])
    np.testing.assert_allclose(dg, d[2, :, ::-1], atol=1e-10)
    reference = (U[:, :, :6] * d[1, :, None, ::-1]) @ V[:, :6, :]
    assert np.sum(G * (new - reference)) == pytest.approx(
        log["predicted_vs_fixed"], abs=1e-4
    )
    if mode in ("guided", "reverse"):
        assert log["relative_step"] == pytest.approx(log["ref_step"])
        assert log["norm_ratio"] == pytest.approx(log["ref_norm"])
        assert (log["predicted_vs_fixed"] > 0) == (mode == "guided")
    if mode == "identity":
        np.testing.assert_allclose(new, x, atol=1e-6)
    # Invertible latent-coordinate change must preserve the effective update.
    gauge = np.eye(6) + rng.normal(size=(3, 6, 6)) * 0.1
    aa, bb = a @ gauge, np.linalg.solve(gauge, b)
    R2, _, _ = spectral_map(*grams(aa, bb, G), 0.13, mode)
    np.testing.assert_allclose(aa @ R2 @ bb, new, atol=3e-6)


def test_nulls():
    a = np.eye(4)[None]
    b = a * 0
    M, _, _ = spectral_map(a, b, b, 0.1, "guided")
    np.testing.assert_allclose(M, a)
    x = np.arange(1, 6.0)
    np.testing.assert_allclose(equal_motion(x, x * 0.9, x), x * 0.9)
    for bad in (-1, np.inf, np.nan):
        with pytest.raises(ValueError):
            spectral_map(a, b, b, bad)
