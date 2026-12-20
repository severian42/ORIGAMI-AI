import inspect
import numpy as np
from origami.inquiry.counterfactual_geometry import columns, unit
from origami.inquiry.transformation_reader import TransformationReader


def data():
    rng = np.random.default_rng(5300)
    n = 6
    E = unit(rng.normal(size=(n, 8, 16)))
    H = E[:, 0]
    v = np.tile([1, 1, 1, 1, 1, 0, 0, 0], (n, 1)).astype(float)
    score = rng.random((n, 8))
    z = dict(
        E=E,
        H=H,
        sim=(E @ H[..., None])[..., 0],
        v=v,
        o=1 - v,
        role=np.zeros(n),
        idx=score.argmax(1),
        score=score,
        raw=np.column_stack([score, np.ones(n)]),
    )
    means = unit(rng.normal(size=(n, 9, 16)))
    w = rng.random((n, 9, 14))
    w /= w.sum(1, keepdims=True)
    p = dict(
        means=means, h=rng.normal(size=(n, 2, 3, 16)), weight=w, length=np.full(n, 7)
    )
    return z, p


def test_no_answer_access():
    assert list(inspect.signature(TransformationReader.plan).parameters) == [
        "self",
        "messages",
        "proposal",
        "role",
        "method",
    ]


def test_common_rotation():
    z, p = data()
    R = np.linalg.qr(np.random.default_rng(42).normal(size=(16, 16)))[0]
    for view in ("signed", "positive", "geometry", "evidence"):
        a = columns(z, p, view)
        b = columns(
            dict(z, E=z["E"] @ R, H=z["H"] @ R),
            dict(p, h=p["h"] @ R, means=p["means"] @ R),
            view,
        )
        np.testing.assert_allclose(a, b, atol=1e-7)
        np.testing.assert_allclose(
            a[:1],
            columns(
                {k: v[:1] for k, v in z.items()}, {k: v[:1] for k, v in p.items()}, view
            ),
            atol=1e-7,
        )


def test_signed_write_reverses_on_swap():
    z, p = data()
    a = columns(z, p, "signed")
    b = columns(z, dict(p, h=p["h"][:, ::-1]), "signed")
    assert a.shape == columns(z, p, "positive").shape
    start = columns(z, p, "geometry").shape[1] + 8
    assert np.max(abs(a[:, start])) > 0.01
    np.testing.assert_allclose(a[:, start], -b[:, start])
    c = columns(dict(z, v=z["o"], o=z["v"]), p, "signed")
    np.testing.assert_allclose(a[:, start], -c[:, start])
    d = columns(dict(z, v=z["o"], o=z["v"]), dict(p, h=p["h"][:, ::-1]), "signed")
    np.testing.assert_allclose(a[:, start], d[:, start])


def test_zero_motion():
    z, p = data()
    p["h"][:, 1] = p["h"][:, 0]
    a = columns(z, p, "signed")
    assert np.isfinite(a).all()
    assert np.allclose(a[:, -24:], 0)
