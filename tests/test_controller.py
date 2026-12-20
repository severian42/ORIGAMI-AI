import pytest
import numpy as np

torch = pytest.importorskip("torch")
from origami.grok_control import (
    Action,
    GrokController,
    project_,
    spectra,
    recover_pairing,
    fit_forecaster,
    predict,
)


def data():
    a, b = torch.cartesian_prod(torch.arange(11), torch.arange(11)).T
    return (
        torch.cat([torch.nn.functional.one_hot(v, 11) for v in (a, b)], 1).float(),
        (a + 3 * b) % 11,
    )


def test_discovery():
    x, y = data()
    c, pair = recover_pairing(x, torch.randperm(11)[y])
    assert c == 3 and pair == (2, 4, 1, 0, 3)
    with pytest.raises(ValueError):
        recover_pairing(x[:8], y[:8])
    y[0] = 2
    with pytest.raises(ValueError):
        recover_pairing(x, y)


def test_projection_matches_direct_mixed_energy():
    torch.manual_seed(31)
    x, y = data()
    _, pair = recover_pairing(x, y)
    w = torch.randn(7, 22, dtype=torch.float64)
    f = spectra(w)
    # Direct 2-D DFT of squared hidden responses over the full input grid.
    full = torch.fft.fft2(
        (x.double() @ w.T).square().T.reshape(7, 11, 11), norm="ortho"
    )
    index = torch.arange(1, 6)
    energy = full[:, index, 3 * index % 11].abs().square()
    exact = 4 * f[:, 0, 1:].abs().square() * f[:, 1, 1:].abs().square()[:, list(pair)]
    torch.testing.assert_close(energy, exact)
    chosen = energy.argmax(1)
    a = Action("test", mode="matched", keep=1, strength=1.0, pairing=pair)
    project_(w, a)
    filtered = spectra(w)
    torch.testing.assert_close(filtered[:, :, 0], f[:, :, 0])
    assert torch.equal(filtered[:, 0, 1:].abs().argmax(1), chosen)
    assert torch.equal(filtered[:, 1, 1:].abs().argmax(1), torch.tensor(pair)[chosen])
    previous = w.clone()
    project_(w, a)
    torch.testing.assert_close(previous, w)


def test_forecast_only_uses_monitor_and_training():
    x, y = data()

    class Square(torch.nn.Module):
        def forward(self, x):
            return x.square()

    net = torch.nn.Sequential(
        torch.nn.Linear(22, 16), Square(), torch.nn.Linear(16, 11)
    )
    before = [p.clone() for p in net.parameters()]
    action = Action("mix", mode="matched", keep=1)
    c = GrokController([action])
    out = c.decide(net, x[:88], y[:88], (x[88:], y[88:]))
    assert out["slope"] == 3
    assert all(torch.equal(a, b) for a, b in zip(before, net.parameters()))
    model = fit_forecaster([[1, 1], [1, 1]], [[20, 0], [30, 1]])
    assert predict(model, [1, 1]) == dict(updates=25.0, prob=0.5)


def example_net():
    class Square(torch.nn.Module):
        def forward(self, x):
            return x.square()

    torch.manual_seed(84)
    return torch.nn.Sequential(
        torch.nn.Linear(22, 18), Square(), torch.nn.Linear(18, 11)
    )


def test_orbit_direct_and_reflection():
    from origami import compile_readout, recover_symmetry, WeightController

    net = example_net().double()
    x, y = data()
    z = compile_readout(net, [3])
    raw = net(x.double())
    centered = raw - raw.mean(1, keepdim=True)
    truth = torch.stack([centered[y == r].mean(0) for r in range(11)])
    torch.testing.assert_close(z(torch.arange(11), 0), truth)
    with pytest.raises(ValueError):
        compile_readout(net, [0])
    ctrl = WeightController()
    res = ctrl.decide(net)
    w = net[0].weight
    flipped = torch.cat([w[:, :11], w[:, 11 + (-torch.arange(11)) % 11]], 1)
    other = recover_symmetry(flipped, net[2].weight)
    assert res["slope"] + other["slope"] == 11
    assert ctrl.selected.pairing == other["pairing"]
    opt = torch.optim.AdamW(net.parameters())
    ctrl.before_step(net, opt, 0)
    assert opt.param_groups[0]["lr"] == 0.035
    assert torch.isfinite(ctrl.loss(net(x.double()), y))


def test_assignment_invariant_to_class_offset():
    pytest.importorskip("scipy")
    from origami.quotient import CyclicReadout, permutation_labels

    labels = torch.tensor([2, 0, 1])
    table = torch.eye(3)[labels]
    for offset in [0, torch.tensor([40.0, -1.0, 12.0])]:
        z = CyclicReadout((1,), (table + offset,), 0)
        assert torch.equal(permutation_labels(z), labels)
    with pytest.raises(ValueError):
        permutation_labels(CyclicReadout((1, 2), (table, table), 0))


def test_feedback_and_replay():
    from origami import FeedbackController

    x, y = data()
    act = Action("feedback", mode="matched", period=10, keep=1, strength=1)
    for replay in (None, [10]):
        net = example_net()
        opt = torch.optim.AdamW(net.parameters())
        ctrl = FeedbackController(act, replay=replay)
        with pytest.raises(RuntimeError):
            ctrl.before_step(net, opt, 0)
        ctrl.decide(net, x, y)
        for step in range(11):
            ctrl.before_step(net, opt, step)
        assert [m["step"] for m in ctrl.measurements] == [0, 10]
        assert [m["pulse"] for m in ctrl.measurements] == [
            replay is None,
            replay is not None,
        ]
