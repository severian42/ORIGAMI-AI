import pytest
import numpy as np

torch = pytest.importorskip("torch")
from origami import GateRecipe, RelationalGate
from origami.relational_gate import forecast, fit_action_model, measure, margin
from origami._v03.lora import patch_lora


def make(arm=None, mode="predict", model=None, lora=False):
    m = torch.nn.Sequential(torch.nn.Linear(12, 8))
    if lora:
        patch_lora(m, target_modules=("0",), rank=4, alpha=8.0, init="standard")
    opt = torch.optim.AdamW(
        [p for p in m.parameters() if p.requires_grad], lr=0.01, weight_decay=3.0
    )
    return RelationalGate(m, opt, GateRecipe(0.75, 0.8), model, force=arm, release=mode)


def observe(g, i, p, fit=1.0, x=None):
    while g.harness.step_count < i:
        g.step(0.01)
    g.observe(i, [0.0, fit, 1.0, 1.0], p, x)


def test_margin_and_ties():
    x = torch.tensor([[1.0, 3.0, 2.0], [2.0, 4.0, 2.0], [3.0, 3.0, 0.0]])
    y = torch.tensor([1, 2, 0])
    torch.testing.assert_close(margin(x, y), torch.tensor([1.0, -2.0, 0.0]))
    assert abs(measure(x, y)[1] - 1 / 3) < 1e-6


def test_choice_and_resume():
    model = fit_action_model([[1.0], [1.0]], [[0.4, 0.2, 0.3], [0.4, 0.2, 0.3]])
    np.testing.assert_allclose(forecast(model, [1.0]), [0.4, 0.2, 0.3])
    g = make(model=model)
    low = [3.0, 0.02, -3.0, -1.0]
    high = [0.2, 0.85, -0.1, 1.0]
    observe(g, 25, low)
    assert g.harness.strength == 0
    observe(g, 50, low, x=[1.0])
    assert g.action == "early" and g.started == 50
    assert g.harness.optimizer.param_groups[0]["weight_decay"] == 0.75
    observe(g, 75, high)
    assert g.exits == [75] and g.harness.released
    observe(g, 100, low)
    assert g.harness.released
    observe(g, 125, low)
    assert g.restarts == [125] and not g.harness.released
    observe(g, 150, high, fit=0.98)
    assert not g.harness.released
    observe(g, 175, [0.1, 0.98, 1.0, 2.0])
    assert g.exits == [75, 175]


def test_plateau_is_independent_and_no_false_release():
    g = make("late", lora=True)
    assert len(g.harness._lora_pairs) == 1
    for i in range(25, 251, 25):
        observe(g, i, [2.0, 0.4, -1.0, 0.0])
    assert g.started == 100 and not g.harness.released and not g.exits
    with pytest.raises(ValueError):
        observe(g, 250, [2.0, 0.4, -1.0, 0.0])


def test_off_does_not_change_adam():
    g = make("off")
    for i in [25, 50, 75]:
        observe(g, i, None)
    assert not g.exits and g.started is None and g.harness.strength == 0.0
    assert g.harness.optimizer.param_groups[0]["weight_decay"] == 3.0
    with pytest.raises(ValueError):
        GateRecipe(0.1, 0.0)


def test_witness_renamed_group_and_abstention():
    from origami.witness import witness_probe

    n = 16
    g = torch.Generator().manual_seed(112)
    a, b, c = [torch.randperm(n, generator=g) for _ in range(3)]
    y = c[(a[:, None] ^ b[None, :])].flatten()
    ids = torch.randperm(n * n, generator=g)
    tr, q = ids[:170], ids[170:]
    labels, count = witness_probe(n, tr, y[tr], q, limit=8)
    assert (count >= 2).sum() >= 80
    assert torch.equal(labels[count > 0], y[q[count > 0]])
    _, count = witness_probe(n, tr[:2], y[tr[:2]], q)
    assert not count.any()
    with pytest.raises(ValueError):
        witness_probe(n, torch.tensor([0, 1]), torch.tensor([3, 3]), torch.tensor([5]))
    with pytest.raises(ValueError):
        witness_probe(n, tr, y[tr], tr[:1])


def test_cautious_two_checkpoint_guard():
    from origami.witness import CautiousGate

    net = torch.nn.Linear(8, 4)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    g = CautiousGate(net, opt, GateRecipe(0.5, 0.6), force="early", count=192)
    low = [4.0, 0.04, -2.0, -1.0]
    high = [0.1, 0.99, 0.2, 1.0]
    for i in [25, 50]:
        observe(g, i, low)
    observe(g, 75, high)
    assert not g.harness.released
    observe(g, 100, high)
    assert g.harness.released and g.exits == [100]
    for i in [125, 150]:
        observe(g, i, low)
    assert not g.harness.released and g.restarts == [150]
