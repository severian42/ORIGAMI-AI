import pytest

torch = pytest.importorskip("torch")
from origami.grok import (
    sustained_hit,
    completion_penalty,
    centered_logits,
    relation_penalty,
)


def test_time():
    assert sustained_hit(enumerate([1.0, 1.0, 0.0, 0.91, 0.9, 1.0, 1.0, 1.0])) == 3
    assert sustained_hit(enumerate([1.0] * 4)) is None


def test_variance_identity_and_mask():
    z = torch.randn(4, 5, 7, requires_grad=True)
    y = torch.tensor([[-100, -100, i, 6, -100] for i in [2, 2, 2, 3]])
    group = completion_penalty(z, y)
    a = centered_logits(z[:, 1])
    between = torch.cat([a[:3].mean(0).expand(3, -1), a[3:]])
    assert torch.allclose(
        group + between.square().mean(), completion_penalty(z, y, mode="shrink")
    )
    assert torch.allclose(group, relation_penalty(z[:, 1] + torch.randn(4, 1), y[:, 2]))
    group.backward()
    assert z.grad[:, 1].abs().sum() > 0
    assert z.grad[:, [0, 2, 3, 4]].abs().sum() == 0
    with pytest.raises(ValueError):
        completion_penalty(z, y.fill_(-100))
