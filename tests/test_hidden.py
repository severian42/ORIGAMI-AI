import pytest
import sys
from pathlib import Path

torch = pytest.importorskip("torch")
from origami import HiddenGrokController
from origami.hidden import from_rows, from_logits, discover


def test_missing_cells_and_permutations():
    g = torch.Generator().manual_seed(9)
    n = 11
    y = (
        torch.randperm(n, generator=g)[:, None]
        + torch.randperm(n, generator=g)[None, :]
    ) % n
    perm = torch.randperm(n, generator=g)
    train = torch.arange(n * n).view(n, n)[:, :].flatten()
    held = train[::7]
    train = train[~torch.isin(train, held)]
    s, m = from_rows(n, train, y.flatten()[train])
    assert torch.equal(s.flatten(0, 1)[held].argmax(1), y.flatten()[held])
    t, z = from_rows(n, train, perm[y.flatten()[train]])
    torch.testing.assert_close(t[:, :, perm], s)
    torch.testing.assert_close(m, z)
    assert not m.diag().any()
    with pytest.raises(ValueError):
        from_rows(n, train.repeat(2), y.flatten()[train].repeat(2))
    with pytest.raises(ValueError):
        discover(torch.zeros(3, 3, 5))


def test_guardrails():
    with pytest.raises(ValueError):
        HiddenGrokController(128)
    with pytest.raises(ValueError):
        HiddenGrokController(8).complete(None, torch.arange(9), torch.arange(8))
    with pytest.raises(ValueError):
        from_logits(torch.ones(13, 5))
    a, b = from_logits(torch.zeros(64, 8))
    assert not a.any() and not b.any()


def test_equivalent_to_full_causal_attention(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from hidden_task import TinyTransformer

    torch.manual_seed(14)
    model = TinyTransformer(8).double()
    ids = torch.arange(64)
    seq = torch.stack([ids // 8, 8 + ids % 8, torch.full_like(ids, 16)], 1)
    x = model.embedding[seq]
    z = model.norm(x)
    q = model.q(z).view(64, 3, 4, 12).transpose(1, 2)
    k, v = model.kv(z).view(64, 3, 2, 4, 12).unbind(2)
    a = torch.nn.functional.scaled_dot_product_attention(
        q, k.transpose(1, 2), v.transpose(1, 2), is_causal=True
    )
    h = x + model.out(a.transpose(1, 2).flatten(2))
    ref = model.read(h + model.ff(h))[:, -1]
    torch.testing.assert_close(model(ids), ref)
    grad1 = torch.autograd.grad(ref.square().mean(), tuple(model.parameters()))
    grad2 = torch.autograd.grad(model(ids).square().mean(), tuple(model.parameters()))
    for left, right in zip(grad1, grad2):
        torch.testing.assert_close(left, right)


def test_pool_mask_is_independent_of_partition():
    ctrl = HiddenGrokController(8)
    calls = []

    def scores(ids):
        calls.append(ids)
        return torch.nn.functional.one_hot((ids // 8 + ids) % 8, 8).float() * 10

    ids = torch.arange(48)
    labels, first = ctrl.complete(scores, ids[:40], ids[40:])
    _, second = ctrl.complete(scores, ids[:32], ids[32:])
    assert all(torch.equal(q, ids) for q in calls)
    torch.testing.assert_close(first, second[-8:])
