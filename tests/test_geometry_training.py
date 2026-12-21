from types import SimpleNamespace
import pytest
import origami as o

torch = pytest.importorskip("torch")
nn = torch.nn


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8, 8)
        self.layers = nn.ModuleList(
            [nn.Linear(8, 8), nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))]
        )
        self.layers[1][1].weight = self.embed.weight
        self.norm = nn.LayerNorm(8)
        self.layers[0].requires_grad_(False)


def test_plan_scope_and_exact_anchor():
    net = Tiny()
    before = {
        k: (p.detach().clone(), p.requires_grad) for k, p in net.named_parameters()
    }
    plan = o.auto_plan(net)
    assert (
        plan.anchor_bytes == 256
        and plan.names == ("layers.1.0.weight",)
        and plan.skipped == ("layers.1.1.weight",)
    )
    with pytest.raises(ValueError):
        o.auto_plan(net, max_anchor_bytes=255)
    with pytest.raises(ValueError):
        o.auto_plan(net, names=["layers.1.1.weight"])
    with pytest.raises(RuntimeError, match="interrupt"):
        with plan.training(rate=0.25, every=2, offload=True) as anchor:
            assert [n for n, p in net.named_parameters() if p.requires_grad] == list(
                plan.names
            )
            (w,) = anchor.parameters
            w.detach().add_(2)
            assert not anchor.after_step(updated=False)
            assert not anchor.after_step(0.01)
            assert not anchor.after_step(1.26)
            assert not anchor.after_step(0.1)
            assert anchor.after_step(1.25)
            assert anchor.measure()["delta_norm"] == pytest.approx(12.0)
            assert anchor.applied == 1 and anchor.steps == 4
            raise RuntimeError("interrupt")
    for k, p in net.named_parameters():
        assert before[k][1] == p.requires_grad
        if k not in plan.names:
            assert torch.equal(p, before[k][0])
        else:
            assert torch.allclose(p, before[k][0] + 1.5)
    net.layers[1][0] = nn.Linear(8, 8)
    with pytest.raises(ValueError, match="changed"):
        with plan.training():
            pass


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_dense_training_precision(dtype):
    w = nn.Parameter(torch.tensor([[1.0, -2.0]], dtype=dtype))
    anchor = o.DeltaAnchor([("matrix", w)], every=1, rate=0.5)
    w.detach().add_(0.5)
    for bad in (None, float("nan"), -1):
        with pytest.raises(ValueError):
            anchor.after_step(bad)
    assert anchor.steps == 0
    assert anchor.after_step(0.0)
    assert torch.equal(w, torch.tensor([[1.25, -1.75]], dtype=dtype))


def test_anchor_validates_before_writing():
    a, b = [nn.Parameter(torch.ones(2, 2)) for i in range(2)]
    with pytest.raises(ValueError):
        o.DeltaAnchor([("a", a), ("b", nn.Parameter(a.detach()))])
    gate = o.DeltaAnchor([("a", a), ("b", b)], every=1, max_loss=None)
    a.detach().zero_()
    b.detach().fill_(float("nan"))
    with pytest.raises(ValueError):
        gate.after_step()
    assert not a.count_nonzero() and not gate.applied


def test_selectivity_gradient_and_negative_control():
    clean = torch.tensor([[1.0, 0]], requires_grad=True)
    noisy = torch.tensor([[1.0, 0.25]], requires_grad=True)
    change = torch.tensor([[1.0, 0.1]], requires_grad=True)
    loss = o.selectivity_loss(clean, noisy, change)
    loss.backward()
    assert clean.grad is None and noisy.grad[0, 1] > 0 and change.grad[0, 1] < 0
    assert o.selectivity_loss(clean, clean, -clean).item() == 0
    with pytest.raises(ValueError):
        o.selectivity_loss(clean, noisy, change * 0)


class Decoder(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, input_ids, use_cache, past_key_values=None):
        if self.mode == "unsupported" and use_cache:
            raise TypeError("cache unsupported")
        x = input_ids.sum().item() + (past_key_values or 0)
        if self.mode == "drift" and past_key_values is not None:
            x += 0.2
        return SimpleNamespace(
            logits=torch.tensor([[[x, 0.0]]]), past_key_values=x if use_cache else None
        )


def test_cache_must_preserve_logits_not_just_tokens():
    ids = torch.arange(1, 9)[None]
    with pytest.raises(ValueError):
        o.check_cache(Decoder("ok"), ids)
    ok = o.check_cache(Decoder("ok").eval(), ids)
    assert ok.use_cache and ok.compared == 5 and ok.forwards == 10
    failed = o.check_cache(Decoder("drift").eval(), ids)
    assert not failed.use_cache and failed.reason == "logits_differ"
    assert not o.check_cache(Decoder("unsupported").eval(), ids).use_cache


def test_anchor_extreme_opposite_weights():
    w = nn.Parameter(torch.full((1, 2), torch.finfo(torch.float32).max))
    anchor = o.DeltaAnchor([("edge", w)], rate=0.5, every=1, max_loss=None)
    w.detach().neg_()
    anchor.after_step()
    assert torch.equal(w, torch.zeros_like(w))
