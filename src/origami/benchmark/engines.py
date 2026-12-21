"""All-parameter supervised fine-tuning. Operates on a separate in-memory model."""

import numpy as np
from ..integrated.runtime import MLX
from ..portable.backend import select_device


class Torch:
    def __init__(self, root, ids, lr, device):
        import torch
        from transformers import AutoModelForCausalLM

        self.t = torch
        self.device = select_device(torch, device)
        self.net = AutoModelForCausalLM.from_pretrained(
            root,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.float32,
            use_safetensors=True,
            attn_implementation="sdpa",
        ).to(self.device)
        self.net.eval()
        self.ids = torch.tensor(ids, dtype=torch.long, device=self.device)
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=lr, weight_decay=0.01, foreach=False
        )
        self.count = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
        if (
            not self.count
            or self.net.get_output_embeddings().weight
            is not self.net.model.embed_tokens.weight
        ):
            raise ValueError("Expected a trainable tied decoder")

    def states(self, x, at):
        t = self.t
        h = self.net.model(
            input_ids=t.as_tensor(x, device=self.device, dtype=t.long), use_cache=False
        ).last_hidden_state
        return h[
            t.arange(len(x), device=self.device),
            t.as_tensor(at, device=self.device, dtype=t.long),
        ]

    def head(self):
        return self.net.model.embed_tokens.weight[self.ids]

    def read(self, x, at):
        with self.t.no_grad():
            return self.states(x, at).float().cpu().numpy()

    def weights(self):
        return self.head().detach().float().cpu().numpy()

    def update(self, x, at, y, arm):
        t = self.t
        self.net.train()
        self.opt.zero_grad(set_to_none=True)
        h = self.states(x, at)
        w = self.head()
        target = t.as_tensor(y, device=self.device, dtype=t.long)
        logits = h @ w.T
        loss = t.nn.functional.cross_entropy(logits, target)
        loss = penalty(t, h, w, target, logits, arm, loss)
        loss.backward()
        norm = t.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, foreach=False)
        if not t.isfinite(norm).item():
            raise ArithmeticError("Nonfinite gradient")
        self.opt.step()
        self.net.eval()
        return loss.item(), norm.item()

    def save(self, path):
        from safetensors.torch import save_file

        save_file(
            {
                k: v.detach().cpu().contiguous()
                for k, v in self.net.state_dict().items()
                if k != "lm_head.weight"
            },
            str(path),
            metadata={"format": "pt"},
        )


class Apple:
    def __init__(self, root, ids, lr, device):
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten

        if device not in ("auto", "mlx"):
            raise ValueError("Use auto or mlx")
        self.device = "mlx"
        self.e = e = MLX(root)
        self.net = e.net
        self.net.unfreeze()
        self.net.set_dtype(e.mx.float32)
        self.net.eval()
        self.ids = e.mx.array(ids)
        self.opt = optim.AdamW(
            learning_rate=lr, weight_decay=0.01, bias_correction=True
        )
        self.count = sum(
            v.size for _, v in tree_flatten(self.net.trainable_parameters())
        )
        if self.count != sum(v.size for _, v in tree_flatten(self.net.parameters())):
            raise ValueError("Some parameters still frozen")
        e.sync(self.net.parameters())

    def read(self, x, at):
        mx = self.e.mx
        h = self.net.model(mx.array(x))[mx.arange(len(x)), mx.array(at)]
        self.e.sync(h)
        return np.array(h)

    def weights(self):
        return np.array(self.net.model.embed_tokens.weight[self.ids])

    def update(self, x, at, y, arm):
        import mlx.optimizers as optim

        mx = self.e.mx
        pos = mx.array(at)

        def loss(net, tokens, target):
            hidden = net.model(tokens)[mx.arange(len(x)), pos]
            weight = net.model.embed_tokens.weight[self.ids]
            logits = hidden @ weight.T
            ce = self.e.nn.losses.cross_entropy(logits, target, reduction="mean")
            return penalty(mx, hidden, weight, target, logits, arm, ce)

        self.net.train()
        val, g = self.e.nn.value_and_grad(self.net, loss)(
            self.net, mx.array(x), mx.array(y)
        )
        g, norm = optim.clip_grad_norm(g, 1.0)
        self.opt.update(self.net, g)
        self.e.sync(val, norm, self.net.parameters(), self.opt.state)
        self.net.eval()
        return val.item(), norm.item()

    def save(self, path):
        self.net.save_weights(str(path))


def penalty(xp, h, w, target, logits, arm, ce):
    """One cyclic orbit per item. Reward displacement along the actual answer rows."""
    if arm == "ce":
        return ce
    k = w.shape[0]
    if arm in ("consistency", "joint"):
        z = logits.reshape(-1, k, k)
        # View r puts candidate j at slot (j-r) mod k.
        aligned = xp.stack([xp.roll(z[:, i], i, 1) for i in range(k)], 1)
        z = aligned - aligned.mean(2)[:, :, None]
        ce = ce + 0.05 * ((z - z.mean(1)[:, None, :]) ** 2).mean()
        if arm == "consistency":
            return ce
        arm = "origami"
    if arm != "origami":
        raise ValueError("Unknown training objective")
    state = h.reshape(-1, k, h.shape[-1])
    v = state - state.mean(1)[:, None, :]
    desired = w[target].reshape(state.shape)
    d = desired - desired.mean(1)[:, None, :]
    cos = (v * d).sum(2) / xp.sqrt(((v * v).sum(2) + 1e-8) * ((d * d).sum(2) + 1e-8))
    return ce + 0.25 * (1 - cos.mean())


def limited_mlx(fn):
    """Bound MLX's recyclable buffer pool for the duration of one standalone job."""
    from functools import wraps

    @wraps(fn)
    def run(*args, **kwargs):
        if kwargs.get("backend") != "mlx":
            return fn(*args, **kwargs)
        import mlx.core as mx

        old = mx.set_cache_limit(384 << 20)
        try:
            mx.clear_cache()
            return fn(*args, **kwargs)
        finally:
            mx.clear_cache()
            mx.set_cache_limit(old)

    return run
