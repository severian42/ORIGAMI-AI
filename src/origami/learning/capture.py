"""Cache the inputs and residuals of the last MLP for exact last-position LoRA."""

import hashlib
from time import perf_counter
import numpy as np
from ..portable.backend import TorchDecoder, select_device
from ..benchmark.panel import batches


def identity(row):
    return hashlib.sha256(np.asarray(row, dtype="<i8").tobytes()).hexdigest()


class Backbone:
    def __init__(self, checkpoint, device="auto", max_weight_gb=8):
        import torch

        start = perf_counter()
        self.device = select_device(torch, device)
        # Use float32 throughout, including cache construction and standalone checks.
        backend = TorchDecoder(checkpoint, "cpu", False, None, int(max_weight_gb * 1e9))
        model = backend.model
        if model.config.model_type not in ("llama", "qwen2", "qwen3", "mistral"):
            raise ValueError("Need a supported dense HF decoder")
        self.model = model.to(self.device)
        self.tok = backend.tokenizer
        self.profile = backend.fingerprint
        self.block = model.model.layers[-1]
        self.down = self.block.mlp.down_proj
        self.norm = model.model.norm
        self.limit = min(backend.context, 512)
        self.labels = []
        for c in (" A", " B"):
            first = self.encode("Answer:")
            full = self.encode("Answer:" + c)
            if full[:-1] != first:
                raise ValueError("Need single-token A and B continuations")
            self.labels.append(full[-1])
        if len(set(self.labels)) != 2:
            raise ValueError("Answer tokens collide")
        self.scale = self.norm.weight.detach().cpu().float().numpy().copy()
        self.eps = float(model.config.rms_norm_eps)
        self.head = (
            model.get_output_embeddings()
            .weight[self.labels]
            .detach()
            .cpu()
            .float()
            .numpy()
            .copy()
        )
        self.work = dict(
            device=str(self.device),
            setup_seconds=perf_counter() - start,
            tokens=0,
            padded=0,
            views=0,
            seconds=0.0,
        )

    def encode(self, x):
        return self.tok.encode(x, add_special_tokens=False)

    def capture(self, items, budget=2048):
        import torch

        start = perf_counter()
        if not items or any(
            len(q) != 2 or any(not 0 < len(x) <= self.limit for x in q) for q in items
        ):
            raise ValueError(
                "Each item needs two nonempty presentations within the context limit"
            )
        n = len(items)
        x = np.empty((n, 2, self.down.in_features), np.float32)
        h = np.empty((n, 2, self.down.out_features), np.float32)
        with torch.inference_mode():
            for group, tokens, last in batches(items, budget):
                where = torch.arange(len(last), device=self.device), torch.as_tensor(
                    last, dtype=torch.long, device=self.device
                )
                data = []

                def before(module, args):
                    data.append(args[0][where].clone())

                def after(module, args, out):
                    data.append(
                        (out[0] if isinstance(out, tuple) else out)[where].clone()
                    )

                hooks = []
                try:
                    hooks.append(self.down.register_forward_pre_hook(before))
                    hooks.append(self.block.register_forward_hook(after))
                    out = self.model.model(
                        input_ids=torch.as_tensor(
                            tokens, dtype=torch.long, device=self.device
                        ),
                        use_cache=False,
                        return_dict=True,
                    )
                finally:
                    for hook in hooks:
                        hook.remove()
                if len(data) != 2:
                    raise RuntimeError("Expected one activation at each capture site")
                u, v = data
                if not torch.allclose(
                    self.norm(v), out.last_hidden_state[where], atol=2e-5, rtol=2e-5
                ):
                    raise RuntimeError(
                        "Final block does not feed the expected receiver"
                    )
                x[group] = u.cpu().numpy().reshape(len(group), 2, -1)
                h[group] = v.cpu().numpy().reshape(len(group), 2, -1)
                self.work["views"] += len(last)
                self.work["tokens"] += int(np.sum(last + 1))
                self.work["padded"] += int(tokens.size)
        self.work["seconds"] += perf_counter() - start
        if not np.isfinite(x).all() or not np.isfinite(h).all():
            raise FloatingPointError("Non-finite cached activation")
        return x, h
