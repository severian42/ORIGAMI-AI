"""Native pre-final residual interventions. No post-decoder logit edits."""

from dataclasses import dataclass
import numpy as np
from .engram import _finite
from .engram_memory import unit
from .consolidation_backend import matrix


@dataclass
class Tap:
    ids: list
    x: np.ndarray
    blocks: list
    positions: int


def pool(array, lens):
    x = array.astype(np.float32, copy=False)
    mask = np.arange(x.shape[1])[None, :] < np.asarray(lens)[:, None]
    return unit(
        (
            x
            / np.maximum(1e-9, np.linalg.norm(x, axis=-1, keepdims=True))
            * mask[:, :, None]
        ).sum(1)
    )


def features(h, lens):
    return np.column_stack(
        [
            pool(h[0], lens),
            pool(h[1], lens),
            pool(h[2], lens),
            unit(h[2][np.arange(len(lens)), np.asarray(lens) - 1]) * 0.45,
            np.ones(len(lens)) * 0.25,
        ]
    ).astype(np.float64)


class LastBlock:
    def __init__(self, receiver):
        self.r = receiver
        self.n = n = receiver._net
        self.m = m = n.net.model
        self.mlx = n.backend == "mlx"
        if len(m.layers) < 2:
            raise ValueError("Need two or more transformer blocks")
        if self.mlx:
            import mlx.core as mx

            if (
                getattr(m, "swa_idx", None) is not None
                or getattr(m, "pipeline_size", 1) != 1
                or not all(hasattr(layer, "self_attn") for layer in m.layers)
            ):
                raise ValueError("Use a dense full-attention decoder")
            weights = np.array(m.norm.weight.astype(mx.float32), copy=True)
        else:
            weights = m.norm.weight.detach().float().cpu().numpy()
        normal = weights * receiver._axis
        if not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-8:
            raise ValueError("Invalid receiver")
        self.axis = normal / np.linalg.norm(normal)
        self.width = 4 * len(normal) + 1
        self.cap = receiver.cap
        self.cost = dict(prefix=0, last=0)

    def capture(self, ids):
        """Keep the unedited prefix on MLX. On HF replay the native model for each read."""
        blocks = []
        xs = []
        positions = 0
        m = self.m
        with self.n._original():
            for i in range(0, len(ids), 16):
                rows = ids[i : i + 16]
                a = matrix(rows)
                positions += a.size
                lens = list(map(len, rows))
                if self.mlx:
                    import mlx.core as mx
                    from mlx_lm.models.base import create_attention_mask

                    x = m.embed_tokens(mx.array(a))
                    mask = create_attention_mask(x)
                    h = [x]
                    for j, layer in enumerate(m.layers[:-1], 1):
                        x = layer(x, mask)
                        if j == len(m.layers) // 2:
                            h.append(x)
                    h.append(x)
                    mx.eval(*h)
                    xs.append(
                        features(
                            [np.array(t.astype(mx.float32), copy=True) for t in h], lens
                        )
                    )
                    blocks.append((x, np.asarray(lens, dtype=np.int32) - 1))
                else:
                    import torch

                    with torch.inference_mode():
                        out = m(
                            input_ids=torch.tensor(
                                a, dtype=torch.long, device=self.n.device
                            ),
                            use_cache=False,
                            output_hidden_states=True,
                        )
                        hs = out.hidden_states
                        xs.append(
                            features(
                                [
                                    hs[j].float().cpu().numpy()
                                    for j in (0, len(m.layers) // 2, len(m.layers) - 1)
                                ],
                                lens,
                            )
                        )
        self.cost["prefix"] += positions
        if not self.mlx:
            self.cost["last"] += positions
        return Tap(ids, _finite(np.vstack(xs)), blocks, positions)

    def read(self, tape, amplitudes, *, direction=None):
        """Return true logit gaps, relative applied edit, and final normalized hidden states."""
        a = _finite(np.asarray(amplitudes, dtype=np.float32))
        if a.shape != (len(tape.ids),) or np.max(np.abs(a)) > 1.000001:
            raise ValueError("Edit outside budget")
        direction = self.axis if direction is None else direction
        change = (0.98 * self.cap * a[:, None] * direction).astype(np.float32)
        m = self.m
        rows = []
        ratios = []
        with self.n._original():
            for i in range(0, len(tape.ids), 16):
                d = change[i : i + 16]
                if self.mlx:
                    import mlx.core as mx
                    from mlx_lm.models.base import create_attention_mask

                    source, cols = tape.blocks[i // 16]
                    r = mx.arange(len(cols))
                    c = mx.array(cols)
                    start = source[r, c].astype(mx.float32)
                    scale = mx.maximum(mx.linalg.norm(start, axis=1), 1e-10)
                    end = (start + mx.array(d) * scale[:, None]).astype(source.dtype)
                    actual = (
                        mx.linalg.norm(end.astype(mx.float32) - start, axis=1) / scale
                    )
                    # A functional update keeps the incoming prefix pristine for later reads.
                    x = source.at[r, c].add(
                        mx.where(
                            (actual <= self.cap)[:, None],
                            end - source[r, c],
                            mx.zeros_like(end),
                        )
                    )
                    real = (
                        mx.linalg.norm(x[r, c].astype(mx.float32) - start, axis=1)
                        / scale
                    )
                    y = m.norm(m.layers[-1](x, create_attention_mask(x))[r, c]).astype(
                        mx.float32
                    )
                    mx.eval(y, real)
                    ratios.append(np.array(real, copy=True))
                    rows.append(np.array(y, copy=True))
                else:
                    import torch

                    part = tape.ids[i : i + 16]
                    r = torch.arange(len(part), device=self.n.device)
                    c = torch.tensor([len(t) - 1 for t in part], device=r.device)

                    def edit(module, args):
                        x = args[0]
                        start = x[r, c].float()
                        scale = start.norm(dim=1).clamp_min(1e-10)
                        y = (
                            start + torch.as_tensor(d, device=x.device) * scale[:, None]
                        ).to(x.dtype)
                        ratio = (y.float() - start).norm(dim=1) / scale
                        out = x.clone()
                        out[r, c] = torch.where(
                            (ratio <= self.cap)[:, None], y, x[r, c]
                        )
                        ratios.append(
                            ((out[r, c].float() - start).norm(dim=1) / scale)
                            .cpu()
                            .numpy()
                        )
                        return (out, *args[1:])

                    with torch.inference_mode():
                        hook = m.layers[-1].register_forward_pre_hook(edit)
                        try:
                            y = m(
                                input_ids=torch.tensor(
                                    matrix(part), device=r.device, dtype=torch.long
                                ),
                                use_cache=False,
                            ).last_hidden_state
                            rows.append(y[r, c].float().cpu().numpy())
                        finally:
                            hook.remove()
        self.cost["last"] += tape.positions
        if not self.mlx:
            self.cost["prefix"] += tape.positions
        h = _finite(np.vstack(rows))
        d = _finite(np.concatenate(ratios))
        if len(d) != len(a) or d.max() > self.cap + 1e-6:
            raise ValueError("Unverified site or edit budget")
        return self.r._logits(h), d, h
