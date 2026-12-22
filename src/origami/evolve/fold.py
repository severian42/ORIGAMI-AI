"""Compact, portable LoRA branches. Never deserialize a Python object from a fold."""

import hashlib, json, math, os, tempfile
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


class Projection(nn.Module):
    def __init__(self, base, rank, rng):
        super().__init__()
        self.base = base
        if min(base.weight.shape) < rank:
            raise ValueError("Use a smaller fold rank")
        a = torch.empty(rank, base.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=rng)
        self.A = nn.Parameter(a.to(base.weight.device))
        self.B = nn.Parameter(
            torch.zeros(
                base.out_features, rank, device=a.device, dtype=torch.float32
            ).to(base.weight.device)
        )
        self.enabled = True
        self.gate = None

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        updated = y + (2 * F.linear(F.linear(x.float(), self.A), self.B)).to(y.dtype)
        if self.gate is None:
            return updated
        if y.ndim != 3 or y.size(0) != self.gate.size(0):
            raise ValueError("Incompatible adapter batch")
        return torch.where(self.gate, updated, y)


def digest(values, meta):
    d = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    for k, v in sorted(values.items()):
        d.update(k.encode())
        d.update(v.detach().cpu().contiguous().numpy().tobytes())
    return d.hexdigest()


def write_once(path, payload):
    """Publish a complete file on the same filesystem, refusing to replace an existing one."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        if isinstance(payload, bytes):
            temp.write(payload)
        else:
            temp.writelines(payload)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, path)
    return path


class Fold:
    def __init__(self, net, fingerprint, cfg):
        self.blocks = {}
        self.params = {}
        rng = torch.Generator().manual_seed(cfg.seed)
        layers = net.model.layers
        if cfg.depth > len(layers):
            raise ValueError("Fold depth exceeds the decoder")
        self.meta = dict(
            schema="origami.evolve.1",
            base=fingerprint,
            rank=str(cfg.rank),
            depth=str(cfg.depth),
            scale="2",
            scoped=str(cfg.scoped),
            stop=cfg.stop,
            tokens=str(cfg.tokens),
        )
        norm = 0.0
        for i in range(len(layers) - cfg.depth, len(layers)):
            for parent, key in [
                ("self_attn", "q_proj"),
                ("self_attn", "v_proj"),
                ("self_attn", "o_proj"),
                ("mlp", "gate_proj"),
                ("mlp", "down_proj"),
            ]:
                module = getattr(layers[i], parent)
                linear = getattr(module, key)
                if not isinstance(linear, nn.Linear) or linear.weight.requires_grad:
                    raise ValueError("Require frozen dense projections")
                name = f"{i}.{parent}.{key}"
                block = Projection(linear, cfg.rank, rng)
                self.blocks[name] = block
                self.params[name + ".A"] = block.A
                self.params[name + ".B"] = block.B
                norm += linear.weight.detach().float().norm().item() ** 2
                setattr(module, key, block)
        self.norm = math.sqrt(norm)
        self.count = sum(v.numel() for v in self.params.values())
        self.tensors = dict(self.params)
        if cfg.selective:
            from .boundary import BINS

            self.meta["boundary"] = "context-ngram-v1"
            self.boundary = torch.zeros(
                2 * net.config.hidden_size + 2 * BINS + 1, dtype=torch.float32
            )
            self.tensors["boundary"] = self.boundary
        if cfg.scoped:
            self.scope = torch.zeros(net.config.hidden_size + 1, dtype=torch.float32)
            self.tensors["scope"] = self.scope
        if self.norm <= 0 or not math.isfinite(self.norm) or self.count > 32000000:
            raise ValueError("Invalid or oversized adapter")

    def snapshot(self):
        return {k: v.detach().cpu().clone() for k, v in self.tensors.items()}

    @torch.no_grad()
    def restore(self, values):
        if values.keys() != self.tensors.keys():
            raise ValueError("Incomplete adapter")
        for k, v in values.items():
            if (
                v.shape != self.tensors[k].shape
                or v.dtype != torch.float32
                or not torch.isfinite(v).all()
            ):
                raise ValueError("Invalid fold weights")
        for k, v in values.items():
            self.tensors[k].copy_(v)
            self.tensors[k].grad = None

    @torch.no_grad()
    def relative(self):
        # ||BA||_F² = tr(B'B AA'). No dense update tensor.
        sq = (
            torch.stack(
                [((m.B.T @ m.B) * (m.A @ m.A.T)).sum() for m in self.blocks.values()]
            )
            .sum()
            .item()
        )
        if not math.isfinite(sq) or sq < 0:
            raise FloatingPointError("Invalid relative step")
        return 2 * math.sqrt(sq) / self.norm

    @torch.no_grad()
    def contract(self, factor):
        """Contract the effective update by scaling only B before validation."""
        if not 0 < factor <= 1:
            raise ValueError("Expected contraction")
        for block in self.blocks.values():
            block.B.mul_(factor)

    def identifier(self):
        return digest(self.snapshot(), self.meta)

    def export(self, path, *, audit_digest=None):
        from safetensors.torch import save

        if Path(path).suffix != ".safetensors":
            raise ValueError("Use .safetensors")
        values = self.snapshot()
        meta = dict(self.meta, identifier=digest(values, self.meta))
        if audit_digest:
            meta["audit_digest"] = audit_digest
        return write_once(path, save(values, metadata=meta))

    def load(self, path, *, audit_digest=None):
        from safetensors import SafetensorError

        try:
            return self._read_fold(path, audit_digest)
        except SafetensorError as exc:
            raise ValueError("Invalid or truncated Evolve adapter") from exc

    def _read_fold(self, path, audit_digest):
        from safetensors import safe_open

        if Path(path).stat().st_size > self.count * 4 + 1024 * 1024:
            raise ValueError("Oversized fold")
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            recorded = meta.pop("audit_digest", None)
            if audit_digest is not None and audit_digest != (recorded or ""):
                raise ValueError("Adapter differs from the audited fold or report")
            stamp = meta.pop("identifier", None)
            if meta != self.meta or set(f.keys()) != self.tensors.keys():
                raise ValueError("Wrong base, format or settings")
            values = {k: f.get_tensor(k) for k in f.keys()}
        if (
            any(v.dtype != torch.float32 for v in values.values())
            or digest(values, meta) != stamp
        ):
            raise ValueError("Fold checksum mismatch")
        self.restore(values)
        self.audit_digest = recorded
        return stamp
