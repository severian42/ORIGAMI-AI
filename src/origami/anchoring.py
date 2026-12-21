"""Opt-in controls for dense PyTorch training. No optimizer or model is loaded on import."""

from contextlib import contextmanager
from dataclasses import dataclass, field
import math


def _number(x, *, limit=math.inf):
    if type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= limit:
        raise ValueError(f"Expected a finite nonnegative number up to {limit}")
    return float(x)


def _validate(items):
    import torch

    if not items:
        raise ValueError("No eligible dense matrices")
    names, seen = set(), set()
    for name, p in items:
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Need unique nonempty parameter names")
        names.add(name)
        if not (
            type(p) is torch.nn.Parameter
            and p.ndim == 2
            and p.numel()
            and p.is_floating_point()
            and p.layout == torch.strided
            and not p.is_meta
            and p.is_contiguous()
        ):
            raise ValueError(
                f"Expected an ordinary contiguous floating matrix at {name}"
            )
        key = (p.device, p.untyped_storage().data_ptr())
        if key in seen:
            raise ValueError("Aliased anchor targets")
        seen.add(key)


@dataclass(frozen=True)
class DensePlan:
    """Read-only inventory. No inferred learning rate or promise of fitting in VRAM."""

    names: tuple[str, ...]
    elements: int
    anchor_bytes: int
    skipped: tuple[str, ...]
    _model: object = field(repr=False, compare=False)
    _targets: tuple = field(repr=False, compare=False)

    @contextmanager
    def training(self, **policy):
        """Temporarily set trainability. Updated values intentionally survive the scope."""
        model = self._model
        current = dict(model.named_parameters())
        if any(current.get(n) is not p for n, p in self._targets):
            raise ValueError("The model changed. Rebuild the plan.")
        fresh = auto_plan(model, names=self.names)
        if fresh.anchor_bytes != self.anchor_bytes:
            raise ValueError("The parameter precision changed. Rebuild the plan.")
        flags = [(p, p.requires_grad) for p in current.values()]
        if any(p.grad is not None for p, _ in flags):
            raise ValueError(
                "Clear pending gradients before entering the training scope"
            )
        anchor = DeltaAnchor(self._targets, **policy)
        try:
            for name, p in current.items():
                p.requires_grad_(name in self.names)
            yield anchor
        finally:
            for p, flag in flags:
                p.grad = None
                p.requires_grad_(flag)


def auto_plan(model, *, top_k=None, names=None, max_anchor_bytes=None):
    """Select unshared dense Linear weights. Defaults to one final decoder block.

    Supply exact names for a custom network. Excludes shared storage, output
    heads, embeddings and adapter paths. Does not load weights or cast them.
    """
    import torch

    if names is not None and top_k is not None:
        raise ValueError("Choose exact names or top_k")
    if getattr(model, "peft_config", None) is not None:
        raise ValueError("Use a dense model. LoRA factors need a separate policy.")
    all_params = list(model.named_parameters(remove_duplicate=False))
    if any(p.is_meta or p.layout != torch.strided for _, p in all_params):
        raise ValueError("Materialize a dense model first")
    storage = {}
    for n, p in all_params:
        storage.setdefault((p.device, p.untyped_storage().data_ptr()), []).append(n)
    if names is None:
        k = 1 if top_k is None else top_k
        lists = [
            (n, m)
            for n, m in model.named_modules()
            if isinstance(m, torch.nn.ModuleList)
            and n.split(".")[-1] in ("layers", "h", "blocks")
        ]
        if len(lists) != 1 or type(k) is not int or not 1 <= k <= len(lists[0][1]):
            raise ValueError(
                "Need one decoder stack and valid top_k, or explicit parameter names"
            )
        prefix, stack = lists[0]
        prefixes = tuple(f"{prefix}.{i}." for i in range(len(stack) - k, len(stack)))
        names = [n for n, p in all_params if n.startswith(prefixes) and p.ndim == 2]
        explicit = False
    else:
        if (
            not isinstance(names, (tuple, list))
            or not all(isinstance(n, str) for n in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("Supply a list of unique names")
        explicit = True
    targets = []
    skip = []
    params = dict(all_params)
    excluded = set()
    for key in ("get_input_embeddings", "get_output_embeddings"):
        fn = getattr(model, key, None)
        if callable(fn):
            module = fn()
            if module is not None:
                excluded.update(id(p) for p in module.parameters())
    for name in names:
        p = params.get(name)
        if p is None:
            raise ValueError(f"Unknown parameter {name}")
        path, _, attr = name.rpartition(".")
        module = model.get_submodule(path)
        if (
            type(module) is not torch.nn.Linear
            or attr != "weight"
            or id(p) in excluded
            or len(storage[(p.device, p.untyped_storage().data_ptr())]) != 1
            or any(x in name.lower() for x in ("lora_", "embed", "lm_head", "adapter"))
        ):
            if explicit:
                raise ValueError(f"Unsupported or shared target {name}")
            skip.append(name)
        else:
            targets.append((name, p))
    _validate(targets)
    size = sum(p.numel() * p.element_size() for _, p in targets)
    if max_anchor_bytes is not None and (
        type(max_anchor_bytes) is not int or size > max_anchor_bytes
    ):
        raise ValueError(f"Anchor needs {size} bytes before optimizer or workspace")
    return DensePlan(
        tuple(n for n, _ in targets),
        sum(p.numel() for _, p in targets),
        size,
        tuple(skip),
        model,
        tuple(targets),
    )


class DeltaAnchor:
    """Post-step contraction toward an exact snapshot. Call after each optimizer update.

    rate is the actual fraction removed on an active step. max_loss=None
    disables the loss gate. Counters advance only on successful updates.
    """

    def __init__(
        self, named_parameters, *, rate=0.05625, every=5, max_loss=1.25, offload=False
    ):
        import torch

        self._items = tuple(named_parameters)
        _validate(self._items)
        self.rate = _number(rate, limit=1)
        if type(every) is not int or every <= 0 or type(offload) is not bool:
            raise ValueError("Use a positive integer period and Boolean offload")
        self.every = every
        self.max_loss = None if max_loss is None else _number(max_loss)
        self.steps = self.applied = 0
        self._base = {}
        for n, p in self._items:
            if not torch.isfinite(p.detach()).all().item():
                raise ValueError(f"Nonfinite anchor {n}")
            self._base[n] = p.detach().to("cpu" if offload else p.device, copy=True)

    @property
    def parameters(self):
        return tuple(p for _, p in self._items)

    def _check(self):
        import torch

        _validate(self._items)
        for n, p in self._items:
            w = self._base[n]
            if (
                p.shape != w.shape
                or p.dtype != w.dtype
                or not torch.isfinite(p.detach()).all().item()
            ):
                raise ValueError(f"Changed shape, dtype or nonfinite weights at {n}")

    def after_step(self, train_loss=None, *, updated=True):
        import torch

        if type(updated) is not bool:
            raise ValueError("updated must be a Boolean")
        if not updated:
            return False
        loss = None if train_loss is None else _number(train_loss)
        if self.max_loss is not None and loss is None:
            raise ValueError(
                "Provide a finite train_loss or explicitly disable the gate"
            )
        active = (
            self.rate > 0
            and (self.steps + 1) % self.every == 0
            and (self.max_loss is None or loss <= self.max_loss)
        )
        if active:
            self._check()
            with torch.no_grad():
                for n, p in self._items:
                    ref = self._base[n].to(p.device)
                    if self.rate == 1:
                        p.copy_(ref)
                    else:
                        value = p if p.element_size() >= 4 else p.float()
                        origin = ref.to(value.dtype)
                        candidate = torch.lerp(value, origin, self.rate)
                        if not torch.isfinite(candidate).all().item():
                            # Only opposite extreme endpoints overflow in the
                            # subtraction. Weight them separately in those cells.
                            candidate = torch.where(
                                torch.isfinite(candidate),
                                candidate,
                                value * (1 - self.rate) + origin * self.rate,
                            )
                        p.copy_(candidate)
            self.applied += 1
        self.steps += 1
        return active

    def measure(self):
        """Read drift separately to make measurement costs explicit."""
        import torch

        self._check()
        rows = {}
        with torch.no_grad():
            for n, p in self._items:
                # Small optimizer steps can lose appreciable precision in a
                # single large float32 norm. Stream double reductions on CPU
                # (including on devices without native double arithmetic).
                chunks = p.detach().view(-1).split(262144)
                refs = self._base[n].view(-1).split(262144)

                def contrast(x, y):
                    return float(
                        torch.linalg.vector_norm(
                            x.to("cpu", torch.float64) - y.to("cpu", torch.float64)
                        )
                    )

                rows[n] = math.hypot(*(contrast(x, y) for x, y in zip(chunks, refs)))
        return dict(
            steps=self.steps,
            applied=self.applied,
            delta_norm=math.hypot(*rows.values()),
            by_name=rows,
        )


def selectivity_loss(
    clean, distractor, changed, *, margin=0.04, invariance=0.06, sensitivity=0.12
):
    """Auxiliary objective on matched [batch, features] states, one position per row.

    The clean reference and the nuisance distance inside the hinge have
    stopped gradients. Use supervised loss too. The caller supplies the
    semantic distinction between distractors and answer-changing edits.
    """
    import torch

    margin = _number(margin, limit=2)
    a, b = _number(invariance), _number(sensitivity)
    views = (clean, distractor, changed)
    if not all(
        torch.is_tensor(x)
        and x.is_floating_point()
        and x.ndim == 2
        and x.numel()
        and x.shape == clean.shape
        and x.device == clean.device
        for x in views
    ):
        raise ValueError("Expected matched, nonempty floating matrices")

    def unit(x):
        x = x.float()
        norms = torch.linalg.vector_norm(x, dim=1, keepdim=True)
        if not (torch.isfinite(norms) & (norms > 1e-10)).all().item():
            raise ValueError("Need finite nonzero states")
        return x / norms

    base = unit(clean.detach())

    def distance(x):
        return (1 - (base * unit(x)).sum(-1)).clamp(0, 2)

    near, far = distance(distractor), distance(changed)
    return (a * near + b * torch.relu(margin + near.detach() - far)).mean()
