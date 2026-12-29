"""Fixed model observations. No teacher, lesson name or answer is visible here."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from contextlib import contextmanager
import hashlib, json, shutil, sys, subprocess, time, re
import numpy as np


def file_hash(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for buf in iter(lambda: f.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()


def identify(path):
    p = Path(path)
    files = {
        q.name: q
        for pat in (
            "config.json",
            "tokenizer*.json",
            "special_tokens_map.json",
            "model*.safetensors",
            "model.safetensors.index.json",
            "vocab.*",
            "merges.txt",
            "generation_config.json",
            "added_tokens.json",
        )
        for q in p.glob(pat)
    }
    if not any(k.endswith(".safetensors") for k in files):
        raise ValueError("Need local safetensors")
    return hashlib.sha256(
        json.dumps(
            {k: file_hash(files[k]) for k in sorted(files)}, sort_keys=True
        ).encode()
    ).hexdigest()


def _mac():
    def get(*a):
        return subprocess.check_output(a, text=True, timeout=5)

    s = get("/usr/sbin/sysctl", "-n", "vm.swapusage")
    v = get("/usr/bin/vm_stat")
    page = int(re.search(r"page size of (\d+)", v)[1])
    pages = sum(
        int(re.search(f"Pages {k}: +([0-9]+)", v)[1])
        for k in ["free", "inactive", "speculative"]
    )
    n, u = re.search(r"used =\s*([.0-9]+)([KMGT])", s).groups()
    return pages * page / 2**30, float(n) * 1024 ** ("KMGT".index(u) - 2)


@dataclass(frozen=True)
class Limits:
    memory_gib: int = 25
    reserve_gib: int = 6
    disk_gib: int = 4
    swap_growth_gib: float = 1.25
    seconds: int = 3600
    max_reads: int = 2500

    def __post_init__(self):
        if (
            any(
                type(x) != int or x < 1
                for x in (
                    self.memory_gib,
                    self.reserve_gib,
                    self.seconds,
                    self.max_reads,
                    self.disk_gib,
                )
            )
            or not 0 < self.swap_growth_gib <= 8
        ):
            raise ValueError("Positive finite resource limits required")


class Guard:
    def __init__(self, limits, folder):
        self.limits, self.folder = limits, Path(folder)
        self.start = time.monotonic()
        self.next = 0
        self.min_free = self.max_growth = self.swap = None
        self.reads = self.tokens = 0
        self.check()

    def check(self):
        now = time.monotonic()
        if now - self.start > self.limits.seconds:
            raise TimeoutError("Observation time limit")
        if now < self.next:
            return
        self.next = now + 3
        if shutil.disk_usage(self.folder).free < self.limits.disk_gib * 2**30:
            raise MemoryError("Disk reserve")
        if sys.platform == "darwin":
            free, swap = _mac()
            if self.swap is None:
                self.swap, self.max_growth, self.min_free = swap, 0.0, free
            self.min_free = min(self.min_free, free)
            self.max_growth = max(self.max_growth, swap - self.swap)
            if (
                free < self.limits.reserve_gib
                or self.max_growth > self.limits.swap_growth_gib
            ):
                raise MemoryError("Memory reserve or swap growth")

    def stats(self):
        return dict(
            seconds=time.monotonic() - self.start,
            reads=self.reads,
            tokens=self.tokens,
            min_free_reclaimable_gib=self.min_free,
            peak_swap_growth_gib=self.max_growth,
            initial_swap_gib=self.swap,
        )


class Probe:
    def __init__(self, path, backend, guard, labels):
        self.guard = guard
        self.labels = tuple(labels)
        if isinstance(labels, str):
            raise ValueError("Supply a label pair")
        if len(labels) != 2 or not all(
            isinstance(x, str) and x.strip() for x in labels
        ):
            raise ValueError("Two token labels required")
        cfg = json.loads((path / "config.json").read_text())
        self.ink = cfg.get("model_type") == "inkling2_loop"
        self.backend = backend
        if self.ink:
            if backend != "mlx":
                raise ValueError("The mixed Inkling checkpoint requires MLX")
            from .inkling import InklingText

            self.net = InklingText(path, guard.check)
            self.encode = self.net.ids
        else:
            from ..portable.backend import AppleDecoder, TorchDecoder

            self.net = (
                AppleDecoder(path, guard.limits.memory_gib << 30)
                if backend == "mlx"
                else TorchDecoder(
                    str(path), "auto", False, None, guard.limits.memory_gib << 30
                )
            )
            if backend == "mlx":
                self.encode = lambda x: self.net.engine.tok.encode(
                    x, add_special_tokens=False
                ).ids
            else:
                self.encode = lambda x: self.net.tokenizer.encode(
                    x, add_special_tokens=False
                )
        ids = [self.encode(x) for x in self.labels]
        if (
            any(len(x) != 1 for x in ids)
            or ids[0] == ids[1]
            or (
                backend == "hf"
                and any(x[0] in self.net.tokenizer.all_special_ids for x in ids)
            )
        ):
            raise ValueError("Use two distinct single-token labels")
        self.targets = [x[0] for x in ids]

    def render(self, prompt):
        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or "<|" in prompt
            or len(prompt) > 6000
        ):
            raise ValueError("Invalid prompt")
        if self.ink:
            return (
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>"
                + prompt
                + "<|end_message|><|message_model|><|content_text|>Answer:"
            )
        return prompt + "\nAnswer:"

    def __call__(self, prompt):
        self.guard.check()
        if self.guard.reads >= self.guard.limits.max_reads:
            raise ValueError("Observation budget exhausted")
        text = self.render(prompt)
        tokens = self.encode(text)
        if not 1 <= len(tokens) <= min(256, getattr(self.net, "context", 256)):
            raise ValueError("Use 1 to 256 prompt tokens")
        if any(
            self.encode(text + label) != tokens + [i]
            for label, i in zip(self.labels, self.targets, strict=True)
        ):
            raise ValueError("Answer token merges across prompt boundary")
        self.guard.reads += 1
        self.guard.tokens += len(tokens)
        if self.backend == "mlx":
            import mlx.core as mx

            if self.ink:
                h = self.net.forward([tokens])[:, -1, :]
                z = self.net.logits(h)
            else:
                net = self.net.engine.net
                h = net.model(mx.array([tokens]))[:, -1, :]
                z = (
                    net.lm_head(h)
                    if hasattr(net, "lm_head")
                    else net.model.embed_tokens.as_linear(h)
                )
            x, s = [np.asarray(o[0].astype(mx.float32)).copy() for o in (h, z)]
        else:
            import torch

            with torch.inference_mode():
                out = self.net.model(
                    input_ids=torch.tensor([tokens], device=self.net.device),
                    use_cache=False,
                    output_hidden_states=True,
                )
                x, s = [
                    o[0, -1].float().cpu().numpy().copy()
                    for o in (out.hidden_states[-1], out.logits)
                ]
        if (
            not np.isfinite(s).all()
            or not np.isfinite(x).all()
            or not np.linalg.norm(x) > 0
        ):
            raise ArithmeticError("Unusable decoder features")
        scores = s[self.targets].copy()
        s[self.targets] = -np.inf
        return x, scores, float(s.max())

    def stats(self):
        data = self.guard.stats()
        if self.backend == "mlx":
            import mlx.core as mx

            data.update(mlx_peak_gib=mx.get_peak_memory() / 2**30)
        return data


@contextmanager
def observe(
    path, *, backend="auto", limits=Limits(), folder=".", labels=(" no", " yes")
):
    """Open one local decoder in a dedicated worker. Restore global MLX limits on exit."""
    path = Path(path)
    if backend == "auto":
        backend = "mlx" if sys.platform == "darwin" else "hf"
    if backend not in ("hf", "mlx"):
        raise ValueError("Unsupported backend")
    guard = Guard(limits, folder)
    size = sum(p.stat().st_size for p in path.glob("model*.safetensors")) / 2**30
    if size <= 0 or size + 1 >= limits.memory_gib:
        raise MemoryError("Checkpoint size or working reserve")
    if backend == "mlx":
        import mlx.core as mx

        if limits.memory_gib * 2**30 > mx.device_info()[
            "max_recommended_working_set_size"
        ] or (
            guard.min_free is not None and guard.min_free < size + limits.reserve_gib
        ):
            raise MemoryError("Insufficient Metal headroom")
        old = mx.set_memory_limit(limits.memory_gib << 30)
        cache = mx.set_cache_limit(256 << 20)
    net = None
    try:
        net = Probe(path, backend, guard, labels)
        yield net
    finally:
        if net is not None:
            net.net = None
            net.encode = None
        if backend == "mlx":
            mx.clear_cache()
            mx.set_cache_limit(cache)
            mx.set_memory_limit(old)
