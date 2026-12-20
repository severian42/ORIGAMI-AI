"""Private prefix snapshots and per-generation observations."""

from collections import OrderedDict
from copy import deepcopy
import numpy as np


class Bank:
    """Keep only exact causal prefixes. Keys never include mutable model state."""

    def __init__(self, limit):
        self.limit = limit
        self.saved = OrderedDict()
        self.size = 0
        self.evicted = 0

    def clear(self):
        self.size = 0
        self.saved.clear()

    def get(self, ids):
        key = tuple(ids)
        match = max((p for p in self.saved if key[: len(p)] == p), key=len, default=())
        if match:
            self.saved.move_to_end(match)
            return len(match), self.saved[match][0]
        return 0, None

    def put(self, ids, cache, size):
        if not size or size > self.limit:
            return
        key = tuple(ids)
        if key in self.saved:
            self.size -= self.saved.pop(key)[1]
        while self.saved and (self.size + size > self.limit or len(self.saved) >= 16):
            self.size -= self.saved.popitem(last=False)[1][1]
            self.evicted += 1
        self.saved[key] = cache, size
        self.size += size


def cache_size(cache, torch):
    # Count distinct backing allocations in the dynamic cache, including sliding layers.
    seen = set()
    allocations = {}

    def count(x):
        if id(x) in seen:
            return
        seen.add(id(x))
        if torch.is_tensor(x):
            store = x.untyped_storage()
            allocations[store.data_ptr()] = store.nbytes()
        elif isinstance(x, (tuple, list, dict)):
            for v in x.values() if isinstance(x, dict) else x:
                count(v)
        elif type(x).__module__.startswith("transformers.") and hasattr(x, "__dict__"):
            count(vars(x))

    count(cache)
    return sum(allocations.values())


class Flow:
    def __init__(self, bank, cut):
        self.bank = bank
        self.cut = cut if bank.limit else 0
        self.reused = 0
        self.margin = float("inf")
        self.series = {}
        self.trace = {}

    def torch_start(self, b, ids):
        if not self.cut:
            return {}
        prefix = ids[: self.cut]
        self.reused, snap = self.bank.get(prefix)
        cache = deepcopy(snap) if snap is not None else None
        if self.reused < self.cut:
            kw = {b.cache_key: cache} if cache is not None else {}
            out = b.model.model(
                input_ids=b.torch.tensor([prefix[self.reused :]], device=b.device),
                use_cache=True,
                **kw,
            )
            cache = getattr(out, b.cache_key)
            size = cache_size(cache, b.torch)
            if 0 < size <= self.bank.limit:
                self.bank.put(prefix, deepcopy(cache), size)
        return {b.cache_key: cache}

    def mlx_start(self, b, ids, cache):
        if not self.cut:
            return
        from ..free.cache import clone

        e = b.engine
        prefix = ids[: self.cut]
        self.reused, snap = self.bank.get(prefix)
        if snap is not None:
            for layer, state in zip(cache, snap, strict=True):
                layer.state = clone(state, e.mx)
        if self.reused < self.cut:
            h = e.net.model(e.mx.array([prefix[self.reused :]]), cache=cache)
            e.sync(h)
            size = sum(c.nbytes for c in cache)
            if size <= self.bank.limit:
                self.bank.put(prefix, tuple(clone(c.state, e.mx) for c in cache), size)

    def observe(self, i, x):
        # One last-position vector per observed step, reduced once after decoding.
        self.series.setdefault(i, []).append(x)

    def finish(self, backend):
        for layer, values in self.series.items():
            if hasattr(backend, "torch"):
                x = backend.torch.stack(values).float().cpu().numpy()
            else:
                x = np.asarray(backend.engine.mx.stack(values))
            if not np.isfinite(x).all():
                raise ArithmeticError("Invalid observation")
            norms = np.linalg.norm(x, axis=-1)
            y = x / np.maximum(norms[:, None], 1e-10)
            self.trace[layer] = dict(
                steps=len(x),
                norm=float(norms[0]),
                last_cosine=float(y[0] @ y[-1]),
                max_drift=float(np.max(1 - (y[1:] * y[:-1]).sum(-1), initial=0)),
            )
        self.series.clear()
