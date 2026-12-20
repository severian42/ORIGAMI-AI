"""Private in-memory exact-prefix snapshots. One owner, no token deletion or position edits."""

from collections import OrderedDict
from time import perf_counter
import numpy as np


def clone(tree, mx):
    if isinstance(tree, list):
        return [clone(x, mx) for x in tree]
    if isinstance(tree, tuple):
        return tuple(clone(x, mx) for x in tree)
    if isinstance(tree, dict):
        return {k: clone(v, mx) for k, v in tree.items()}
    # Separate array handles protect snapshots from cache updates in place.
    if isinstance(tree, mx.array):
        return mx.array(tree)
    return tree


class PrefixBank:
    def __init__(self, engine, capacity=128 << 20):
        if type(capacity) != int or capacity < 0:
            raise ValueError("Invalid cache capacity")
        self.engine = engine
        self.capacity = capacity
        self._saved = OrderedDict()
        self.bytes = 0

    def clear(self):
        self._saved.clear()
        self.bytes = 0

    def save(self, key, state):
        size = sum(c.nbytes for c in state)
        if size > self.capacity:
            return
        if key in self._saved:
            self.bytes -= self._saved.pop(key)[1]
        while self._saved and self.bytes + size > self.capacity:
            self.bytes -= self._saved.popitem(last=False)[1][1]
        self._saved[key] = (tuple(clone(c.state, self.engine.mx) for c in state), size)
        self.bytes += size

    def start(self, ids, cut):
        from mlx_lm.models.cache import make_prompt_cache

        e = self.engine
        if e.adapter is not None and (cut or self.capacity or self._saved):
            raise ValueError("Use a private frozen model for prefix reuse")
        if not 0 <= cut < len(ids):
            raise ValueError("Keep at least one uncached token")
        state = make_prompt_cache(e.net)
        if not cut:
            return state, 0
        key = tuple(ids[:cut])
        hit = max(
            (k for k in self._saved if len(k) <= cut and k == key[: len(k)]),
            key=len,
            default=(),
        )
        if hit:
            self._saved.move_to_end(hit)
            for c, x in zip(state, self._saved[hit][0], strict=True):
                c.state = clone(x, e.mx)
        if len(hit) < cut:
            h = e.net.model(e.mx.array([ids[len(hit) : cut]]), cache=state)
            e.sync(h)
            if self.capacity:
                self.save(key, state)
        return state, len(hit)


def boundary(e, prompt, question, ids):
    # Do not assume independent tokenizations concatenate at a string boundary.
    before, sep, _ = prompt.rpartition(question)
    if not sep:
        return 0
    prefix = e.encode(before)
    cut = 0
    for x, y in zip(ids, prefix):
        if x != y:
            break
        cut += 1
    return min(cut, len(ids) - 1)


def execute(bank, prompt, question, n, max_tokens, policy):
    """One causal request, shared by exact-cache audits and the public engine."""
    e = bank.engine
    mx = e.mx
    if policy not in ("off", "replay", "prefix", "last"):
        raise ValueError("Unknown cache mode")
    t = perf_counter()
    ids = e.encode(prompt)
    if not ids or len(ids) + (0 if n else max_tokens) > e.max_length:
        raise ValueError("Context limit")
    cut = boundary(e, prompt, question, ids) if policy != "off" else 0
    active = PrefixBank(e, 0) if policy == "replay" else bank
    if policy == "last" and tuple(ids[:cut]) not in active._saved:
        active.clear()
    state, reused = active.start(ids, cut)
    x = mx.array([ids[cut:]])
    tokens = []
    scores = None
    for j in range(1 if n else max_tokens):
        h = e.net.model(x, cache=state)[:, -1]
        z = e.net.model.embed_tokens.as_linear(h).astype(mx.float32)
        if n:
            z = z[0, mx.array(e.letters[:n])]
            e.sync(z)
            scores = np.asarray(z).astype(float)
            if not np.isfinite(scores).all():
                raise FloatingPointError("Invalid cached logits")
            break
        y = mx.argmax(z, axis=-1)
        e.sync(y)
        if y.item() in e.eos:
            break
        tokens.append(y.item())
        x = y[:, None]
    return dict(
        scores=scores.tolist() if n else None,
        text=None if n else e.tok.decode(tokens).strip(),
        prefill=len(ids) - reused,
        reused=reused,
        boundary=cut,
        generated=0 if n else j + 1,
        cache_bytes=active.bytes,
        reader_seconds=perf_counter() - t,
        working_bytes=sum(c.nbytes for c in state),
    )
