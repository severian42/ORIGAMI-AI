"""Read contextual, position and lexical channels in a single frozen model pass."""

from collections import Counter
from time import perf_counter
import re
import numpy as np
from .synthesis_capture import vocabulary
from .receiver_session import _measure
from .discovery import _name

CHANNELS = (
    "last",
    "mean",
    "question",
    "local",
    "bridge",
    "position",
    "lex_local",
    "lex_bridge",
)


def _words(text):
    return set(re.findall(r"[^\W\d_]+", text.casefold()))


def nuisance(teach):
    """Estimate frequent words from the teaching sources only."""
    counts = Counter()
    for r in teach:
        counts.update(set.union(*[_words(p) for k in ("x", "alt") for p in r[k]]))
    return frozenset(k for k, n in counts.items() if n * 4 >= len(teach))


def _weights(tok, text, ids, stop):
    # Blank line boundaries are never inferred from evaluation labels.
    context, marker, question = text.rpartition("\n")
    if not marker or not context.strip() or not question.strip():
        raise ValueError("Separate context from the question with a newline")
    prefix = tok.encode(context + "\n", add_special_tokens=False)
    if not 0 < len(prefix) < len(ids) or list(ids[: len(prefix)]) != list(prefix):
        raise ValueError("Need a stable token boundary after the context newline")
    cut = len(prefix)
    s = len(ids)
    out = np.zeros((5, s), np.float32)
    out[0] = 1 / s
    out[1, cut:] = 1 / (s - cut)
    out[4] = np.linspace(-1, 1, s) / s
    chunks = []
    start = 0
    for match in re.finditer(r"[^.!?\n]+(?:[.!?]+|$)", context):
        end = min(
            cut, len(tok.encode(context[: match.end()], add_special_tokens=False))
        )
        if end > start:
            chunks.append((start, end, _words(match.group()) - stop))
            start = end
    # Address the last matching clause and follow one shared term to a second clause.
    # When no address is present the two channels reduce to whole-context pooling.
    hits = [i for i, (_, _, terms) in enumerate(chunks) if terms & _words(question)]
    if hits:
        i = hits[-1]
        left, right, terms = chunks[i]
        out[2, left:right] = 1 / (right - left)
        links = [
            j
            for j, (_, _, other) in enumerate(chunks)
            if i != j and (terms - _words(question)) & other
        ]
        a, b, _ = chunks[links[-1] if links else i]
        out[3, a:b] = 1 / (b - a)
    else:
        out[2:4, :cut] = 1 / cut
    return out


def encode(e, rows, forms, keys, seen, paired=True, labeled=True):
    if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= 512:
        raise ValueError("Use 1–512 records per panel")
    result = []
    for r in rows:
        if not isinstance(r, dict) or not _name(r.get("id")) or r["id"] in keys:
            raise ValueError("Supply distinct source IDs")
        keys.add(r["id"])
        if labeled and (type(r.get("y")) is not int or r["y"] not in (0, 1)):
            raise ValueError("Each source needs a binary label for the first ordering")
        for k in forms:
            prompts = r.get(k)
            if not paired:
                prompts = [prompts]
            if not isinstance(prompts, (tuple, list)) or len(prompts) != (
                2 if paired else 1
            ):
                raise ValueError("Each teaching format needs two orderings")
            encoded = e._prompts(prompts, seen)
            if paired:
                a, b = (x[0] for x in encoded)
                if sorted(a) != sorted(b) or list(a) == list(b):
                    raise ValueError(
                        "Both orders must have the same token multiset and different sequences"
                    )
                if prompts[0].rpartition("\n")[2] != prompts[1].rpartition("\n")[2]:
                    raise ValueError("Hold the question fixed within a contrast")
                if Counter(re.findall(r"\w+|[^\w\s]", prompts[0])) != Counter(
                    re.findall(r"\w+|[^\w\s]", prompts[1])
                ):
                    raise ValueError("Both orders must have the same word multiset")
            result.extend((s, list(a[0])) for s, a in zip(prompts, encoded))
    return result


def _native(e, padded, w, lens, ids):
    n = len(lens)
    if e.backend == "mlx":
        import mlx.core as mx

        x = mx.array(padded)
        weights = mx.array(w)
        net = e.net.model
        h = net(x)
        last = h[mx.arange(n)[:, None], (mx.array(lens) - 1)[:, None]]
        z = e._project(last)[:, 0, :][:, mx.array(ids)]
        contextual = weights[:, :4] @ h.astype(mx.float32)
        static = weights[:, [4, 2, 3]] @ net.embed_tokens(x).astype(mx.float32)
        values = mx.concatenate([last.astype(mx.float32), contextual, static], 1)
        mx.eval(z, values)
        return np.asarray(z), np.asarray(values)
    import torch

    with torch.inference_mode():
        x = torch.tensor(padded, device=e.device)
        weights = torch.tensor(w, device=e.device)
        h = e.net.model(input_ids=x, use_cache=False).last_hidden_state
        last = h[
            torch.arange(n, device=e.device)[:, None],
            (torch.tensor(lens, device=e.device) - 1)[:, None],
        ]
        z = e.net.lm_head(last)[:, 0, ids].float()
        contextual = weights[:, :4] @ h.float()
        static = weights[:, [4, 2, 3]] @ e.net.get_input_embeddings()(x).float()
        values = torch.cat([last.float(), contextual, static], 1)
        return z.cpu().numpy(), values.cpu().numpy()


def measure(e, flat, ids, stop, *, check=False):
    e._require("ready")
    clock = perf_counter()
    n = len(flat)
    order = sorted(range(n), key=lambda i: len(flat[i][1]))
    batch = min(e.config.batch, 32)
    h = None
    z = np.empty((n, 2), np.float32)
    positions = 0
    with e._original():
        for i in range(0, n, batch):
            ix = order[i : i + batch]
            q = [flat[j][1] for j in ix]
            lens = list(map(len, q))
            width = max(max(lens), 17 if e.backend == "mlx" else 1)
            if len(ix) * width > 16384 or len(ix) * e.vocab_size > 16000000:
                raise ValueError("Reduce capture batch size")
            w = np.zeros((len(ix), 5, width), np.float32)
            for p, j in enumerate(ix):
                w[p, :, : lens[p]] = _weights(e.tok, *flat[j], stop)
            padded = [a + [0] * (width - len(a)) for a in q]
            logits, states = _native(e, padded, w, lens, ids)
            if not np.isfinite(logits).all() or not np.isfinite(states).all():
                raise ArithmeticError("Invalid model output")
            if h is None:
                if n * states.shape[2] * len(CHANNELS) > 64000000:
                    raise ValueError("Reduce panel size")
                h = np.empty((n, *states.shape[1:]), np.float32)
            if i == 0 and check:
                snapshot = e.work.copy()
                try:
                    ref = _measure(e, [(a, [0], None, None) for a in q], ids)
                finally:
                    e.work.update(snapshot)
                if np.max(np.abs(logits - ref)) > 1e-4 or not np.array_equal(
                    logits.argmax(1), ref.argmax(1)
                ):
                    raise ValueError(
                        "Native answer scores differ from the ordinary forward pass"
                    )
            z[ix] = logits
            h[ix] = states
            positions += len(q) * width
    return (
        z,
        h,
        dict(
            prompts=n,
            tokens=sum(len(a) for _, a in flat),
            positions=positions,
            seconds=perf_counter() - clock,
            checked=check,
        ),
    )
