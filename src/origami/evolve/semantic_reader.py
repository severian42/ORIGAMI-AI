"""Measured response fields for two named participants. No dictionary of relations."""

from __future__ import annotations
import re
from dataclasses import dataclass
import numpy as np
from .engram_memory import cues, Table, unit

PARITY = np.array([1.0, -1.0, -1.0, 1.0])
LABELS = ("same", "reversed", "other")


@dataclass(frozen=True)
class RelationCase:
    """Two assertions about the same two named parties. Each name occurs once per side."""

    reference: str
    statement: str
    first: str
    second: str

    def render(self, names):
        fields = (self.reference, self.statement, self.first, self.second)
        if any(
            not isinstance(x, str)
            or not x.strip()
            or len(x) > 1024
            or "\n" in x
            or "\r" in x
            for x in fields
        ):
            raise ValueError(
                "Expected short nonempty single-line statements and participant names"
            )
        if self.first.casefold() == self.second.casefold():
            raise ValueError("Distinct names required")
        marks = [re.compile(r"(?<!\w)" + re.escape(x) + r"(?!\w)") for x in fields[2:]]

        def bind(s):
            hits = [list(p.finditer(s)) for p in marks]
            if any(len(h) != 1 for h in hits):
                raise ValueError(
                    "Each participant must appear exactly once in both statements"
                )
            spans = sorted((a[0].start(), a[0].end(), k) for k, a in enumerate(hits))
            (i, j, a), (u, v, b) = spans
            if j > u:
                raise ValueError("Overlapping names")
            rest = s[:i] + " " + s[j:u] + " " + s[v:]
            if any(
                re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", rest, re.I)
                for n in names
            ):
                raise ValueError("Anchor collision")
            return tuple(
                s[:i] + names[a ^ z] + s[j:u] + names[b ^ z] + s[v:] for z in range(2)
            )

        r, q = bind(self.reference), bind(self.statement)
        return [(r[i], q[j]) for i in range(2) for j in range(2)]


def pair_features(rows, names=("Alice", "Bob")):
    # Cheap independent surface control. It sees the same name permutations.
    keys = []
    aux = []
    order = []
    for ref, q in rows:

        def words(s):
            return re.findall(r"\w+", s.casefold())

        a, b = words(ref), words(q)
        features = []
        for n in (1, 2, 3):

            def grams(t):
                return set(zip(*(t[i:] for i in range(n))))

            x, y = grams(a), grams(b)
            features.append(len(x & y) / max(1, len(x | y)))

        def which(s):
            first, second = (
                re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", s) for t in names
            )
            return first.start() < second.start()

        order.append(1.0 if which(q) == which(ref) else -1.0)
        aux.append(features)
        keys.append(cues(q + " // " + ref, b + ["//"] + a))
    return tuple(keys), np.array(aux).reshape(-1, 4, 3), np.asarray(order)[::4]


@dataclass
class Measurements:
    keys: tuple
    surface: np.ndarray
    hidden: tuple
    responses: np.ndarray
    order: np.ndarray


def measure(n, rows, token_ids, names, *, isolated=False):
    """Four counterfactual prompts, gathering the two continuation sites and the final readout."""
    tokens = []
    sites = []
    for r, q in rows:
        stem = "Statement: " + q + "\nIn other words,"
        prefix = n.tok.encode(stem, add_special_tokens=False)
        ref = n.tok.encode(" " + r.strip(), add_special_tokens=False)
        suffix = n.tok.encode(
            "\nDo the statements agree? Answer:", add_special_tokens=False
        )
        seq = prefix + ref + suffix
        p = [i for i, t in enumerate(ref) if t in token_ids[:2]]
        if sorted(ref[i] for i in p) != sorted(token_ids[:2]):
            raise ValueError(
                "Use standalone names separated by spaces in the reference"
            )
        if len(seq) > min(256, n.cfg.max_length):
            raise ValueError("Combined prompt exceeds the context limit")
        sites.append([len(prefix) + i - 1 for i in p] + [len(seq) - 1, len(prefix) - 1])
        tokens.append(seq)
    reps = []
    raw = []
    with n._original():
        size = 4 if isolated else 16
        for j in range(0, len(tokens), size):
            batch = tokens[j : j + size]
            idx = np.asarray(sites[j : j + size], dtype=np.int32)
            width = max(map(len, batch))
            a = np.asarray([x + [0] * (width - len(x)) for x in batch], dtype=np.int32)
            if n.backend == "mlx":
                import mlx.core as mx

                hid = n.net.model(mx.array(a))
                sel = hid[mx.arange(len(a))[:, None], mx.array(idx)].astype(mx.float32)
                head = getattr(n.net, "lm_head", n.net.model.embed_tokens)
                if hasattr(head, "scales") or getattr(head, "bias", None) is not None:
                    raise ValueError("Use dense, bias-free output weights")
                weights = head.weight[mx.array(token_ids)].astype(mx.float32)
                vals = sel @ weights.T
                mx.eval(sel, vals)
                h, z = np.array(sel), np.array(vals)
            else:
                import torch

                with torch.inference_mode():
                    hid = n.net.model(
                        input_ids=torch.as_tensor(a, dtype=torch.long, device=n.device),
                        use_cache=False,
                    ).last_hidden_state
                    head = n.net.lm_head
                    if head.bias is not None:
                        raise ValueError("Use a bias-free output head")
                    t = hid[
                        torch.arange(len(a), device=hid.device)[:, None],
                        torch.as_tensor(idx, dtype=torch.long, device=hid.device),
                    ].float()
                    h = t.cpu().numpy()
                    z = (t @ head.weight[token_ids].float().T).cpu().numpy()
            # Score the identity about to be mentioned against its alternative.
            signs = np.where(
                np.take_along_axis(a, idx[:, :2] + 1, axis=1) == token_ids[0], 1.0, -1.0
            )
            scores = np.column_stack(
                ((z[:, :2, 0] - z[:, :2, 1]) * signs, z[:, 2, 2] - z[:, 2, 3])
            )
            reps.append(h)
            raw.append(scores)
            n.work["fit_positions"] += int(a.size)
    h = np.concatenate(reps, axis=0)
    z = np.concatenate(raw, axis=0)
    if not np.isfinite(z).all() or not np.isfinite(h).all():
        raise ValueError("Nonfinite features")
    keys, aux, order = pair_features(rows, names)
    return Measurements(
        keys,
        aux,
        tuple(h[:, i].reshape(-1, 4, h.shape[-1]) for i in range(4)),
        z.reshape(-1, 4, 3),
        order,
    )


def partition(k):
    """Project a kernel between four-view orbits onto the constant and joint sign components."""
    return k.mean((1, 3)), np.einsum("a,iajb,b->ij", PARITY, k, PARITY) / 16


def normkernel(k, a, b):
    return k / np.sqrt(np.maximum(a[:, None], 1e-7) * np.maximum(b[None, :], 1e-7))


def channels(k, aa, bb):
    # aa,bb contain only the diagonal 4x4 blocks of two self-kernels.
    even, odd = partition(k)

    def diag(d):
        return np.einsum("a,iab,b->i", PARITY, d, PARITY) / 16

    return normkernel(even, aa.mean((1, 2)), bb.mean((1, 2))), normkernel(
        odd, diag(aa), diag(bb)
    )


def similarity(a, b):
    return (
        (a.reshape(-1, a.shape[2]) @ b.reshape(-1, b.shape[2]).T)
        .reshape(len(a), 4, len(b), 4)
        .astype(float)
    )


def scale(a, b):
    x = b.mean((0, 1))
    s = b.std((0, 1)).clip(0.05)
    return (a - x) / s, (b - x) / s


def kernel_set(a, b):
    """All centers, postings and feature scales are fitted on b only."""

    def dense(x, y):
        c = y.mean((0, 1))

        def centered(u):
            return unit((u - c).reshape(-1, u.shape[2])).reshape(u.shape)

        x, y = centered(x), centered(y)
        return similarity(x, y), x @ x.transpose(0, 2, 1), y @ y.transpose(0, 2, 1)

    def combine(parts, weights):
        return tuple(sum(w * t for w, t in zip(weights, vals)) for vals in zip(*parts))

    def lexical():
        if not hasattr(b, "_tables"):
            b._tables = [Table(b.keys, i) for i in (0, 1)]
        tables = b._tables

        def matrix(rows):
            return 0.5 * tables[0].lookup(rows) + 0.5 * tables[1].lookup(rows)

        k = matrix(a.keys).reshape(-1, 4, len(b.surface), 4)
        if not hasattr(b, "_self_blocks"):
            y = (
                k
                if a is b
                else matrix(b.keys).reshape(len(b.surface), 4, len(b.surface), 4)
            )
            ids = np.arange(len(b.surface))
            b._self_blocks = y[ids, :, ids, :].copy()
        # Exact query self-products in the training vocabulary.
        if a is b:
            x = b._self_blocks
        else:

            def block(table, chunk):
                v = [dict(table.vector(row)) for row in chunk]
                return np.array(
                    [
                        [sum(x * z.get(f, 0.0) for f, x in u.items()) for z in v]
                        for u in v
                    ]
                )

            x = np.array(
                [
                    sum(0.5 * block(t, a.keys[i : i + 4]) for t in tables)
                    for i in range(0, len(a.keys), 4)
                ]
            )
        return k, x, b._self_blocks

    def signal(x, y):
        x, y = scale(x, y)

        def expand(u):
            return np.concatenate(
                [np.ones_like(u[:, :, :1]), np.tanh(u * 0.6), np.tanh(u * 0.6) ** 2],
                axis=2,
            )

        u, v = map(expand, (x, y))
        return (
            similarity(u, v) / u.shape[2],
            u @ u.transpose(0, 2, 1) / u.shape[2],
            v @ v.transpose(0, 2, 1) / u.shape[2],
        )

    text = combine([lexical(), signal(a.surface, b.surface)], [0.65, 0.35])
    if not a.hidden:
        return {"text": text}
    h = combine(
        [dense(x, y) for x, y in zip(a.hidden, b.hidden)], [0.16, 0.29, 0.4, 0.15]
    )
    resp = signal(a.responses, b.responses)
    return {
        "text": text,
        "hidden": h,
        "responses": resp,
        "joint": combine([text, h, resp], [0.15, 0.40, 0.45]),
    }


def banks(a, b):
    """Create competing kernels between query a and training b."""
    kernels = kernel_set(a, b)
    out = {}
    for name, (k, aa, bb) in kernels.items():
        flat = np.einsum("iaja->ij", k) * 0.25
        # Affine plus second order baseline on the same ordered stack.
        out[name + "_stack"] = [(flat + flat**2,) * 2, (flat,) * 2]
        avg, inter = channels(k, aa, bb)
        product = channels((k + 1) ** 2, (aa + 1) ** 2, (bb + 1) ** 2)
        out[name] = [(avg, inter), (avg + avg**2, inter * (1 + avg)), product]
        # A simple competitor can learn whether active/passive wording
        # preserves or reverses order, without any signed model responses.
        order = a.order[:, None] * b.order[None, :]
        out[name + "_order"] = [
            (avg, order * avg),
            (avg + avg**2, order * (avg + avg**2)),
        ]
    if "joint" in kernels:
        te, td = out["text"][0]
        he, hd = out["hidden"][0]
        re, rd = out["responses"][0]
        # Centered response of the two named slots and the final verification score.
        x, y = scale(a.responses, b.responses)
        u, v = (np.einsum("a,iaj->ij", PARITY, m) / 4 for m in (x, y))
        s = np.maximum(np.sqrt((v * v).mean(0)), 0.05)
        linear = (u / s) @ (v / s).T / 3
        out["profiles"] = [
            (0.30 * te + 0.45 * he + 0.25 * re, 0.60 * hd + 0.40 * linear),
            (0.25 * te + 0.50 * he + 0.25 * re, 0.25 * hd + 0.75 * rd),
            (0.55 * te + 0.35 * he + 0.10 * re, linear),
        ]
        out["augmented"] = [
            partition((1 + kernels[name][0]) ** power)
            for name in ("joint", "hidden", "responses", "text")
            for power in (2, 1, 3)
        ]
    return out


RIDGES = (0.02, 0.2, 2.0)


def solve(k, t, reg):
    return np.linalg.solve(k + reg * np.eye(len(k)), t)


def weighted_accuracy(y, z):
    return float(np.mean([(z[y == i] == i).mean() for i in np.unique(y)]))


def kernel(which, banks):
    return [p for name in which for p in banks[name]]


def decide(g, d, threshold):
    return np.where(g > threshold, (d < 0).astype(int), 2)


def fit_policy(bb, cb, y, v, which):
    """Fit two signed targets. Calibration selects parameters with balanced risk."""
    related = np.flatnonzero(y != 2)
    yg = np.where(y == 2, -1.0, 1.0)
    yd = np.where(y[related] == 0, 1.0, -1.0)
    best = [(-1, None), (-1, None)]
    for idx, ((train_g, train_d), (val_g, val_d)) in enumerate(
        zip(kernel(which, bb), kernel(which, cb))
    ):
        for reg in RIDGES:
            alpha = solve(train_g + 1, yg, reg)
            g = (val_g + 1) @ alpha
            for t in (0.0, -0.25, 0.25, -0.5, 0.5):
                score = weighted_accuracy((v != 2).astype(int), (g > t).astype(int))
                if score > best[0][0]:
                    best[0] = score, (idx, reg, t, alpha)
            beta = solve(train_d[np.ix_(related, related)], yd, reg)
            d = val_d[:, related] @ beta
            score = weighted_accuracy(v[v != 2], (d[v != 2] < 0).astype(int))
            if score > best[1][0]:
                w = np.zeros(len(y))
                w[related] = beta
                best[1] = score, (idx, reg, w)
    return best


def evaluate(model, kb, which):
    ks = kernel(which, kb)
    (_, (i, _, t, a)), (_, (j, _, b)) = model
    g = (ks[i][0] + 1) @ a - t
    d = ks[j][1] @ b
    if not np.isfinite(d).all() or not np.isfinite(g).all():
        raise ValueError("Invalid prediction")
    return g, d


def describe(model):
    (acc, (i, r, t, _)), (d, (j, q, _)) = model
    return dict(
        scope=dict(option=i, ridge=r, threshold=t, validation=acc),
        direction=dict(option=j, ridge=q, validation=d),
    )


DEFAULT = ("joint", "profiles", "hidden", "responses", "text")
