"""Frozen response profiles. All target indices are strictly next-token indices."""

from __future__ import annotations
import re
import numpy as np


def readings(n, rows, labels, ids):
    """Return two order margins and per-token log scores in both directions."""
    sequences, sites, work = (
        [],
        [],
        dict(sequences=0, tokens=0, padded=0, projections=0),
    )

    def encode(text):
        return n.tok.encode(text, add_special_tokens=False)

    def add(prefix, target=None):
        p = encode(prefix)
        tail = encode(" " + target) if target is not None else []
        if (
            not p
            or (target is not None and not tail)
            or len(p) + len(tail) > min(256, n.cfg.max_length)
        ):
            raise ValueError("Empty or oversized token sequence")
        sequences.append(p + tail[:-1])
        sites.append((len(p) - 1, tail))

    for premise, a, b in rows:
        for first, second in ((a, b), (b, a)):
            add(
                f"{premise}\nWhat follows?\n{labels[0]}. {first}\n{labels[1]}. {second}\nAnswer:"
            )
        for x in (a, b):
            add(premise + " As a result,", x)
        for x in (a, b):
            add(x + " This happened because", premise)
    # Keep only scored projections. Reading the right-padded suffix would leak length.
    vals = []
    with n._original():
        for k in range(0, len(sequences), 12):
            seq = sequences[k : k + 12]
            width = max(map(len, seq))
            padded = np.asarray(
                [x + [0] * (width - len(x)) for x in seq], dtype=np.int32
            )
            work["sequences"] += len(seq)
            work["tokens"] += sum(map(len, seq))
            work["padded"] += padded.size
            i, j, y, lengths = [], [], [], []
            for r, (start, tail) in enumerate(sites[k : k + len(seq)]):
                for offset, t in enumerate(tail or [ids[0]]):
                    i.append(r)
                    j.append(start + offset)
                    y.append(t)
                lengths.append(len(tail))
            work["projections"] += len(y)
            pieces = []
            if n.backend == "mlx":
                import mlx.core as mx

                h = n.net.model(mx.array(padded))[mx.array(i), mx.array(j)]
                for a in range(0, len(y), 64):
                    z = n._project(h[a : a + 64])
                    v = z[mx.arange(len(z)), mx.array(y[a : a + 64])]
                    part = mx.stack(
                        [v - mx.logsumexp(z, axis=1), z[:, ids[0]] - z[:, ids[1]]],
                        axis=1,
                    )
                    mx.eval(part)
                    pieces.append(np.array(part))
            else:
                import torch

                with torch.inference_mode():
                    h = n.net.model(
                        input_ids=torch.as_tensor(
                            padded, dtype=torch.long, device=n.device
                        ),
                        use_cache=False,
                    ).last_hidden_state[i, j]
                    for a in range(0, len(y), 64):
                        z = n.net.lm_head(h[a : a + 64]).float()
                        v = z[
                            torch.arange(len(z), device=z.device),
                            torch.tensor(y[a : a + 64], device=z.device),
                        ]
                        pieces.append(
                            torch.stack(
                                [
                                    v - torch.logsumexp(z, dim=1),
                                    z[:, ids[0]] - z[:, ids[1]],
                                ],
                                dim=1,
                            )
                            .cpu()
                            .numpy()
                        )
            score = np.concatenate(pieces)
            if not np.isfinite(score).all():
                raise ValueError("Nonfinite model response")
            pos = 0
            for m in lengths:
                vals.append(
                    score[pos : pos + m, 0].tolist() if m else float(score[pos, 1])
                )
                pos += max(m, 1)
    n.work["fit_positions"] += work["padded"]
    return [vals[x : x + 6] for x in range(0, len(vals), 6)], work


def features(raw, row):
    ab, ba, f, g, r, s = raw

    def words(x):
        return set(re.findall(r"\w+", x.casefold()))

    def match(x):
        p, q = words(row[0]), words(x)
        return len(p & q) / max(1, len(p | q))

    return [
        (ab - ba) / 2,
        sum(f) / len(f) - sum(g) / len(g),
        sum(r) - sum(s),
        match(row[1]) - match(row[2]),
    ]
