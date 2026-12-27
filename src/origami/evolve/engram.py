"""Verified incremental memory for one shared two-token Evolve receiver."""

from __future__ import annotations
from copy import deepcopy
import json
import math
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from .engine import Evolve, EvolveConfig
from .engram_memory import View, Memory, authorize, rank, cues, join
from .job import _key


def _rows(pairs):
    if not isinstance(pairs, (list, tuple)) or not 1 <= len(pairs) <= 256:
        raise ValueError("Use 1 to 256 pairs")
    if any(not isinstance(p, (tuple, list)) or len(p) != 2 for p in pairs):
        raise ValueError("Supply pairs in label order")
    return [s for p in pairs for s in p]


def _finite(x):
    if not np.isfinite(x).all():
        raise ValueError("Non-finite receiver")
    return x


class DynamicEngram:
    """One shared receiver. Use as a context manager. The verifier must be independent."""

    def __init__(
        self,
        model,
        *,
        labels=("A", "B"),
        backend="auto",
        device="auto",
        cap=0.12,
        max_weight_gb=6,
        site="block",
    ):
        if type(cap) not in (float, int) or not 0 < cap <= 0.5:
            raise ValueError("Use a positive relative cap <= 0.5")
        if (
            not isinstance(labels, (tuple, list))
            or len(labels) != 2
            or any(not isinstance(v, str) or not v.strip() for v in labels)
        ):
            raise ValueError("Supply two label strings")
        if site not in ("block", "readout", "direct"):
            raise ValueError("Choose block, readout or direct")
        self.site = site
        self.labels = tuple(labels)
        self.cap = cap
        self._net = n = Evolve(
            model,
            config=EvolveConfig(depth=2, rank=8, tokens=2, candidates=0),
            backend=backend,
            device=device,
            max_weight_gb=max_weight_gb,
        )
        try:
            ids = [n.tok.encode(s, add_special_tokens=False) for s in self.labels]
            if (
                any(
                    len(i) != 1
                    or i[0]
                    in (n.tok.eos_token_id, getattr(n.tok, "unk_token_id", None))
                    for i in ids
                )
                or ids[0] == ids[1]
            ):
                raise ValueError("Labels must be distinct single tokens")
            self._ids = [i[0] for i in ids]
            if n.backend == "mlx":
                import mlx.core as mx

                head = getattr(n.net, "lm_head", n.net.model.embed_tokens)
                if hasattr(head, "scales"):
                    raise ValueError("Use a dense unembedding")
                w = np.asarray(head.weight[mx.array(self._ids)].astype(mx.float32))
            else:
                head = n.net.lm_head
                w = head.weight[self._ids].detach().float().cpu().numpy()
            if getattr(head, "bias", None) is not None:
                raise ValueError("Use a bias-free readout")
            self._head = _finite(w.copy())
            self._axis = w[0] - w[1]
            if np.linalg.norm(self._axis) < 1e-6:
                raise ValueError("Identical label rows")
            self._binding = dict(
                site=site,
                model=n.profile,
                backend=n.backend,
                labels=list(self.labels),
                cap=cap,
                schema="origami.engram/1",
            )
            self._events = []
            self._bank = self._checks = self._active = None
            self._seen = set()
            self._closed = False
        except BaseException:
            n.close()
            raise

    def close(self):
        if not self._closed:
            self._net.close()
            self._bank = self._checks = self._active = None
            self._seen.clear()
            self._events.clear()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _tokens(self, prompts, seen=None):
        if self._closed:
            raise RuntimeError("Closed memory")
        if not isinstance(prompts, (list, tuple)) or not 1 <= len(prompts) <= 512:
            raise ValueError("Use 1 to 512 requests")
        if any(
            not isinstance(s, str) or not s.strip() or len(s) > 2048 for s in prompts
        ):
            raise ValueError("Invalid request")
        rows = self._net._prompts([s + "\nDecision:" for s in prompts], seen)
        if any(len(r[0]) > 256 for r in rows):
            raise ValueError("Request exceeds 256 tokens")
        return [r[0] for r in rows]

    def _view(self, prompts, ids=None):
        n = self._net
        if ids is None:
            ids = self._tokens(prompts)
        pools = []
        lasts = []
        for i in range(0, len(ids), 16):
            batch = ids[i : i + 16]
            lens = np.array(list(map(len, batch)))
            width = max(map(len, batch))
            array = np.array([r + [0] * (width - len(r)) for r in batch], np.int32)
            with n._original():
                if n.backend == "mlx":
                    import mlx.core as mx

                    h = n.net.model(mx.array(array)).astype(mx.float32)
                    lengths = mx.array(lens.astype(np.int32))
                    mask = mx.arange(width)[None, :] < lengths[:, None]
                    pooled = (h * mask[:, :, None]).sum(1) / lengths[:, None]
                    last = h[mx.arange(len(batch)), lengths - 1]
                    mx.eval(last, pooled)
                    pools.append(np.array(pooled, copy=True))
                    lasts.append(np.array(last, copy=True))
                else:
                    import torch

                    with torch.inference_mode():
                        inp = torch.tensor(array, dtype=torch.long, device=n.device)
                        h = n.net.model(
                            input_ids=inp, use_cache=False
                        ).last_hidden_state.float()
                        lengths = torch.as_tensor(lens, device=h.device)
                        mask = (
                            torch.arange(width, device=h.device)[None, :]
                            < lengths[:, None]
                        )
                        pools.append(
                            ((h * mask[:, :, None]).sum(1) / lengths[:, None])
                            .cpu()
                            .numpy()
                        )
                        lasts.append(
                            h[torch.arange(len(batch), device=h.device), lengths - 1]
                            .cpu()
                            .numpy()
                        )
            n.work["fit_positions"] += int(array.size)
        return View(
            _finite(np.vstack(pools)),
            _finite(np.vstack(lasts)),
            tuple(cues(p, n.tok.encode(p, add_special_tokens=False)) for p in prompts),
            tuple(tuple(r) for r in ids),
        )

    def _logits(self, h):
        z = _finite(h @ self._head.T)
        return z[:, 0] - z[:, 1]

    def _block(self, view, wanted):
        """Apply a bounded residual before the final block. Reread the true output."""
        n = self._net
        m = n.net.model
        scale = m.norm.weight
        if n.backend == "mlx":
            import mlx.core as mx

            scale = np.asarray(scale.astype(mx.float32))
        else:
            scale = scale.detach().float().cpu().numpy()
        normal = self._axis * scale
        norm2 = float(normal @ normal)
        if norm2 < 1e-12 or not math.isfinite(norm2):
            raise ValueError("Degenerate receiver")
        out = []
        rel = []

        def edit(last):
            # Linearize the final RMS scale. The attention and MLP still act.
            length = np.linalg.norm(last, axis=1)
            request = wanted[i : i + len(last)] * length / math.sqrt(last.shape[1])
            radius = 0.95 * self.cap * length * math.sqrt(norm2)
            return (np.clip(request, -radius, radius)[:, None] * normal / norm2).astype(
                np.float32
            )

        with n._original():
            for i in range(0, len(view), 16):
                batch = view.tokens[i : i + 16]
                pos = np.array([len(t) - 1 for t in batch], dtype=np.int32)
                w = int(max(pos)) + 1
                a = np.array([list(t) + [0] * (w - len(t)) for t in batch], np.int32)
                if n.backend == "mlx":
                    import mlx.core as mx
                    from mlx_lm.models.base import create_attention_mask

                    if (
                        getattr(m, "swa_idx", None) is not None
                        or getattr(m, "pipeline_size", 1) != 1
                    ):
                        raise ValueError("Use a full-attention decoder on one device")
                    x = m.embed_tokens(mx.array(a))
                    mask = create_attention_mask(x)
                    for layer in m.layers[:-1]:
                        x = layer(x, mask)
                    rows = mx.arange(len(batch))
                    col = mx.array(pos)
                    last = x[rows, col].astype(mx.float32)
                    y = (last + mx.array(edit(np.asarray(last)))).astype(x.dtype)
                    ratio = mx.linalg.norm(
                        y.astype(mx.float32) - last, axis=1
                    ) / mx.maximum(1e-12, mx.linalg.norm(last, axis=1))
                    x[rows, col] = mx.where(
                        (ratio <= self.cap)[:, None], y, last.astype(x.dtype)
                    )
                    rel.extend(
                        np.asarray(mx.where(ratio <= self.cap, ratio, 0)).tolist()
                    )
                    h = m.norm(m.layers[-1](x, mask)[rows, col]).astype(mx.float32)
                    out.append(np.array(h, copy=True))
                else:
                    import torch

                    def patch(module, args):
                        x = args[0]
                        rows = torch.arange(len(batch), device=x.device)
                        col = torch.as_tensor(pos, device=x.device)
                        last = x[rows, col].float()
                        y = (
                            last
                            + torch.tensor(edit(last.cpu().numpy()), device=x.device)
                        ).to(x.dtype)
                        ratio = (y.float() - last).norm(dim=1) / last.norm(
                            dim=1
                        ).clamp_min(1e-12)
                        rel.extend(
                            torch.where(ratio <= self.cap, ratio, 0).cpu().tolist()
                        )
                        new = x.clone()
                        new[rows, col] = torch.where(
                            (ratio <= self.cap)[:, None], y, last.to(x.dtype)
                        )
                        return (new, *args[1:])

                    with torch.inference_mode():
                        hook = m.layers[-1].register_forward_pre_hook(patch)
                        try:
                            y = m(
                                input_ids=torch.tensor(
                                    a, device=n.device, dtype=torch.long
                                ),
                                use_cache=False,
                            ).last_hidden_state
                            y = y[
                                torch.arange(len(batch), device=n.device),
                                torch.as_tensor(pos, device=n.device),
                            ]
                            out.append(y.float().cpu().numpy())
                        finally:
                            hook.remove()
                n.work["fit_positions"] += int(a.size)
        if len(rel) != len(view):
            raise ValueError("No unique receiver site")
        return _finite(np.vstack(out)), _finite(np.asarray(rel))

    def _apply(self, view, memory, ablate=None):
        h = view.last
        if memory is None:
            zeros = np.zeros(len(h))
            return h, zeros, zeros, zeros
        if self.site == "direct":
            z, _ = memory.evidence(view)
            zeros = np.zeros(len(h))
            return h, _finite(z), zeros, zeros
        if self.site == "block":
            z, g = memory.evidence(view)
            gate = np.clip(7 * np.abs(z) + 0.8 * g, 0, 1)
            if ablate == "reverse":
                z = -z
            if ablate == "off":
                gate = np.zeros_like(z)
            if ablate == "ungated":
                gate = np.ones_like(z)
            y, d = self._block(view, gate * (6 * np.tanh(3 * z) - self._logits(h)))
        else:
            y, z, gate = memory.read(view, self._axis, self.cap, ablate=ablate)
            d = np.linalg.norm(y - h, axis=1) / np.maximum(
                1e-12, np.linalg.norm(h, axis=1)
            )
        return y, z, gate, d

    def _margin(self, view, memory):
        h, z, _, _ = self._apply(view, memory)
        if self.site == "direct" and memory is not None:
            return z
        return self._logits(h)

    def predict(self, prompts, *, trace=False):
        """Constrained choice. Block mode rereads the input when memory is active."""
        view = self._view(prompts)
        h, z, gate, dose = self._apply(view, self._active)
        native = self._logits(h)
        direct = self.site == "direct" and self._active is not None
        margin = z if direct else native
        answers = [self.labels[int(m < 0)] for m in margin]
        if not trace:
            return answers
        return dict(
            answers=answers,
            before=self._logits(view.last).tolist(),
            after=native.tolist(),
            decision=margin.tolist(),
            source="memory" if direct else "model",
            gate=gate.tolist(),
            memory=z.tolist(),
            relative=dose.tolist(),
            version=len(self._events),
        )

    def _propose(self, teach, checks, verify):
        if not callable(verify):
            raise ValueError("Supply an independent checker")
        train, dev = _rows(teach), _rows(checks)
        if (
            sum(len(e["teach"]) for e in self._events) + len(teach) > 256
            or sum(len(e["checks"]) for e in self._events) + len(checks) > 256
        ):
            raise ValueError("Memory budget exhausted. Start a new bank.")
        seen = self._seen.copy()
        a, b = self._tokens(train, seen), self._tokens(dev, seen)
        for rows in (train, dev):
            for i, p in enumerate(rows):
                if (
                    verify(p, self.labels[i % 2]) is not True
                    or verify(p, self.labels[1 - i % 2]) is not False
                ):
                    raise ValueError("Unverified or ambiguous example")
        bank = join(self._bank, self._view(train, a))
        guard = join(self._checks, self._view(dev, b))
        old = len(guard) - len(dev)
        prior = self._margin(guard, self._active)
        proposals = []
        kinds = ("joint",) if self.site == "direct" else ("compact", "pruned", "joint")
        for kind in kinds:
            trial = Memory(bank, kind)
            margin = self._margin(guard, trial)
            decision = authorize(prior, margin, old)
            proposals.append((trial, margin, decision))
        return bank, guard, seen, old, proposals

    def teach(self, pairs, *, checks, verify, retain_evidence=False):
        """Verify each contrast, try consolidation and lookup, then commit or preserve."""
        t = perf_counter()
        if type(retain_evidence) is not bool:
            raise ValueError("Choose an explicit evidence policy")
        pairs, checks = deepcopy(pairs), deepcopy(checks)
        bank, guard, seen, old, proposals = self._propose(pairs, checks, verify)
        ok = [p for p in proposals if p[2]["accepted"]]
        # On equal counts prefer the compact projection. Only a better challenger
        # can justify storing the sparse index at inference.
        selected = max(ok, key=lambda p: rank(p[1], old)[:2]) if ok else None
        report = dict(
            action=selected[0].kind if selected else "preserve",
            candidates={
                m.kind: dict(r, support=m.support, removed=m.removed)
                for m, _, r in proposals
            },
            protected=old,
        )
        if selected or retain_evidence:
            self._events.append(
                dict(teach=pairs, checks=checks, action=report["action"])
            )
            self._bank, self._checks, self._seen = bank, guard, seen
            if selected:
                self._active = selected[0]
        return dict(report, version=len(self._events), seconds=perf_counter() - t)

    def correct(self, groups, *, checks, verify):
        """Discover the orientation of each pair from a unique external verdict."""
        if not callable(verify):
            raise ValueError("Supply a checker")
        prompts = _rows(groups)
        drafts = self.predict(prompts)
        ordered = []
        mistakes = 0
        for i in range(0, len(prompts), 2):
            pair = {}
            for j in (i, i + 1):
                p = prompts[j]
                hits = [y for y in self.labels if verify(p, y) is True]
                if len(hits) != 1 or hits[0] in pair:
                    raise ValueError("Ambiguous correction")
                mistakes += int(drafts[j] != hits[0])
                pair[hits[0]] = p
            ordered.append(tuple(pair[y] for y in self.labels))
        return dict(
            self.teach(ordered, checks=checks, verify=verify), mistakes=mistakes
        )

    def inherit(self, source, *, checks, verify, events=None, mode="relations"):
        """Recheck selected teaching contrasts with the receiving task's oracle.

        Pass a live source. "relations" transfers only the two questions together,
        permitting reversed answers. "answers" also requires identical label strings
        and agreement with the old answers. Checks always come from the destination.
        No old validation prompts, hidden states or active weights are imported.
        """
        if not isinstance(source, DynamicEngram) or source is self or source._closed:
            raise ValueError("Supply a separate live memory")
        if mode not in ("relations", "answers"):
            raise ValueError("Choose relations or answers")
        if events is None:
            events = list(range(1, len(source._events) + 1))
        if (
            not isinstance(events, (list, tuple))
            or not events
            or any(
                type(i) is not int or not 1 <= i <= len(source._events) for i in events
            )
            or len(set(events)) != len(events)
        ):
            raise ValueError("Use distinct, one-based event numbers")
        pairs = [tuple(p) for i in events for p in source._events[i - 1]["teach"]]
        if mode == "answers":
            if source.labels != self.labels:
                raise ValueError("Receiver labels changed")
            report = self.teach(pairs, checks=checks, verify=verify)
        else:
            report = self.correct(pairs, checks=checks, verify=verify)
        return dict(report, source_events=list(events), transferred=mode)

    def _rebuild(self, events, verify):
        if self._closed:
            raise RuntimeError("Closed memory")
        saved = self._bank, self._checks, self._active, self._seen, self._events
        self._bank = self._checks = self._active = None
        self._seen = set()
        self._events = []
        try:
            for e in events:
                report = self.teach(
                    e["teach"], checks=e["checks"], verify=verify, retain_evidence=True
                )
                if report["action"] != e["action"]:
                    raise ValueError("Cannot reproduce promotion")
        except BaseException:
            self._bank, self._checks, self._active, self._seen, self._events = saved
            raise

    def rollback(self, *, verify):
        """Revalidate and restore the preceding version, including its protection panel."""
        if not self._events:
            raise ValueError("No saved event")
        self._rebuild(self._events[:-1], verify)
        return len(self._events)

    def save(self, path):
        """Write a new private replay log with raw teaching and check prompts."""
        if self._closed:
            raise RuntimeError("Closed memory")
        record = dict(binding=self._binding, events=self._events)
        blob = json.dumps(
            dict(record=record, digest=_key(record)), ensure_ascii=False
        ).encode()
        if len(blob) > 16 * 1024**2:
            raise ValueError("Oversized memory")
        with os.fdopen(
            os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        ) as f:
            f.write(blob)
        return Path(path)

    def restore(self, path, *, verify):
        if self._events:
            raise ValueError("Restore to a fresh session")
        if not callable(verify):
            raise ValueError("Supply an independent checker")
        with Path(path).open("rb") as f:
            blob = f.read(16 * 1024**2 + 1)
        if len(blob) > 16 * 1024**2:
            raise ValueError("Oversized memory")
        archive = json.loads(blob)
        record = archive["record"]
        if (
            _key(record) != archive["digest"]
            or record["binding"] != self._binding
            or not isinstance(record["events"], list)
            or len(record["events"]) > 256
        ):
            raise ValueError("Incompatible memory or changed record")
        self._rebuild(record["events"], verify)
        return len(self._events)
