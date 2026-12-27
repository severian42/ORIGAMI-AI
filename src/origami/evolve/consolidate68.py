"""One bounded, reversible, pooled rank-one transformation before the last block."""

from pathlib import Path
from time import perf_counter
import os, re, hashlib
import numpy as np
from .engram import DynamicEngram, _rows, _finite
from .engram_memory import targets
from .job import _key
from .residual68 import LastBlock

MODES = ("elastic", "rigid", "plain", "joint", "replay", "new")
GUARDS = ("strict", "pairs", "off")


def inverse(minus, zero, plus):
    """Normalized control near the label crossing, from measured local slopes."""
    slope = np.where(zero >= 0, zero - minus, plus - zero) / 0.4
    valid = (minus < zero) & (zero < plus) & (slope > 1e-5)
    return (
        np.where(valid, np.clip(-zero / np.maximum(slope, 1e-5), -0.4, 0.4), 0),
        valid,
    )


def solve(x, b, y, n, prior, mode, ridge):
    """Regression in a measured receiver coordinate with one-sided old targets."""
    if mode in ("plain", "replay"):
        b = np.zeros_like(b)
    if mode == "new":
        x, b, y = x[-n:], b[-n:], y[-n:]
    old = len(x) - n
    start = prior if mode in ("elastic", "plain", "rigid") else np.zeros_like(prior)
    base = x @ start
    desired = b + 0.58 * y
    # Fit the new task first. Project old targets into sign-preserving
    # intervals, then repeatedly refit the minimum ridge correction.
    gram = x @ x.T
    reg = gram + ridge * np.eye(len(x))

    def correction(goal):
        return np.linalg.solve(reg, goal - base)

    if old and mode in ("elastic", "plain", "rigid"):
        sy = y[:old]
        center = b[:old]
        bound = np.clip(0.7 * sy * (base[:old] - center), 0.15, 0.52)
        alpha = np.zeros(len(x))
        alpha[old:] = np.linalg.solve(reg[old:, old:], desired[old:] - base[old:])
        for _ in range(6):
            candidate = base[:old] + gram[:old] @ alpha
            goal = center + sy * np.maximum(bound, sy * (candidate - center))
            desired[:old] = base[:old] if mode == "rigid" else goal
            alpha = correction(desired)
    else:
        alpha = correction(desired)
    return _finite(start + x.T @ alpha)


def protect(prior, proposal, old_x, before, slope, anchor):
    """Project an update onto observed answers. Solve on the small row Gram matrix."""
    if anchor == "none" or not len(before):
        return proposal
    keep = before * targets(len(before)) > 0
    if not keep.any():
        return proposal
    x = old_x[keep]
    move = x @ (proposal - prior)
    if anchor == "pin":
        desired = np.zeros_like(move)
    else:
        # Allow confidence to move provided the measured margin has slack.
        # A non-monotone response or saturated edit cannot justify this local approximation.
        sign = np.sign(before[keep])
        slack = 0.55 * np.abs(before[keep]) / np.maximum(slope[keep], 1e-6)
        desired = sign * np.maximum(move * sign, -slack)
        valid = (slope[keep] > 1e-6) & (np.abs(x @ prior) < 1.0)
        desired = np.where(valid, desired, 0.0)
    k = x @ x.T
    adjustment = x.T @ np.linalg.solve(k + 1e-7 * np.eye(len(x)), desired - move)
    return _finite(proposal + adjustment)


def assess(before, z, n, guard):
    sign = targets(len(before))
    a, b = before * sign > 0, z * sign > 0
    pairs = a[:-n].reshape(-1, 2).all(1)
    lost = a[:-n] & ~b[:-n]
    old_pair_loss = int((pairs & ~b[:-n].reshape(-1, 2).all(1)).sum())
    veto = {"strict": lost.any(), "pairs": old_pair_loss > 0, "off": False}[guard]
    gain = int(b[-n:].sum()) - int(a[-n:].sum())
    ok = guard == "off" or (not veto and gain > 0)
    score = [
        int(b.sum()),
        int(b.reshape(-1, 2).all(1).sum()),
        gain,
        float(np.mean(np.clip(sign * z, -2, 2))),
    ]
    return dict(
        eligible=bool(ok),
        lost=int(lost.sum()),
        broken_pairs=old_pair_loss,
        gain=gain,
        score=score,
    )


def amplitudes(tape, w):
    return np.clip(tape.x @ w, -1, 1)


def numeric_view(texts, axis):
    """Optional observed number × word interactions. No task identity or cutoff."""
    out = np.zeros((len(texts), 4096))
    for i, text in enumerate(texts):
        numbers = re.findall(r"(?<![\w.])[+-]?\d+(?:\.\d+)?(?!\w)", text)
        if len(numbers) != 1:
            continue
        v = float(numbers[0])
        if not np.isfinite(v):
            continue
        u = float(np.clip((v - axis[0]) / axis[1], -4, 4))
        for token in set(re.findall(r"[^\W\d_]+", text.casefold())):
            j = (
                int.from_bytes(
                    hashlib.blake2b(token.encode(), digest_size=4).digest(), "little"
                )
                % 2048
            )
            out[i, j] = 1.0
            out[i, 2048 + j] = u
    return out


class InvariantConsolidator:
    """Teach up to eight verified binary skills in one shared residual adapter."""

    def __init__(
        self,
        model,
        *,
        labels=("A", "B"),
        backend="auto",
        device="auto",
        mode="joint",
        guard="strict",
        anchor="cone",
        ridge=0.08,
        cap=0.16,
        numeric=None,
        max_weight_gb=6,
    ):
        if (
            mode not in MODES
            or guard not in GUARDS
            or anchor not in ("cone", "pin", "none")
        ):
            raise ValueError("Unknown objective or guard")
        if (
            type(ridge) not in (int, float)
            or not 1e-6 <= ridge <= 10
            or type(cap) not in (int, float)
            or not 0.01 <= cap <= 0.25
        ):
            raise ValueError("Invalid regularization or edit cap")
        if numeric is not None:
            if (
                not isinstance(numeric, (list, tuple))
                or len(numeric) != 2
                or any(
                    type(x) not in (int, float) or not np.isfinite(x) for x in numeric
                )
                or numeric[1] <= 0
            ):
                raise ValueError("Use a finite numeric center and positive scale")
            numeric = list(map(float, numeric))
        self._numeric = numeric
        self._r = DynamicEngram(
            model,
            backend=backend,
            device=device,
            labels=labels,
            cap=cap,
            max_weight_gb=max_weight_gb,
        )
        try:
            self._layer = LastBlock(self._r)
            self._identity = dict(
                self._r._binding,
                schema="origami.invariant_consolidation/1",
                features=self._layer.width + (4096 if numeric else 0),
                numeric=numeric,
            )
            self._mode, self._guard, self._ridge = mode, guard, ridge
            self._anchor = anchor
            self._history = []
            self._initial = np.zeros(self._identity["features"])
            self._mounted = None
        except BaseException:
            self._r.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._history.clear()
        self._mounted = None
        self._layer = None
        self._r.close()

    def _open(self):
        if self._layer is None:
            raise RuntimeError("Closed consolidator")

    @property
    def version(self):
        return len(self._history)

    @property
    def labels(self):
        return self._r.labels

    def _weights(self, version=None):
        self._open()
        if version is None:
            if self._mounted is not None:
                return self._mounted
            version = self.version
        if type(version) is not int or not 0 <= version <= self.version:
            raise ValueError("Unknown version")
        return self._history[version - 1]["w"] if version else self._initial

    def _capture(self, prompts, ids):
        tape = self._layer.capture(ids)
        if self._numeric is not None:
            tape.x = np.column_stack([tape.x, numeric_view(prompts, self._numeric)])
        return tape

    def _verify(self, prompts, verify, seen):
        ids = self._r._tokens(prompts, seen)
        if not callable(verify):
            raise ValueError("Need an independent verifier")
        for i, t in enumerate(prompts):
            if (
                verify(t, self.labels[i % 2]) is not True
                or verify(t, self.labels[1 - i % 2]) is not False
            ):
                raise ValueError("Ambiguous or unverified example")
        return ids

    def teach(self, pairs, *, checks, verify):
        """Fit on teaching pairs, constrain using prior checks, select with fresh checks."""
        self._open()
        if self._mounted is not None:
            raise RuntimeError("Loaded receiver is inference-only")
        if self.version >= 8:
            raise ValueError("Eight-lesson budget exhausted")
        x, g = _rows(pairs), _rows(checks)
        if not 16 <= len(x) <= 64 or not 4 <= len(g) <= 24:
            raise ValueError("Need 8..32 training pairs and 2..12 check pairs")
        t = perf_counter()
        seen = set(self._history[-1]["seen"]) if self.version else set()
        train_ids = self._verify(x, verify, seen)
        guard_ids = self._verify(g, verify, seen)
        t1 = perf_counter()
        layer = self._layer
        previous = layer.cost.copy()
        train = self._capture(x, train_ids)
        check = self._capture(g, guard_ids)
        t2 = perf_counter()
        if self._mode in ("replay", "plain"):
            z = []
            b = np.zeros(len(x))
            valid = None
        else:
            z = [layer.read(train, np.full(len(x), v))[0] for v in (-0.4, 0, 0.4)]
            b, valid = inverse(*z)
        if self._anchor == "cone":
            minus, zero, plus = [
                layer.read(check, np.full(len(g), v))[0] for v in (-0.4, 0, 0.4)
            ]
            slope = np.where(
                (minus < zero) & (zero < plus),
                np.maximum(plus - zero, zero - minus) / 0.4,
                0.0,
            )
        else:
            slope = np.zeros(len(g))
        t3 = perf_counter()
        X = np.vstack([h["x"] for h in self._history] + [train.x])
        B = np.concatenate([h["b"] for h in self._history] + [b])
        prior = self._weights()
        proposal = solve(X, B, targets(len(X)), len(x), prior, self._mode, self._ridge)
        t4 = perf_counter()
        tapes = [h["check"] for h in self._history] + [check]

        def read(w):
            return np.concatenate([layer.read(k, amplitudes(k, w))[0] for k in tapes])

        before = read(prior)
        raw = proposal
        if self.version:
            proposal = protect(
                prior,
                proposal,
                np.vstack([k.x for k in tapes[:-1]]),
                before[: -len(g)],
                np.concatenate([h["slope"] for h in self._history]),
                self._anchor,
            )
        chosen = None
        best = None
        current = prior
        attempts = []
        for gain in (1.0, 0.5, 0.2):
            w = prior + gain * (proposal - prior)
            margins = read(w)
            info = assess(before, margins, len(g), self._guard)
            attempts.append(dict(scale=gain, margins=margins.tolist(), **info))
            if info["eligible"] and (best is None or best < info["score"]):
                chosen = len(attempts) - 1
                current = w
                best = info["score"]
        self._history.append(
            dict(w=current, x=train.x, b=b, check=check, seen=seen, slope=slope)
        )
        costs = {k: v - previous[k] for k, v in layer.cost.items()}
        return dict(
            version=self.version,
            action="learn" if chosen is not None else "preserve",
            chosen=chosen,
            attempts=attempts,
            before=before.tolist(),
            new_checks=len(g),
            crossing=b.tolist(),
            responses=[a.tolist() for a in z],
            monotone=int(valid.sum()) if valid is not None else None,
            projected=float(np.linalg.norm(proposal - raw)),
            slope=slope.tolist(),
            delta=float(np.linalg.norm(current - prior)),
            verification_calls=2 * (len(x) + len(g)),
            cost=costs,
            seconds=dict(
                verify=t1 - t,
                features=t2 - t1,
                calibrate=t3 - t2,
                solve=t4 - t3,
                select=perf_counter() - t4,
            ),
        )

    def rollback(self):
        self._open()
        if not self.version:
            raise ValueError("No prior lesson")
        self._history.pop()
        return self.version

    def predict(self, prompts, *, version=None, trace=False):
        w = self._weights(version)
        tape = self._capture(prompts, self._r._tokens(prompts))
        z, ratio, _ = self._layer.read(tape, amplitudes(tape, w))
        result = [self.labels[int(v < 0)] if v else None for v in z]
        return (
            dict(answers=result, margins=z.tolist(), relative_edit=ratio.tolist())
            if trace
            else result
        )

    def audit(self, lessons, *, verify):
        """Reread independent prompts at all stages. Audit has no effect on selection."""
        self._open()
        if (
            not self.version
            or not isinstance(lessons, (list, tuple))
            or len(lessons) != self.version
        ):
            raise ValueError("Supply one audit set per attempted lesson")
        groups = [_rows(g) for g in lessons]
        prompts = [s for g in groups for s in g]
        ids = self._verify(prompts, verify, set(self._history[-1]["seen"]))
        tape = self._capture(prompts, ids)
        return self._trajectory(tape, list(map(len, groups)))

    def _trajectory(self, tape, sizes):
        margins = []
        moves = []
        strengths = []
        details = []
        previous = None
        for j in range(self.version + 1):
            a = amplitudes(tape, self._weights(j))
            z, move, h = self._layer.read(tape, a)
            margins.append(z.tolist())
            moves.append(move.tolist())
            strengths.append(a.tolist())
            if j:
                start = sum(sizes[: j - 1])
                end = start + sizes[j - 1]
                details.append(h[start:end].astype(float))
            if (
                previous is not None
                and self._weights(j) is self._weights(j - 1)
                and margins[-1] != previous
            ):
                raise ValueError("Veto altered margins")
            previous = margins[-1]
        sign = targets(len(tape.ids))
        ok = np.array(margins) * sign > 0
        neg = self._layer.read(tape, -a)[0] if self.version else -z
        records = []
        for j, old in enumerate(details, 1):
            i = sum(sizes[: j - 1])
            sl = slice(i, i + len(old))
            end = h[sl].astype(float)
            # Centered linear kernel alignment on the same examples at two checkpoints.
            u = old - old.mean(0)
            v = end - end.mean(0)
            p = u @ u.T
            q = v @ v.T
            denom = np.linalg.norm(p) * np.linalg.norm(q)
            change = np.linalg.norm(end - old, axis=1) / np.maximum(
                np.linalg.norm(old, axis=1), 1e-12
            )
            stable = ok[j, sl] & ok[-1, sl]
            lost = ok[j, sl] & ~ok[j:, sl].all(0)
            records.append(
                dict(
                    lesson=j,
                    immediate=int(ok[j, sl].sum()),
                    final=int(ok[-1, sl].sum()),
                    lost_later=np.flatnonzero(lost).tolist(),
                    stable_count=int(stable.sum()),
                    relative_change_on_stable=(
                        float(change[stable].mean()) if stable.any() else None
                    ),
                    cka=float(np.sum(p * q) / denom) if denom > 0 else None,
                    relative_changes=change.tolist(),
                )
            )
        return dict(
            sizes=sizes,
            margins=margins,
            amplitudes=strengths,
            edits=moves,
            reverse=neg.tolist(),
            lessons=records,
            correct=ok.sum(1).tolist(),
            complete=ok.reshape(len(ok), -1, 2).all(2).sum(1).tolist(),
            any_old_loss=any(r["lost_later"] for r in records),
        )

    def save_receiver(self, path):
        """Export a prompt-free adapter in a new local file. Research use only."""
        from safetensors.numpy import save

        w = self._weights()
        if self._mounted is not None or not self.version or not np.any(w):
            raise ValueError("No retained training update")
        key = _key([self._identity, w.tolist()])
        blob = save(
            dict(adapter=w), metadata=dict(identity=_key(self._identity), digest=key)
        )
        with os.fdopen(
            os.open(path, os.O_EXCL | os.O_CREAT | os.O_WRONLY, 0o600), "wb"
        ) as f:
            f.write(blob)
        return key

    def load_receiver(self, path):
        """Load a trusted, matching weights-only adapter for prediction on a fresh receiver."""
        from safetensors import safe_open

        self._open()
        if self.version or self._mounted is not None:
            raise ValueError("Use a fresh receiver")
        p = Path(path)
        if not p.is_file() or p.stat().st_size > self._initial.nbytes + 4096:
            raise ValueError("Invalid checkpoint size")
        with safe_open(str(p), framework="np") as f:
            if list(f.keys()) != ["adapter"]:
                raise ValueError("Wrong tensor schema")
            w = _finite(f.get_tensor("adapter"))
            meta = f.metadata()
        if w.shape != self._initial.shape or w.dtype != np.float64 or not np.any(w):
            raise ValueError("Invalid adapter")
        key = _key([self._identity, w.tolist()])
        if meta != dict(identity=_key(self._identity), digest=key):
            raise ValueError(
                "Wrong model, input features, backend, cap, labels or weights"
            )
        self._mounted = w.copy()
        return key
