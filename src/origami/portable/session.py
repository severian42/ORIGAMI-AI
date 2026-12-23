"""Portable, locally owned inference sessions."""

from dataclasses import dataclass
from functools import wraps
import hashlib, threading, time
import numpy as np
from .inverse import Target, solve
from .backend import TorchDecoder, AppleDecoder
from .direction import Transform, projected, unit


def _finite(value, low, high):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"Expected a number between {low} and {high}")


def _serial(fn):
    @wraps(fn)
    def call(self, *a, **kw):
        with self._lock:
            if self._backend is None:
                raise RuntimeError("Session is closed")
            return fn(self, *a, **kw)

    return call


def _divergence(a, b):
    def probs(z):
        z = z.astype(float) - z.max()
        x = np.exp(z)
        return x / x.sum()

    p, q = probs(a), probs(b)
    mean = 0.5 * (p + q)

    def kl(x):
        i = x > 0
        return (x[i] * np.log2(x[i] / mean[i])).sum()

    return float(max(0, 0.5 * (kl(p) + kl(q))))


@dataclass(frozen=True)
class CheckedProposal:
    proposal: str | None
    answer: str | None
    disposition: str
    reason: str


@dataclass(frozen=True)
class Ranking:
    order: tuple[tuple[str, float], ...]
    answer: str | None
    reason: str

    def checked(self, validate):
        """Require an explicit task check on the proposed winner. Never promote a runner-up."""
        if not callable(validate):
            raise TypeError("Expected a candidate validator")
        if self.answer is None:
            return CheckedProposal(None, None, "abstain", self.reason)
        ok = validate(self.answer)
        if type(ok) is not bool:
            raise TypeError("Validator must return a boolean")
        if not ok:
            return CheckedProposal(self.answer, None, "reject", "failed_task_check")
        return CheckedProposal(self.answer, self.answer, "accept", "passed_task_check")


@dataclass(frozen=True)
class Plan:
    profile: str
    protected: tuple[str, ...]
    action: str
    transform: Transform | None
    strength: float
    layer: int
    reason: str
    trials: tuple[dict, ...]
    reads: int


def _key(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def _score_trial(base, changed, targets, goal, min_gain, max_js, s, layer):
    n = len(targets)
    drifts = [_divergence(a, b) for a, b in zip(base[n:], changed[n:])]
    flips = sum(int(a.argmax() != b.argmax()) for a, b in zip(base[n:], changed[n:]))
    gains = [
        float((changed[i][u] - changed[i][v]) - (base[i][u] - base[i][v]))
        for i, (_, u, v) in enumerate(targets)
    ]
    safe = not flips and max(drifts) <= max_js
    useful = min(gains) >= 0 and np.mean(gains) >= min_gain and max(gains) > 0
    hits = sum(int(changed[i].argmax() == u) for i, (_, u, _) in enumerate(targets))
    lost = sum(
        int(base[i].argmax() == u and changed[i].argmax() != u)
        for i, (_, u, _) in enumerate(targets)
    )
    useful = bool(
        useful
        and not lost
        and (
            goal == "margin"
            or hits == n
            and any(base[i].argmax() != u for i, (_, u, _) in enumerate(targets))
        )
    )
    return dict(
        strength=s,
        layer=layer,
        gains=gains,
        protected_flips=flips,
        worst_js=max(drifts),
        safe=safe,
        goal=goal,
        correct=hits,
        total=n,
        lost=lost,
        useful=useful,
    )


class Session:
    def __init__(self, backend):
        self._backend = backend
        self._lock = threading.RLock()
        n = backend.depth
        if n < 4:
            raise ValueError("Need at least four decoder layers")
        self.layers = (n // 4, n // 2, 3 * n // 4)
        self.width = backend.width
        signature = f"paired-v1/{backend.kind}/{backend.dtype}/{backend.device}/{backend.fingerprint}"
        self.profile = hashlib.sha256(signature.encode()).hexdigest()
        from importlib.metadata import version, PackageNotFoundError

        packages = ["numpy", "tokenizers"]
        packages += (
            ["mlx", "mlx-lm"]
            if backend.kind.startswith("mlx/")
            else ["torch", "transformers"]
        )
        versions = {}
        for name in packages:
            try:
                versions[name] = version(name)
            except PackageNotFoundError:
                continue
        self.info = dict(
            versions=versions,
            backend=backend.kind,
            device=backend.device,
            dtype=backend.dtype,
            depth=n,
            width=self.width,
            layers=self.layers,
            profile=self.profile,
        )
        self._work = dict(prefills=0, prompt_tokens=0, generated_tokens=0, edits=0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            self._backend = None

    @property
    def work(self):
        with self._lock:
            return dict(self._work)

    def _check(self, relation):
        if not isinstance(relation, Transform) or (
            relation.profile,
            relation.layers,
            relation.width,
        ) != (self.profile, self.layers, self.width):
            raise ValueError("Transformation belongs to another checkpoint or runtime")

    def _valid_input(self, x):
        return isinstance(x, str)

    def _ids(self, text, extra=0):
        if not isinstance(text, str) or not text.strip() or len(text) > 32768:
            raise ValueError("Supply plain nonempty text up to 32768 characters")
        ids = self._backend.encode(text)
        if not ids or len(ids) + extra > self._backend.context:
            raise ValueError(
                "Prompt exceeds session limit. Shorten the input or output."
            )
        return ids

    def _run(
        self,
        ids,
        edit=None,
        steps=0,
        measure=False,
        flow=None,
        readout=None,
        positions=None,
        receiver=False,
    ):
        self._work["prefills"] += 1
        self._work["prompt_tokens"] += len(ids)
        self._work["edits"] += int(edit is not None)
        h, z, tokens = self._backend.run(
            ids,
            (
                (*self.layers, self._backend.depth)
                if receiver
                else (self.layers if measure else ())
            ),
            edit,
            steps,
            **({"flow": flow} if flow is not None else {}),
            **({"positions": positions} if positions is not None else {}),
            **({"readout": readout} if readout is not None else {}),
        )
        self._work["generated_tokens"] += len(tokens)
        if not np.isfinite(z).all() or not all(
            np.isfinite(x).all() for x in h.values()
        ):
            raise ArithmeticError("Non-finite model readout")
        return h, z, tokens

    def _capture(self, texts, *, tokens=None):
        # Per-operation deduplication only. Discard prompts and states on return.
        ids = {s: self._ids(s) for s in dict.fromkeys(texts)}
        if sum(map(len, ids.values())) > 16384:
            raise ValueError("Reduce the batch below 16384 distinct prompt tokens")
        if tokens is not None:
            tokens.update({s: tuple(seq) for s, seq in ids.items()})
        states = {}
        for s, seq in ids.items():
            h, _, _ = self._run(seq, measure=True)
            states[s] = np.stack([h[k] for k in self.layers])
        return states

    @_serial
    def reflect(self, question, choices=None, *, compare=False):
        """Audit a short answer with a temporary edit and a clean replay."""
        from .agent import _reflect

        return _reflect(self, question, choices, compare=compare)

    @_serial
    def states(self, texts, *, layer=None, pooled=False):
        """Copy a [texts, width] matrix at a measured layer for offline diagnostics."""
        if (
            not isinstance(texts, (tuple, list))
            or not 1 <= len(texts) <= 256
            or not all(self._valid_input(x) for x in texts)
            or type(pooled) is not bool
        ):
            raise ValueError("Supply 1–256 texts and a Boolean pooling flag")
        layer = self.layers[1] if layer is None else layer
        self._edit(None, 0, layer)
        i = self.layers.index(layer)
        data = self._capture(texts)
        return np.stack([data[s][i, int(pooled)] for s in texts])

    @_serial
    def measure(self, first, second):
        """Cosine response by depth. No task labels or universal similarity scale."""
        data = self._capture([first, second])
        a, b = unit(data[first]), unit(data[second])
        scores = (a * b).sum(-1).clip(-1, 1)
        return dict(
            layers=self.layers, last=scores[:, 0].tolist(), pooled=scores[:, 1].tolist()
        )

    @_serial
    def learn(self, pairs, *, protect=()):
        """Learn how one language state changes into another. Base parameters stay frozen."""
        for rows in (pairs, protect):
            if (
                type(rows) not in (tuple, list)
                or len(rows) > 64
                or any(
                    type(r) not in (tuple, list)
                    or len(r) != 2
                    or not all(self._valid_input(s) for s in r)
                    or r[0] == r[1]
                    for r in rows
                )
            ):
                raise ValueError(
                    "Expected up to 64 distinct before/after pairs per group"
                )
        if not pairs:
            raise ValueError("Supply a positive example")
        tokens = {}
        data = self._capture(
            [s for row in (*pairs, *protect) for s in row], tokens=tokens
        )

        def distinct(group):
            return len({(tokens[a], tokens[b]) for a, b in group})

        if any(distinct(group) < len(group) for group in (pairs, protect)):
            import warnings

            warnings.warn(
                "Repeated pairs reweight the fit. Check unique_examples and unique_protected.",
                stacklevel=2,
            )

        def group(rows):
            return np.asarray([[data[s][:, 0] for s in r] for r in rows])

        w, c = projected(group(pairs), group(protect))
        return Transform(
            self.profile,
            self.layers,
            self.width,
            w.tobytes(),
            len(pairs),
            len(protect),
            c,
            distinct(pairs),
            distinct(protect),
        )

    @_serial
    def rank(self, source, candidates, *, relation=None, min_gap=0.01):
        """Order candidates by directed change or by pooled similarity."""
        _finite(min_gap, 0, 2)
        if (
            type(candidates) not in (list, tuple)
            or not 2 <= len(candidates) <= 64
            or not all(self._valid_input(s) for s in candidates)
            or len(set(candidates)) != len(candidates)
        ):
            raise ValueError("Supply 2–64 distinct candidate strings")
        if relation is not None:
            self._check(relation)
        states = self._capture([source, *candidates])
        a = unit(states[source])

        def score(t):
            b = unit(states[t])
            if relation is None:
                return float((a[:, 1] * b[:, 1]).sum(-1).mean())
            change = unit(b[:, 0] - a[:, 0])
            return float(
                np.average(
                    (change * relation.vectors).sum(-1), weights=relation.coherence
                )
            )

        rows = tuple(sorted(((s, score(s)) for s in candidates), key=lambda x: -x[1]))
        ok = rows[0][1] - rows[1][1] > min_gap and (relation is None or rows[0][1] > 0)
        return Ranking(
            rows, rows[0][0] if ok else None, "separated" if ok else "ambiguous"
        )

    @_serial
    def reconstruct(self, source, relation, *, also=(), max_disagreement=0.05):
        """Solve before seeing candidates. A path takes one transform or a list in order."""
        _finite(max_disagreement, 0, 0.99)
        if not isinstance(also, (list, tuple)) or len(also) > 7:
            raise ValueError("Up to seven additional reference paths")
        paths = []
        for item in [(source, relation), *also]:
            if (
                not isinstance(item, (tuple, list))
                or len(item) != 2
                or not self._valid_input(item[0])
            ):
                raise ValueError("Each reference needs a source and a path")
            name, path = item
            if isinstance(path, Transform):
                path = [path]
            if not isinstance(path, (tuple, list)) or not 1 <= len(path) <= 8:
                raise ValueError("Use one to eight ordered transformations per path")
            for r in path:
                self._check(r)
            paths.append((name, path))
        tokens = {}
        target = solve(
            self._capture([name for name, _ in paths], tokens=tokens),
            paths,
            self.profile,
            self.layers,
            self.width,
            max_disagreement,
            tokens=tokens,
        )
        if target.unique_support != target.support:
            import warnings

            warnings.warn(
                "Repeated reference paths reweight the estimate. Check unique_support.",
                stacklevel=2,
            )
        return target

    def _target(self, target):
        if not isinstance(target, Target) or (
            target.profile,
            target.layers,
            target.width,
        ) != (self.profile, self.layers, self.width):
            raise ValueError("Target belongs to another checkpoint or runtime")

    @_serial
    def match(self, target, candidates, *, min_gap=0.001):
        """Independently read candidate endpoints against an already fixed estimate."""
        self._target(target)
        _finite(min_gap, 0, 2)
        if (
            type(candidates) not in (list, tuple)
            or not 2 <= len(candidates) <= 64
            or not all(self._valid_input(s) for s in candidates)
            or len(set(candidates)) != len(candidates)
        ):
            raise ValueError("Supply 2–64 distinct candidate strings")
        states = self._capture(candidates)
        scores = {
            s: float((unit(h[:, 0]) * target.vectors).sum(-1).mean())
            for s, h in states.items()
        }
        rows = tuple(sorted(scores.items(), key=lambda item: -item[1]))
        ok = rows[0][1] - rows[1][1] > min_gap
        return Ranking(
            rows, rows[0][0] if ok else None, "separated" if ok else "ambiguous"
        )

    def _edit(self, relation, strength, layer):
        _finite(strength, -0.8, 0.8)
        if layer is None:
            layer = self.layers[1]
        if type(layer) != int or layer not in self.layers:
            raise ValueError(f"Choose a measured block in {self.layers}")
        if relation is None:
            return None
        self._check(relation)
        if strength == 0:
            return None
        return layer, np.array(
            relation.vectors[self.layers.index(layer)] * strength, dtype="f"
        )

    @_serial
    def generate(
        self,
        prompt,
        *,
        relation=None,
        strength=0.25,
        layer=None,
        plan=None,
        target=None,
        max_new_tokens=32,
    ):
        """Greedy continuation. Writes apply once to the last position in the prefill."""
        if plan is not None:
            if (
                not isinstance(plan, Plan)
                or plan.profile != self.profile
                or target is not None
                or relation is not None
                or layer is not None
                or strength != 0.25
            ):
                raise ValueError("Pass a plan alone, without manual overrides")
            if plan.action not in ("preserve", "intervene") or (
                plan.action == "intervene"
            ) != (plan.transform is not None):
                raise ValueError("Invalid action")
            relation = plan.transform if plan.action == "intervene" else None
            strength, layer = plan.strength, plan.layer
        if type(max_new_tokens) != int or not 1 <= max_new_tokens <= 256:
            raise ValueError("Use 1–256 new tokens")
        edit = self._edit(relation, strength, layer)
        ids = self._ids(prompt, max_new_tokens)
        if plan is not None and _key(ids) in plan.protected:
            edit = None
        if target is not None:
            if relation is not None:
                raise ValueError("Use one edit at a time")
            self._target(target)
            _finite(strength, 0, 0.8)
            k = self.layers[1] if layer is None else layer
            if strength > 0:
                h, _, _ = self._run(ids, measure=True)
                delta = target.vectors[self.layers.index(k)] - unit(h[k][0])
                length = np.linalg.norm(delta)
                if length > 1e-6:
                    edit = k, delta * min(1.0, strength / length)
        _, _, tokens = self._run(ids, edit, max_new_tokens)
        return self._backend.decode(tokens)

    @_serial
    def sensitivity(
        self,
        source,
        donor,
        *,
        target,
        choices=None,
        relation=None,
        strength=0.25,
        verify_on=None,
        protect=(),
        min_gain=0.05,
        max_interference=0.1,
    ):
        """Probe a donor, then optionally check a direction on separate inputs. No persistent edits."""
        from .sensitivity import sensitivity

        return sensitivity(
            self,
            source,
            donor,
            target=target,
            choices=choices,
            relation=relation,
            strength=strength,
            verify_on=verify_on,
            protect=protect,
            min_gain=min_gain,
            max_interference=max_interference,
        )

    @_serial
    def score_choices(self, prompt, choices=(" Yes", " No")):
        """Full vocabulary and conditional scores for 2–8 single-token completions."""
        from .calibration import score_choices

        return score_choices(self, prompt, choices)

    @_serial
    def score_consensus(self, render, labels, *, tokens=None):
        """Two prefills. Render ordered labels twice, undo the reversal and defer on disagreement."""
        if (
            not callable(render)
            or not isinstance(labels, (list, tuple))
            or not 2 <= len(labels) <= 8
            or not all(isinstance(v, str) and v.strip() for v in labels)
            or len(set(labels)) != len(labels)
        ):
            raise ValueError("Supply a prompt renderer and 2–8 distinct labels")
        if tokens is None:
            tokens = tuple(" " + c for c in "ABCDEFGH"[: len(labels)])
        if not isinstance(tokens, (tuple, list)) or len(tokens) != len(labels):
            raise ValueError("Supply one positional token per label")
        orders = (tuple(labels), tuple(reversed(labels)))
        prompts = [render(order) for order in orders]
        if prompts[0] == prompts[1]:
            raise ValueError("The rendered prompt must reflect the order")
        readings = [self.score_choices(p, tokens) for p in prompts]
        a, b = [
            order[tokens.index(row["choice"])] if row["choice"] is not None else None
            for row, order in zip(readings, orders)
        ]
        return dict(first=a, second=b, answer=a if a == b else None, readings=readings)

    @_serial
    def calibrate(
        self,
        pairs,
        checks,
        *,
        confirm,
        protected,
        choices=(" Yes", " No"),
        strengths=(0.1, 0.25, 0.5),
        max_js=0.02,
        min_margin=0.0,
        min_mass=0.0,
    ):
        """Search signed edits and confirm one frozen candidate on separate cases."""
        from .calibration import calibrate

        return calibrate(
            self,
            pairs,
            checks,
            confirm,
            protected,
            choices,
            strengths,
            max_js,
            min_margin,
            min_mass,
        )

    @_serial
    def sweep(self, prompt, relation, *, layer=None):
        """Trace next-token probabilities over nine strengths and check restoration.

        Returns JSON-compatible observations. The two series track distinct token
        IDs, not whole words. Probability mass outside those IDs is retained.
        """
        self._check(relation)
        layer = self.layers[1] if layer is None else layer
        ids = self._ids(prompt)
        strengths = [i / 10 for i in range(9)]
        ops = [self._edit(relation, x, layer) for x in strengths]
        logits = [self._run(ids, op)[1] for op in ops]
        after = self._run(ids)[1]
        z = np.stack(logits).astype(np.float64)
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        top = p.argmax(axis=1).tolist()
        peak = p.max(axis=0)
        peak[top[0]] = -1
        tracked = [top[0], int(peak.argmax())]

        def token(k):
            return self._backend.decode([k]) or f"[token {k}]"

        return dict(
            layer=layer,
            strengths=strengths,
            series=[
                dict(id=k, token=token(k), values=p[:, k].tolist()) for k in tracked
            ],
            winners=[
                dict(id=k, token=token(k), probability=float(p[i, k]))
                for i, k in enumerate(top)
            ],
            restored=bool(np.array_equal(after, logits[0])),
            reads=len(ops) + 1,
        )

    @_serial
    def audit(self, prompt, relation, *, strength=0.25, layer=None):
        self._check(relation)
        ids = self._ids(prompt)
        edit = self._edit(relation, strength, layer)
        scores = [self._run(ids, op)[1] for op in [None, edit, edit, None]]
        a, b, c, d = scores
        return dict(
            restored=bool(np.array_equal(a, d)),
            repeatable=bool(np.array_equal(b, c)),
            baseline=self._backend.decode([int(a.argmax())]),
            intervention=self._backend.decode([int(b.argmax())]),
            top_changed=bool(a.argmax() != b.argmax()),
            js_bits=_divergence(a, b),
            max_logit_change=float(abs(a - b).max()),
            reads=4,
        )

    def _panel(self, checks, protected):
        if (
            not isinstance(checks, (tuple, list))
            or not isinstance(protected, (tuple, list))
            or not 1 <= len(checks) <= 8
            or not 1 <= len(protected) <= 8
        ):
            raise ValueError("Supply 1–8 checks and 1–8 protected prompts")
        targets = []
        for item in checks:
            if not isinstance(item, (tuple, list)) or len(item) != 3:
                raise ValueError(
                    "Each check needs prompt, preferred continuation and rival"
                )
            q, good, bad = item
            ids = self._ids(q, 1)
            opts = []
            for word in (good, bad):
                if not isinstance(word, str) or not word.strip():
                    raise ValueError("Expected nonempty target tokens")
                full = self._ids(q + word)
                if full[:-1] != ids:
                    raise ValueError(
                        "Each continuation must add exactly one token without changing the prefix"
                    )
                opts.append(full[-1])
            if opts[0] == opts[1]:
                raise ValueError("Continuations must differ")
            targets.append((ids, *opts))
        seq = [t[0] for t in targets] + [self._ids(s) for s in protected]
        if len(set(map(tuple, seq))) != len(seq):
            raise ValueError("Use distinct validation and protected prompts")
        return targets, seq

    @_serial
    def chord(
        self,
        first,
        second,
        checks,
        *,
        confirm,
        protected,
        layer=None,
        step=0.2,
        max_js=0.02,
        min_gain=0.1,
        goal="token",
    ):
        """Test two learned changes alone and jointly, then confirm one fixed action.

        first and second are lists of before/after pairs. Checks and confirm
        contain (prompt, preferred token, rival token). The final Plan includes
        all costs, signed margin responses, protected checks and a clean replay.
        """
        from .chord import choose

        return choose(
            self,
            first,
            second,
            checks,
            confirm,
            protected,
            layer,
            step,
            max_js,
            min_gain,
            goal,
        )

    @_serial
    def select(
        self,
        relation,
        checks,
        *,
        protected,
        strengths=(0.15, 0.3),
        layer=None,
        max_js=0.02,
        min_gain=0.1,
        goal="token",
    ):
        """Validate an edit on paired probes. Reject harm or inconsistency before use."""
        self._check(relation)
        if layer is None:
            layer = self.layers[1]
        if goal not in ("token", "margin"):
            raise ValueError("Choose token or margin")
        _finite(max_js, 0, 1)
        _finite(min_gain, 0, 100)
        if not isinstance(strengths, (tuple, list)) or not 1 <= len(strengths) <= 4:
            raise ValueError("Supply one to four positive strengths")
        for s in strengths:
            _finite(s, 1e-6, 0.8)
        targets, seq = self._panel(checks, protected)
        layers = (
            (self.layers[1], self.layers[2], self.layers[0])
            if layer == "auto"
            else (layer,)
        )
        if sum(map(len, seq)) > 16384:
            raise ValueError("Reduce the calibration prompts below 16384 tokens")
        blocked = tuple(_key(ids) for ids in seq[len(targets) :])
        edits = [
            (s, self._edit(relation, s, k))
            for s in sorted(set(strengths))
            for k in layers
        ]
        before = self.work["prefills"]

        def read(edit):
            return [self._run(ids, edit)[1] for ids in seq]

        base = read(None)
        trials = []
        for s, edit in edits:
            changed = read(edit)
            t = _score_trial(base, changed, targets, goal, min_gain, max_js, s, edit[0])
            trials.append(t)
            safe, useful = t["safe"], t["useful"]
            if safe and useful:
                break
        restored = read(None)
        if not all(np.array_equal(x, y) for x, y in zip(base, restored)):
            self.close()
            raise RuntimeError("Restore check failed, session closed")
        cost = self.work["prefills"] - before
        if safe and useful:
            return Plan(
                self.profile,
                blocked,
                "intervene",
                relation,
                s,
                edit[0],
                "passed_probes",
                tuple(trials),
                cost,
            )
        return Plan(
            self.profile,
            blocked,
            "preserve",
            None,
            0.0,
            layers[0],
            "no_accepted_edit",
            tuple(trials),
            cost,
        )


def from_pretrained(
    model,
    *,
    backend="auto",
    device="auto",
    download=False,
    revision=None,
    max_weight_gb=24,
    autonomous=False,
):
    """Load a supported local checkpoint. Network access is opt-in for HF IDs."""
    if (
        type(autonomous) != bool
        or type(download) != bool
        or type(max_weight_gb) != int
        or not 1 <= max_weight_gb <= 256
    ):
        raise ValueError("Invalid download or weight budget")
    if backend not in ("auto", "hf", "mlx"):
        raise ValueError("Choose auto, hf or mlx")
    requested = backend
    if backend == "auto":
        backend = (
            "mlx"
            if str(model).lower()
            in (
                "smol",
                "lfm",
                "lfm3",
                "smollm3-3b",
                "liquidai/lfm3-1.7b-mlx-8bit",
                "huggingfacetb/smollm3-3b",
                "lfm3-1.7b-mlx-8bit",
            )
            else "hf"
        )
    if (
        requested == "auto"
        and str(model) in {"smollm2", "smollm2-135m"}
        and device in {"mlx", "auto"}
    ):
        from .discovery import installed_backends, alias_backend

        backend = (
            "mlx"
            if device == "mlx"
            else alias_backend(str(model), installed_backends())
        )
    if backend == "hf":
        from pathlib import Path
        import json

        root = Path(model).expanduser()
        if (
            root.is_dir()
            and (root / "config.json").is_file()
            and json.loads((root / "config.json").read_text()).get("model_type")
            in ("lfm3", "lfm3_omni", "smollm3")
            and requested == "auto"
        ):
            backend = "mlx"
        elif requested == "auto" and root.is_dir() and device in {"auto", "mlx"}:
            from .discovery import _inspect, installed_backends

            available = installed_backends()
            if device == "mlx" or (available["mlx"] and not available["hf"]):
                if "mlx" in (_inspect(root) or {}).get("backends", []):
                    backend = "mlx"
    start = time.perf_counter()
    try:
        if backend == "mlx":
            if device not in ("mlx", "auto"):
                raise ValueError("MLX requires the default device")
            if download or revision is not None:
                from .backend import resolve_hf

                if str(model) not in {"smollm2", "smollm2-135m"}:
                    raise ValueError(
                        "Use local MLX weights or a supported SmolLM2 alias"
                    )
                model = resolve_hf(model, download, revision)
            engine = AppleDecoder(model, max_weight_gb * 10**9)
        else:
            engine = TorchDecoder(
                model, device, download, revision, max_weight_gb * 10**9
            )
    except ImportError as exc:
        extra = "apple" if backend == "mlx" else "hf"
        raise ImportError(f"Install the {extra} extra for this decoder. {exc}") from exc
    app = Session(engine)
    app.info["setup_seconds"] = time.perf_counter() - start
    if autonomous:
        from .runtime import Runtime

        return Runtime(app, own=True)
    return app
