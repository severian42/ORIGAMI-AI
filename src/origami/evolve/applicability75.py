"""Learn which response survives an exchange of a binary relationship's endpoints."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import re, hashlib, json
import numpy as np

from .artifacts import write_once
from .consolidation_backend import matrix
from .imprint74 import EvidenceSkill
from .engram import _finite
from .engram_memory import unit
from .internalize74 import _text
from .job import _key

ACTIONS = ("apply", "reverse", "investigate", "preserve", "override")
_FLIP = [0, 1, 2, 3, 5, 4]


def _names(labels):
    a, b = labels
    return ((a, b), (b, a), ("investigate",) * 2, ("preserve",) * 2, (a, a), (b, b))


def _exchange(pairs):
    if not isinstance(pairs, (tuple, list)) or not 1 <= len(pairs) <= 32:
        raise ValueError("Supply 1 to 32 exchangeable phrase pairs")
    mapping = {}
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Invalid pair")
        for a, b in (pair, pair[::-1]):
            if (
                not re.fullmatch(r"[a-z]+(?: [a-z]+)*", _text(a))
                or a.strip() != a
                or a in mapping
            ):
                raise ValueError("Supply distinct lowercase English phrases")
            mapping[a] = b
    rx = re.compile(
        r"(?<!\w)(?:"
        + "|".join(map(re.escape, sorted(mapping, key=len, reverse=True)))
        + r")(?!\w)",
        re.I | re.ASCII,
    )

    def swap(q):
        def repl(m):
            w = m.group()
            new = mapping[w.lower()]
            if w.isupper():
                return new.upper()
            if w.istitle():
                return new.title()
            return new.capitalize() if w[0].isupper() else new

        return rx.sub(repl, q)

    swap.pattern = rx
    swap.left = {a for a, b in pairs}
    return swap


def _roles(messages, swap):
    """Signed neighborhood of a choice mention, shared across synonymous pairs."""
    rows = np.zeros((len(messages), 2048), np.float32)
    for i, q in enumerate(messages):
        poles = []

        def hide(m):
            poles.append(1 if m.group().lower() in swap.left else -1)
            return " @ "

        words = re.findall(
            r"[a-z0-9']+|[.,!?;]|@", swap.pattern.sub(hide, q.lower().replace("@", " "))
        )

        def add(name, w):
            h = int.from_bytes(
                hashlib.blake2s(name.encode(), digest_size=4).digest(), "little"
            )
            rows[i, h % 2048] += w * (1 if h < 2**31 else -1)

        for j, side in zip((k for k, w in enumerate(words) if w == "@"), poles):
            add("present", side * 4)
            for step in [-1, 1]:
                seq = []
                for k in range(1, 6):
                    pos = j + step * k
                    term = words[pos] if 0 <= pos < len(words) else "#"
                    seq.append(term)
                    add(str(step) + term, side / k**0.5)
                    add(str(step * k) + "=" + term, side / k**0.5)
                    if k in (2, 3):
                        add(str(step) + " ".join(seq), side * 0.7)
                    if term in ("#", "@"):
                        break
    return unit(rows)


def _features(skill, messages):
    """One native pass per view. No preference write in the measurement pass."""
    n = skill._net
    if n is None:
        raise RuntimeError("Closed skill")
    m = n.net.model
    rows = [
        r[0]
        for r in n._prompts(["Message: " + s + "\nDecision:" for s in messages], None)
    ]
    depth = len(m.layers) // 2

    def batch(ids):
        a = matrix(ids)
        lengths = np.array(list(map(len, ids)))
        skill.tokens += int(lengths.sum())
        skill.positions += int(a.size)
        if skill._apple:
            import mlx.core as mx
            from mlx_lm.models.base import create_attention_mask

            x = m.embed_tokens(mx.array(a))
            mask = create_attention_mask(x)
            taps = [x]
            for j, block in enumerate(m.layers, 1):
                x = block(x, mask)
                if j == depth:
                    taps.append(x)
            taps.append(m.norm(x))
            mx.eval(*taps)
            views = [skill._array(v) for v in taps]
        else:
            import torch

            with torch.inference_mode():
                hs = m(
                    input_ids=torch.tensor(a, device=n.device, dtype=torch.long),
                    use_cache=False,
                    output_hidden_states=True,
                ).hidden_states
                views = [skill._array(v) for v in (hs[0], hs[depth], hs[-1])]
        if not all(np.isfinite(h).all() for h in views):
            if len(ids) == 1:
                raise ValueError("Non-finite singleton measurement")
            skill.retries += 1
            return np.vstack([batch([r]) for r in ids])
        selected = np.arange(len(ids)), lengths - 1
        mask = (np.arange(a.shape[1])[None, :] < lengths[:, None])[:, :, None]
        means = [
            unit(
                (
                    (h / np.maximum(1e-9, np.linalg.norm(h, axis=2, keepdims=True)))
                    * mask
                ).sum(1)
            )
            for h in views
        ]
        return _finite(
            np.column_stack(
                [*means, unit(views[1][selected]), unit(views[2][selected])]
            )
        )

    with n._original():
        return np.vstack([batch(rows[i : i + 12]) for i in range(0, len(rows), 12)])


def _ridge(x, y, l2):
    x = np.asarray(x, np.float64)
    return _finite(x.T @ np.linalg.solve(x @ x.T + l2 * np.eye(len(x)), y)).astype(
        np.float32
    )


def _views(features, mean, scale):
    z = (features - mean) / scale
    a, b = np.split(z, 2)
    difference = (a - b) * 0.5
    return (
        np.column_stack(
            [0.5 * (a + b), 0.45 * np.abs(difference), np.ones(len(a), np.float32)]
        ),
        difference,
    )


def _normalize(features):
    mean = features.mean(0)
    blocks = np.split(features - mean, 5, axis=1)
    scale = np.repeat(
        [max(0.001, float(np.sqrt((v * v).sum(1).mean()))) for v in blocks],
        blocks[0].shape[1],
    ).astype(np.float32)
    return mean, scale


def _train(features, y, ridge, roles):
    """Fit the invariant action and the antisymmetric sign on verified overrides only."""
    mean, scale = _normalize(features)
    e, o = _views(features, mean, scale)
    y = np.asarray(y)
    o = np.column_stack([o, 2 * roles])
    direct = y >= 4
    return dict(
        mean=mean,
        scale=scale,
        action=_ridge(e, np.eye(5)[np.minimum(y, 4)], ridge),
        side=_ridge(o[direct], np.where(y[direct] == 4, 1.0, -1.0), ridge),
    )


def _raw(weights, x, roles):
    e, o = _views(x, weights["mean"], weights["scale"])
    return _finite(e @ weights["action"]), _finite(
        np.column_stack([o, 2 * roles]) @ weights["side"]
    )


def _classify(scores, side, gap, signal):
    idx = scores.argmax(1)
    margins = np.sort(scores, axis=1)
    margins = margins[:, -1] - margins[:, -2]
    proposed = idx + ((idx == 4) & (side < 0))
    safe = np.where(
        (margins <= gap) | ((idx == 4) & (np.abs(side) <= signal)), 2, proposed
    )
    return proposed, safe, margins


@dataclass(frozen=True)
class InquiryRequest:
    scope: str
    subject: str
    message: str
    reason: str
    alternatives: tuple


class ApplicabilityRouter:
    """A model-specific, reversible controller. The base model and preference skill stay frozen."""

    def __init__(self, skill, *, scope, terms):
        if not isinstance(skill, EvidenceSkill) or skill._net is None:
            raise ValueError("Use an open EvidenceSkill")
        if set(skill.labels) & {"investigate", "preserve"}:
            raise ValueError("Reserved label")
        self._skill = skill
        self._swap = _exchange(terms)
        self._scope = _text(scope)
        self.labels = skill.labels
        self._binding = _key(
            ["origami.applicability/1", skill._binding, self.scope, terms]
        )
        self._weights = None
        self._settings = None
        self._previous = None
        self._width = skill._axis.size * 5

    @property
    def scope(self):
        return self._scope

    def _encode(self, items, seen=None):
        if not isinstance(items, (tuple, list)) or not 1 <= len(items) <= 512:
            raise ValueError("Supply 1 to 512 messages")
        texts = []
        for q in items:
            if not isinstance(q, str) or not q.strip() or len(q) > 2048:
                raise ValueError("Invalid message")
            other = self._swap(q)
            if self._swap(other) != q:
                raise ValueError("Nonreversible phrase exchange")
            if seen is not None:
                keys = {
                    tuple(self._skill._net.tok.encode(s, add_special_tokens=False))
                    for s in (q, other)
                }
                keys.update(" ".join(s.casefold().split()) for s in (q, other))
                if seen.intersection(keys):
                    raise ValueError(
                        "Duplicate message or exchanged counterpart across examples"
                    )
                seen.update(keys)
            texts.append(other)
        return _features(self._skill, list(items) + texts)

    def _targets(self, examples, verify):
        pairs = _names(self.labels)
        y = []
        if not isinstance(examples, dict) or not 5 <= len(examples) <= 512:
            raise ValueError("Supply a message-to-response-pair mapping")
        for q, profile in examples.items():
            if (
                not isinstance(q, str)
                or not isinstance(profile, tuple)
                or profile not in pairs
            ):
                raise ValueError("Invalid response profile")
            if not all(
                verify(q, default, outcome) is True
                for default, outcome in zip(self.labels, profile)
            ):
                raise ValueError("Unverified counterfactual")
            y.append(pairs.index(profile))
        if set(np.minimum(y, 4)) != set(range(5)):
            raise ValueError("Include all five kinds of behavior")
        return np.asarray(y)

    def fit(
        self,
        examples,
        *,
        checks,
        verify,
        ridge=0.25,
        margin=0.12,
        signal=0.1,
        min_accuracy=0.6,
        max_false_answers=0.2,
        tune=False,
    ):
        """Fit from outcomes under both possible defaults. Validate before replacing a router."""
        _limits(ridge, margin, signal, min_accuracy, max_false_answers)
        a = self._targets(examples, verify)
        b = self._targets(checks, verify)
        used = set()
        x = self._encode(list(examples), used)
        z = self._encode(list(checks), used)
        if not np.any((a >= 4) & np.any(x[: len(a)] != x[len(a) :], axis=1)):
            raise ValueError("No observable polarity contrast")
        if type(tune) != bool:
            raise ValueError("tune must be boolean")
        if tune:
            choices = []
            for regularizer in (0.025, 0.25, 1.0, 3.0):
                weights = _train(x, a, regularizer, _roles(list(examples), self._swap))
                scores = _raw(weights, z, _roles(list(checks), self._swap))
                for gap in (0, 0.05, 0.12, 0.2, 0.3):
                    for threshold in (0, 0.1, 0.2, 0.3):
                        trial = _classify(*scores, gap, threshold)[1]
                        hits = int((trial == b).sum())
                        errors = int(((trial != b) & ~np.isin(trial, [2, 3])).sum())
                        if set(np.minimum(trial, 4)) == set(range(5)):
                            choices.append(
                                (
                                    (hits - 3 * errors, hits, -errors),
                                    (regularizer, gap, threshold),
                                )
                            )
            if choices:
                ridge, margin, signal = max(choices, key=lambda row: row[0])[1]
        w = _train(x, a, ridge, _roles(list(examples), self._swap))
        raw, side = _raw(w, z, _roles(list(checks), self._swap))
        _, pred, _ = _classify(raw, side, margin, signal)
        n = len(b)
        correct = int((pred == b).sum())
        bad = int(((pred != b) & ~np.isin(pred, [2, 3])).sum())
        ok = (
            correct / n >= min_accuracy
            and bad / n <= max_false_answers
            and set(np.minimum(pred, 4)) == set(range(5))
        )
        if ok:
            self._previous = self._weights, self._settings
            self._weights = w
            self._settings = (float(margin), float(signal))
        return dict(
            retained=bool(ok),
            correct=correct,
            checks=n,
            wrong_commitments=bad,
            training=len(a),
            ridge=ridge,
            margin=margin,
            signal=signal,
            tuned=tune,
        )

    def plan(self, messages):
        """Read the request without activating a saved preference or opening a source."""
        if self._weights is None:
            raise RuntimeError("No validated controller")
        raw, side = _raw(
            self._weights, self._encode(messages), _roles(messages, self._swap)
        )
        proposed, pred, margins = _classify(raw, side, *self._settings)
        return [
            _describe(int(p), int(q), float(g), float(s), self.labels)
            for p, q, g, s in zip(proposed, pred, margins, side)
        ]

    def rollback(self):
        self._weights, self._settings = self._previous or (None, None)
        self._previous = None

    def decide(
        self,
        message,
        *,
        subject,
        scope,
        authorize,
        render,
        minimum=5.0,
        ask=None,
        verify=None,
    ):
        """Infer the operation. An optional external answer must be independently verified."""
        if not isinstance(subject, str) or subject != _text(subject):
            raise ValueError("Use a canonical subject")
        if not callable(authorize) or not callable(render):
            raise ValueError("Missing policy or renderer")
        if (ask is None) != (verify is None) or (
            ask is not None and not (callable(ask) and callable(verify))
        ):
            raise ValueError("Provide both ask and verify or neither")
        skill = self._skill
        receipt = skill.receipt
        if scope != self.scope or authorize(scope, subject, receipt) is not True:
            return dict(
                action="preserve",
                answer=None,
                reason="unauthorized",
                reads=[],
                calls=0,
                plan=None,
            )
        if skill.receipt != receipt:
            raise RuntimeError("Preference changed during authorization")
        plan = self.plan([message])[0]
        pre = plan["action"]
        reads = []
        if pre in ("apply", "reverse"):
            r = skill.recall(
                subject,
                render=render,
                authorize=lambda k, t: k == subject and t == receipt,
                minimum=minimum,
            )
            reads = r["reads"]
            default = r["answer"]
        else:
            default = None
        result = _dispatch(plan, default, self.labels)
        result.update(plan=plan, reads=reads, calls=0)
        if result["action"] == "investigate" and ask is not None:
            ticket = InquiryRequest(
                scope, subject, message, result["reason"], self.labels
            )
            result["calls"] = 1
            reply = ask(ticket)
            if reply is not None:
                if type(reply) != str or reply not in self.labels:
                    raise ValueError("Invalid response")
                if verify(ticket, reply) is True:
                    result.update(answer=reply, reason="verified clarification")
        if skill.receipt != receipt:
            raise RuntimeError("Preference changed during decision")
        return result

    def save(self, path):
        """Write only the learned head, settings and binding to a new file."""
        from safetensors.numpy import save

        if self._weights is None or Path(path).suffix != ".safetensors":
            raise ValueError("Use a trained router and .safetensors file")
        raw = save(
            self._weights,
            metadata=dict(binding=self._binding, settings=json.dumps(self._settings)),
        )
        write_once(path, raw)
        return hashlib.sha256(raw).hexdigest()

    def load(self, path, *, sha256):
        """Load a trusted digest on the matching base, scope and phrase exchange."""
        from safetensors.numpy import load

        with Path(path).open("rb") as f:
            data = f.read(8388609)
        if len(data) > 8388608 or hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError("Invalid digest or oversized controller")
        w = load(data)
        header = json.loads(data[8 : 8 + int.from_bytes(data[:8], "little")])
        meta = header.get("__metadata__", {})
        if meta.get("binding") != self._binding:
            raise ValueError("Wrong task, backend or model")
        margin, signal = json.loads(meta["settings"])
        _limits(0.25, margin, signal, 0.6, 0.2)
        d = self._width
        sizes = dict(mean=(d,), scale=(d,), action=(2 * d + 1, 5), side=(d + 2048,))
        if (
            set(w) != set(sizes)
            or any(
                x.dtype != np.float32 or x.shape != sizes[k] or not np.isfinite(x).all()
                for k, x in w.items()
            )
            or w["scale"].min() <= 0
        ):
            raise ValueError("Invalid controller weights")
        self._previous = self._weights, self._settings
        self._weights = w
        self._settings = (margin, signal)


def _limits(ridge, margin, signal, min_accuracy, max_false_answers):
    if not all(
        type(x) in (int, float) and np.isfinite(x)
        for x in (ridge, margin, signal, min_accuracy, max_false_answers)
    ) or not (
        1e-6 <= ridge <= 100
        and 0 <= margin <= 10
        and 0 <= signal <= 10
        and 0 < min_accuracy <= 1
        and 0 <= max_false_answers <= 1
    ):
        raise ValueError("Check ridge, gaps and validation limits")


def _describe(proposed, choice, margin, signal, labels):
    return dict(
        action=ACTIONS[min(choice, 4)],
        proposed=ACTIONS[min(proposed, 4)],
        target=labels[choice - 4] if choice >= 4 else None,
        profile=_names(labels)[choice],
        margin=margin,
        signal=signal,
        uncertain=proposed != choice,
    )


def _dispatch(plan, default, labels):
    op = plan["action"]
    if op in ("apply", "reverse") and default is None:
        return dict(action="investigate", answer=None, reason="unresolved default")
    if op == "investigate":
        return dict(
            action=op,
            answer=None,
            reason="weak separation" if plan["uncertain"] else "ambiguous request",
        )
    if op == "preserve":
        return dict(action=op, answer=None, reason="out of scope")
    if op == "override":
        return dict(action=op, answer=plan["target"], reason="explicit choice")
    return dict(
        action=op,
        answer=plan["profile"][labels.index(default)],
        reason="verified skill readout",
    )
