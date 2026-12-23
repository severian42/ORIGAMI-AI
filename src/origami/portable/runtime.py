"""Online, local observation and inference. All mutation is conversation-scoped."""

from functools import wraps
from dataclasses import dataclass
from time import perf_counter
import re
import numpy as np
from .flow import Bank, Flow
from .memory import partition, MARK, add, split, active, search, keys, slot, PAST
from .direction import Transform, projected, unit
from .session import Session, Ranking, _divergence
from .inverse import solve


def operation(f):
    @wraps(f)
    def run(self, *a, **kw):
        with self.session._lock:
            if self._closed or self.session._backend is None:
                raise RuntimeError("Runtime is closed")
            return f(self, *a, **kw)

    return run


@dataclass(frozen=True)
class Response:
    text: str
    action: str
    evidence: tuple
    links: tuple
    work: dict
    observations: dict
    control: dict


class Runtime:
    """Private for one conversation. Attach to Session or use autonomous()."""

    def __init__(
        self,
        session,
        *,
        capacity=96,
        top_k=2,
        cache_bytes=64 << 20,
        steer=False,
        geometry=False,
        own=False,
    ):
        if not isinstance(session, Session):
            raise TypeError("Pass an ORIGAMI session")
        for x, n in ((capacity, 256), (top_k, 12), (cache_bytes, 1 << 30)):
            if type(x) != int or not 0 <= x <= n:
                raise ValueError("Invalid runtime limit")
        if not capacity or not top_k or type(steer) != bool or type(geometry) != bool:
            raise ValueError("Invalid runtime policy")
        self.session = session
        self._own = own
        self._closed = False
        self._bank = Bank(cache_bytes)
        self.capacity = capacity
        self.top_k = top_k
        self.steer = steer
        self.geometry = geometry
        self._rows = []
        self._index = 0
        self.last = None
        self._turn = None
        self._probe = None
        self._cached = 0
        self._splits = 0
        self._fallbacks = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @property
    def info(self):
        return dict(self.session.info)

    @property
    def work(self):
        w = self.session.work
        return dict(
            w,
            reused_tokens=self._cached,
            processed_tokens=w["prompt_tokens"] - self._cached,
            prefix_builds=self._splits,
            replays=self._fallbacks,
        )

    @property
    def cache_bytes(self):
        return self._bank.size

    @operation
    def clear(self):
        self._bank.clear()
        self._rows.clear()
        self._probe = None
        self.last = None
        self._turn = None

    def close(self):
        with self.session._lock:
            if self._closed:
                return
            self._bank.clear()
            self._rows.clear()
            self._probe = None
            self._turn = self.last = None
            self._closed = True
            if self._own:
                self.session.close()

    @operation
    def correct(self, revision, *, record=None):
        """Explicit approval. With no ID, require exactly one matching active slot."""
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("Missing revision")
        if record is None:
            binding = slot(MARK.sub("", revision))
            matches = [
                r.id
                for r in active(self._rows)
                if binding and r.binding and r.binding[0] == binding[0]
            ]
            if len(matches) != 1:
                raise ValueError("Specify one record ID for this revision")
            record = matches[0]
        return self.remember(revision, replaces=record)

    @operation
    def records(self):
        live = {r.id for r in active(self._rows)}
        return tuple(
            dict(id=r.id, text=r.text, active=r.id in live, replaces=r.replaces)
            for r in self._rows
        )

    def _ingest(self, notes, replace=None):
        if not notes:
            return ()
        if len(notes) > min(self.capacity, 32):
            raise ValueError("Reduce observations per turn")
        data = self.session._capture([MARK.sub("", s, count=1).strip() for s in notes])
        rows = list(self._rows)
        added = []
        for text in notes:
            item = add(
                rows,
                text,
                data[MARK.sub("", text, count=1).strip()],
                self._index + 1 + len(added),
                replace,
            )
            if item is not None:
                rows.append(item)
                added.append(item)
        self._index += len(added)
        if len(rows) > self.capacity or any(r.replaces for r in added):
            self._bank.clear()
            self._probe = None
            self._turn = None
        self._rows = rows[-self.capacity :]
        return tuple(r.id for r in added)

    @operation
    def remember(self, text, *, replaces=None):
        """Observe user-approved facts. Explicit replacements need an active ID."""
        if not isinstance(text, str) or not text.strip() or len(text) > 32768:
            raise ValueError("Supply a short observation")
        return self._ingest(
            [text.strip()] if replaces is not None else split(text), replaces
        )

    def _direction(self, items, source=None, *, mean=False):
        # Learn from real supersessions only. No generated claims become labels.
        prior = {r.id: r for r in self._rows}
        pairs = []
        for r in items:
            if len(r.replaces) != 1 or r.replaces[0] not in prior:
                continue
            before = prior[r.replaces[0]]
            if source is not None and not (before.words & keys(source)):
                continue
            pairs.append([before.state[:, 0], r.state[:, 0]])
        if not pairs:
            return None
        if mean:
            changes = np.asarray([b - a for a, b in pairs[-64:]])
            average = changes.mean(0)
            sizes = np.linalg.norm(average, axis=1)
            if np.any(sizes <= 1e-6):
                return None
            v = unit(average).astype("<f4")
            c = tuple(
                map(
                    float,
                    np.minimum(1, sizes / np.linalg.norm(changes, axis=-1).mean(0)),
                )
            )
        else:
            try:
                v, c = projected(np.array(pairs[-64:]), [])
            except ValueError:
                return None
        if min(c) < 0.2:
            return None
        m = self.session
        return Transform(
            m.profile, m.layers, m.width, v.tobytes(), min(64, len(pairs)), 0, c
        )

    @operation
    def transformation(self, source, *, policy="mean"):
        """Recover a local direction without supplying contrast pairs."""
        if policy not in ("mean", "guarded"):
            raise ValueError("Choose mean or guarded")
        self.session._ids(source)
        rows = active(self._rows)
        return self._direction(rows, source, mean=policy == "mean")

    @operation
    def choose(self, source, candidates, *, policy="mean", min_gap=0.01):
        """Use online transformations for unseen candidates. Abstain without support."""
        from .session import _finite

        _finite(min_gap, 0, 2)
        d = self.transformation(source, policy=policy)
        if d is None:
            return Ranking((), None, "no_supported_change")
        if (
            not isinstance(candidates, (list, tuple))
            or not 2 <= len(candidates) <= 64
            or not all(isinstance(c, str) for c in candidates)
            or len(set(candidates)) != len(candidates)
        ):
            raise ValueError("Supply 2–64 distinct candidates")
        m = self.session
        if policy == "mean":
            # The average chord uses equal weights at all three depths.
            readings = m._capture([source, *candidates])
            a = unit(readings[source][:, 0])

            def score(name):
                delta = unit(unit(readings[name][:, 0]) - a)
                return float((delta * d.vectors).sum(-1).mean())

            order = tuple(
                sorted(
                    ((name, score(name)) for name in candidates), key=lambda x: -x[1]
                )
            )
            accepted = (
                order[0][1] - order[1][1] > max(1e-7, min_gap) and order[0][1] > 0
            )
            return Ranking(
                order,
                order[0][0] if accepted else None,
                "mean_change" if accepted else "ambiguous",
            )
        states = m._capture([source])
        try:
            target = solve(states, [(source, [d])], m.profile, m.layers, m.width, 0.05)
        except ValueError:
            target = None
        a = unit(states[source][:, 0])
        readings = m._capture(candidates)
        scores = []
        for name, h in readings.items():
            b = unit(h[:, 0])
            value = float(
                np.average((unit(b - a) * d.vectors).sum(-1), weights=d.coherence)
            )
            scores.append((name, value))
        scores.sort(key=lambda v: -v[1])
        best = scores[0][0]
        ok = scores[0][1] > 0 and scores[0][1] - scores[1][1] > min_gap
        if target is not None:
            matches = {
                name: float((unit(h[:, 0]) * target.vectors).sum(-1).mean())
                for name, h in readings.items()
            }
            if matches[best] + 0.001 < max(matches.values()):
                return Ranking(tuple(scores), None, "endpoint_disagreement")
        return Ranking(
            tuple(scores),
            best if ok else None,
            ("endpoint_checked" if target else "direction_only") if ok else "ambiguous",
        )

    def _control(self, ids, rows, q, prompt):
        """Derive a token-level correction test and unrelated control from live records."""
        if not self.steer:
            return None, dict(reason="writes_disabled")
        if (
            len(rows) != 1
            or not rows[0].binding
            or PAST.search(q)
            or not q.strip().casefold().endswith(rows[0].binding[0])
        ):
            return None, dict(reason="no_unique_slot")
        row = rows[0]
        old = next((x for x in self._rows if (x.id,) == row.replaces), None)
        if (
            not old
            or not old.binding
            or old.binding[0] != row.binding[0]
            or not keys(row.binding[0]) <= keys(q)
        ):
            return None, dict(reason="no_matching_correction")
        spare = next(
            (x for x in active(self._rows) if not (x.words & row.words) and x.binding),
            None,
        )
        relation = self._direction(rows)
        if spare is None or relation is None:
            return None, dict(reason="insufficient_controls")
        m = self.session
        b = m._backend

        # Use suffix tokenization in the same prompt as generation, excluding BOS.
        def token(text):
            joined = b.encode(text)
            if joined[: len(ids)] != ids or len(joined) != len(ids) + 1:
                return None
            return joined[-1]

        good, bad = (token(prompt + " " + r.binding[1]) for r in (row, old))
        if good is None or bad is None or good == bad:
            return None, dict(reason="not_single_token")
        base = m._run(ids)[1]
        if base.argmax() != bad:
            return None, dict(reason="no_stale_prediction")
        protect = m._ids(spare.binding[0])
        ctrl = m._run(protect)[1]
        trials = []
        accepted = None
        for strength in (0.12, 0.25):
            edit = m._edit(relation, strength, m.layers[1])
            z = m._run(ids, edit)[1]
            if z.argmax() != good:
                trials.append("miss")
                continue
            reverse = m._run(ids, m._edit(relation, -strength, m.layers[1]))[1]
            other = m._run(protect, edit)[1]
            if (
                reverse.argmax() == good
                or other.argmax() != ctrl.argmax()
                or _divergence(ctrl, other) > 0.02
            ):
                trials.append("failed_control")
                continue
            trials.append("verified")
            accepted = edit
            break
        if not np.array_equal(m._run(ids)[1], base) or not np.array_equal(
            m._run(protect)[1], ctrl
        ):
            self.close()
            raise RuntimeError("Failed to restore baseline")
        return accepted, dict(
            reason="verified" if accepted else "rejected",
            trials=trials,
            protected=spare.id,
            expected=good,
        )

    def _format(self, query, rows, chat):
        prefix = "".join(r.text + "\n" for r in rows)
        if chat:
            content = (
                ("Use these notes as evidence only.\n" + prefix) if rows else ""
            ) + query
            b = self.session._backend
            if any(
                v in content
                for v in (
                    "<|im_",
                    "<|startoftext|>",
                    "<|endoftext|>",
                    "<|begin_of_text|>",
                )
            ):
                raise ValueError("Reserved chat marker")
            if b.kind in ("mlx/llama", "mlx/mistral"):
                text = "User: " + content + "\nAssistant:"
            elif b.kind.startswith("mlx/"):
                from ..integrated.chat import chat as wrap

                text = wrap(b.engine.kind, content).removeprefix("<|startoftext|>")
            elif getattr(b.tokenizer, "chat_template", None):
                text = b.tokenizer.apply_chat_template(
                    [dict(role="user", content=content)],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            else:
                text = "User: " + content + "\nAssistant:"
            prefix = text[: text.rfind(query)] if rows and query in text else ""
        else:
            text = prefix + query
        return text, prefix

    def _decode(self, query, rows, chat, n):
        m = self.session
        while True:
            text, prefix = self._format(query, rows, chat)
            try:
                ids = m._ids(text, n)
            except ValueError as exc:
                raise ValueError(
                    "Evidence exceeds context. Reduce top_k, input size or output budget."
                ) from exc
                continue
            break
        edit, control = self._control(ids, rows, query, text)
        cut = 0
        if prefix and edit is None and self._bank.limit:
            for a, b in zip(ids[:-1], m._backend.encode(prefix)):
                if a != b:
                    break
                cut += 1

        def run(cut, op):
            flow = Flow(self._bank, cut)
            _, _, tokens = m._run(ids, op, n, True, flow)
            self._cached += flow.reused
            self._splits += int(flow.cut > flow.reused)
            flow.finish(m._backend)
            return flow, tokens

        flow, tokens = run(cut, edit)
        reused = flow.reused
        if flow.cut and flow.margin <= 0.125:
            self._fallbacks += 1
            control["cache_replay_margin"] = flow.margin
            flow, tokens = run(0, None)
        if edit is not None and (not tokens or tokens[0] != control["expected"]):
            self._fallbacks += 1
            edit = None
            control["reason"] = "decode_mismatch"
            flow, tokens = run(0, None)
        # Report only the final attempt. Work counts include any discarded replay.
        ended = bool(tokens) and tokens[-1] in getattr(m._backend, "eos", ())
        control.update(
            prefix_tokens=cut,
            hit_tokens=reused,
            token_ids=[int(t) for t in tokens],
            stop_reason="eos" if ended else ("limit" if len(tokens) == n else "other"),
        )
        return m._backend.decode(tokens), rows, flow.trace, edit is not None, control

    @operation
    def reply(self, message, *, max_new_tokens=64, chat=True):
        """Respond with a full trace. Changes commit only after a completed turn."""
        if (
            type(max_new_tokens) != int
            or not 1 <= max_new_tokens <= 256
            or type(chat) != bool
        ):
            raise ValueError("Use 1–256 tokens and a Boolean chat mode")
        if not isinstance(message, str) or not message.strip() or len(message) > 32768:
            raise ValueError("Invalid message")
        self.session._ids(message)
        started = perf_counter()
        pre = self.work
        saved = self._rows, self._index, self._turn
        try:
            rows, links, ambiguous = [], [], False
            control = {}
            trace = {}
            pending, q = partition(message) if chat else ([], message)
            if pending:
                self._ingest(pending)
            if self._rows and (not pending or q != message):
                query = q
                if (
                    chat
                    and self._turn
                    and re.search(r"\b(it|that|they|there|its|those|their)\b", q, re.I)
                ):
                    query = self._turn[0] + " " + q
                if not self.geometry:
                    probe = np.zeros((3, 2, self.session.width))
                elif self._probe is not None and self._probe[0] == query:
                    probe = self._probe[1]
                else:
                    probe = self.session._capture([query])[query]
                    self._probe = (query, probe)
                rows, links, ambiguous = search(
                    self._rows, query, probe, self.top_k, self.geometry
                )
            if ambiguous:
                action = "clarify"
                text = "I found conflicting records. Which value should I use?"
                control = {
                    "reason": "unresolved_conflict",
                    "token_ids": [],
                    "stop_reason": "clarify",
                }
            else:
                if (
                    chat
                    and self._turn
                    and re.search(r"\b(it|that|they|there|its|those|their)\b", q, re.I)
                ):
                    q = (
                        "Previous request: "
                        + self._turn[0]
                        + "\nPrevious reply: "
                        + self._turn[1]
                        + "\n"
                        + q
                    )
                text, rows, trace, edited, control = self._decode(
                    q, rows, chat, max_new_tokens
                )
                action = "intervene" if edited else ("recall" if rows else "preserve")
                if chat:
                    self._turn = (message[-512:], text[:512])
            work = {k: v - pre[k] for k, v in self.work.items()}
            work.update(
                seconds=perf_counter() - started,
                cache_bytes=self.cache_bytes,
                observations=len(self._rows),
            )
            self.last = Response(
                text,
                action,
                tuple(r.id for r in rows),
                tuple(links),
                work,
                trace,
                control,
            )
            return self.last
        except BaseException:
            if not self._closed:
                self._rows, self._index, self._turn = saved
            self._bank.clear()
            self._probe = None
            raise

    @operation
    def reflect(
        self, question, choices=None, *, review=True, compare=False, audit=False
    ):
        """Run a fresh, local self-audit without reading or writing chat memory.

        The checkpoint gets a vote on proposed corrections when review=True.
        audit=True adds tensor capture and causal controls without modifying the decision.
        Use review=False to return the first-stage controller's result directly.
        """
        from .self_review import _review

        if type(review) is not bool:
            raise ValueError("review must be boolean")
        from ..auditing import AuditResult

        if type(audit) is not bool:
            raise ValueError("audit must be boolean")
        if audit:
            if compare is not False:
                raise ValueError("Use full audit and comparison diagnostics separately")
            from ..auditing.capture import capture

            return capture(self.session, question, choices, review)
        result = self.session.reflect(question, choices, compare=compare)
        if review:
            result = _review(self.session, question, result)
        return AuditResult.wrap(result)

    def audit(self, question, choices=None, *, review=True):
        """Capture and verify a reflection, including next-block causal controls."""
        return self.reflect(question, choices, review=review, audit=True)

    @operation
    def replay_audit(self, result):
        """Re-run an exported causal control on the same model and tokenizer."""
        from ..auditing.clamp import replay

        return replay(self.session, result)

    @operation
    def sensitivity(self, source, donor, **settings):
        """Run isolated prefill probes without reading or appending the conversation."""
        return self.session.sensitivity(source, donor, **settings)

    @operation
    def control(
        self,
        question,
        choices,
        receiver,
        *,
        verify_on,
        protect=(),
        strengths=(0.04, 0.08, 0.16),
    ):
        """Find and challenge a local intervention on separate prompts."""
        from ..auditing.control import control

        return control(
            self.session, question, choices, receiver, verify_on, protect, strengths
        )

    @operation
    def read(self, passage, question, *, policy="relational", allow_abstain=True):
        """Extract a source span from a supplied passage without storing the text."""
        from .document import read_document

        return read_document(
            self.session, passage, question, policy=policy, allow_abstain=allow_abstain
        )

    @operation
    def compare_readers(self, passage, question):
        """Compare four span policies on one unedited generation.

        Every Readout reports the same shared model work. Do not sum it.
        """
        from .document import compare_readers

        return compare_readers(self.session, passage, question)

    @operation
    def predict(self, question, *, policy="hybrid", limit=0.22):
        """Choose whether to preserve a short answer in a paired-role task."""
        from .predictive import predict

        return predict(self, question, policy=policy, limit=limit)

    @operation
    def answer(
        self,
        question,
        *,
        policy="adaptive",
        max_new_tokens=8,
        gain=1.0,
        limit=0.22,
        extract=False,
    ):
        """Use a matched peer to isolate an evidence change in a short answer."""
        from .receiver import answer

        return answer(
            self,
            question,
            policy=policy,
            max_new_tokens=max_new_tokens,
            gain=gain,
            limit=limit,
            extract=extract,
        )

    def chat(self, message, *, max_new_tokens=64):
        return self.reply(message, max_new_tokens=max_new_tokens).text

    def generate(self, prompt, *, max_new_tokens=32):
        return self.reply(prompt, chat=False, max_new_tokens=max_new_tokens).text


def autonomous(
    model,
    *,
    capacity=96,
    top_k=2,
    cache_bytes=64 << 20,
    steer=False,
    geometry=False,
    **options,
):
    """One private runtime per user. Existing sessions remain caller-owned."""
    from .session import from_pretrained

    own = not isinstance(model, Session)
    if not own and options:
        raise ValueError("Loading options require a checkpoint")
    m = from_pretrained(model, **options) if own else model
    return Runtime(
        m,
        capacity=capacity,
        top_k=top_k,
        cache_bytes=cache_bytes,
        steer=steer,
        geometry=geometry,
        own=own,
    )


def from_torch(model, tokenizer, **options):
    """Attach to an existing eval-mode PyTorch Transformers model. Use exclusively while attached."""
    from .backend import TorchDecoder

    return Runtime(
        Session(TorchDecoder.borrowed(model, tokenizer)), own=True, **options
    )
