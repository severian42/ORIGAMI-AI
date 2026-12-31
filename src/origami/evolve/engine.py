"""Verified recursive learning with separate discovery, selection and final testing."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, asdict
import copy, json, math, random
from time import perf_counter

import numpy as np
from ..learning.generative import (
    ResponseOps,
    GenerationSettings,
    encode_rows,
    group_examples,
    compare,
    divergence,
)
from ..portable.backend import TorchDecoder
from .rehearsal import Rehearsal, check_inputs
from .traces import Prism, repeated
from .scope import Scope, fit_scope


@dataclass(frozen=True)
class EvolveConfig:
    rounds: int = 3
    steps: int = 16
    candidates: int = 3
    tokens: int = 32
    stop: str = "line"
    depth: int = 4
    rank: int = 8
    batch: int = 8
    seed: int = 42
    scoped: bool = False
    refresh: bool = True
    support: float = 0.5
    lr: float = 0.0005
    policy: str = "invariant"
    frontier: float = 0.8
    max_relative: float = 0.04
    max_drift: float = 0.2
    max_ppl: float = 65.0
    max_z: float = 4.5
    min_accuracy: float = 0.8
    min_pairs: float = 0.7
    selective: bool = False
    max_false_activation: float = 0.0
    counterfactual: float = 0.0
    min_class_recall: float = 0.0

    rehearsal: str = "legacy"
    project: bool = False
    step_projection: bool = False
    interference: float = 0.0
    transfer_guard: str = "margin"
    review_output: bool = False
    preserve_target: bool = False
    format_objective: str = "off"
    format_weight: float = 0.35
    preserve_format: bool = False
    curriculum: str = "off"
    geometry_weight: float = 2.0
    receiver_weight: float = 0.0

    def __post_init__(self):
        if (
            type(self.review_output) is not bool
            or type(self.preserve_target) is not bool
        ):
            raise ValueError("Use boolean review_output and preserve_target flags")
        if self.transfer_guard not in ("margin", "first", "stopped") or (
            self.selective and self.transfer_guard != "margin"
        ):
            raise ValueError(
                "Use margin, first or stopped transfer protection without selective routing"
            )
        if type(self.step_projection) is not bool or (
            self.project and self.step_projection
        ):
            raise ValueError("Choose either round or step projection")
        if type(self.project) is not bool or self.rehearsal not in (
            "legacy",
            "uniform",
            "paired",
            "adaptive",
        ):
            raise ValueError("Check rehearsal and project settings")
        if self.rehearsal != "legacy" and (
            type(self.batch) != int or self.batch < 4 or self.batch % 2
        ):
            raise ValueError("Use an even rehearsal batch of at least four")

        if type(self.selective) is not bool or (self.selective and not self.scoped):
            raise ValueError("Selective routing requires scoped=True")
        if (
            type(self.max_false_activation) not in (float, int)
            or not 0 <= self.max_false_activation < 1
            or (self.max_false_activation and not self.selective)
        ):
            raise ValueError(
                "Use a false activation budget in [0, 1) with selective routing"
            )
        if type(self.scoped) is not bool or type(self.refresh) is not bool:
            raise ValueError("Use boolean scope and refresh flags")
        for name, lo, hi in [
            ("rounds", 1, 12),
            ("steps", 1, 256),
            ("candidates", 0, 8),
            ("tokens", 2, 512),
            ("depth", 1, 16),
            ("rank", 1, 64),
            ("batch", 1, 32),
            ("seed", 0, 2**32 - 1),
        ]:
            x = getattr(self, name)
            if type(x) != int or not lo <= x <= hi:
                raise ValueError("Invalid " + name)
        for name, lo, hi in [
            ("lr", 1e-7, 0.01),
            ("frontier", 0, 1),
            ("support", 0, 1),
            ("max_relative", 1e-8, 0.25),
            ("max_drift", 0, 1),
            ("max_ppl", 1, 1e5),
            ("max_z", 0, 20),
            ("min_accuracy", 0, 1),
            ("min_pairs", 0, 1),
            ("counterfactual", 0, 2),
            ("receiver_weight", 0, 10),
            ("interference", 0, 2),
            ("min_class_recall", 0, 1),
        ]:
            x = getattr(self, name)
            if type(x) not in (int, float) or not lo <= x <= hi:
                raise ValueError("Invalid " + name)
        if self.interference and (
            self.candidates or self.rehearsal not in ("paired", "adaptive")
        ):
            raise ValueError(
                "Interference control requires candidates=0 and paired or adaptive rehearsal"
            )
        from .invariant import OBJECTIVES
        from .curriculum import check_config

        check_config(self)
        if self.receiver_weight and (
            self.candidates
            or self.rehearsal != "paired"
            or self.format_objective != "off"
            or self.interference
            or self.curriculum != "off"
            or self.counterfactual
            or self.selective
        ):
            raise ValueError(
                "Receiver training requires supervised paired lessons and no competing pair objective"
            )

        if (
            type(self.preserve_format) is not bool
            or (self.preserve_format and self.format_objective == "off")
            or self.format_objective not in OBJECTIVES
            or type(self.format_weight) not in (int, float)
            or not 0 <= self.format_weight <= 2
        ):
            raise ValueError("Check format objective or weight")
        if self.format_objective != "off" and (
            self.candidates
            or self.rehearsal != "paired"
            or self.batch % 4
            or self.counterfactual
            or self.interference
        ):
            raise ValueError(
                "Use supervised paired batches divisible by four and no additional pair loss"
            )
        if self.policy not in ("replay", "invariant") or self.stop not in (
            "line",
            "eos",
        ):
            raise ValueError("Check policy and stopping rule")


def paired_drift(logits, old, first, u, v):
    """Drift of pair interaction at the fork and of the shared output bias."""
    gap = logits[:, first, u] - logits[:, first, v]
    baseline = old[:, first, u] - old[:, first, v]
    a, b = (gap - baseline).unbind()
    return ((a - b) / 2).square() + 0.25 * ((a + b) / 2).square()


def release_reasons(scores, cfg):
    reasons = []
    target = scores["target"]
    if cfg.preserve_target and target["lost"]:
        reasons.append("lost target answers")
    if target["correct"] <= target["initial"]:
        reasons.append("no target gain")
    if target["correct"] < cfg.min_accuracy * target["n"]:
        reasons.append("target floor")
    if cfg.min_pairs and not target["pairs"]:
        reasons.append("missing target pairs")
    if target["both"] < cfg.min_pairs * target["pairs"]:
        reasons.append("paired floor")
    for k, v in scores.items():
        if k == "target":
            continue
        if not v["initial"]:
            reasons.append("no baseline for " + k)
        if v["lost"]:
            reasons.append("lost answers on " + k)
    return reasons


class Evolve(Scope, ResponseOps):
    """Own one local decoder. Only adapter tensors are optimized. Use one job per instance."""

    @staticmethod
    def harness(*, scope, budget=2048, rounds=3):
        """Discover reusable strategies and extract checked, unhinted lessons."""
        from .harness import Harness

        return Harness(scope=scope, budget=budget, rounds=rounds)

    @staticmethod
    def task(path, *, scope):
        """Open a bounded, model-independent session for verified task outcomes."""
        from .task_session import TaskSession

        return TaskSession(path, scope=scope)

    @staticmethod
    def engineer(path, *, scope):
        """Create a local coding session. The host owns inference and verification."""
        from .coding_engineer import CodingEngineer

        return CodingEngineer(path, scope=scope)

    def __new__(
        cls,
        model=None,
        *,
        config=EvolveConfig(),
        device="auto",
        max_weight_gb=4,
        backend="auto",
    ):
        if backend not in ("auto", "hf", "torch", "mlx"):
            raise ValueError("Use auto, hf, torch or mlx")
        if cls is Evolve and model is not None:
            if backend == "auto":
                from ..portable.discovery import _inspect
                from pathlib import Path
                from importlib.util import find_spec

                choices = (
                    (_inspect(Path(model).expanduser()) or {}).get("backends", [])
                    if isinstance(model, (str, Path)) and device == "auto"
                    else []
                )
                apple_alias = str(model).casefold() in (
                    "lfm",
                    "lfm3",
                    "smol",
                    "smollm3-3b",
                    "lfm3-1.7b-mlx-8bit",
                )
                if device == "auto" and (
                    apple_alias
                    or (
                        str(model) in ("smollm2", "smollm2-135m", "qwen2.5", "qwen3")
                        and find_spec("torch") is None
                        and find_spec("mlx") is not None
                    )
                ):
                    backend = "mlx"
                if device == "mlx" or (
                    "mlx" in choices
                    and ("hf" not in choices or find_spec("torch") is None)
                ):
                    backend = "mlx"
            if backend == "mlx":
                if device not in ("mlx", "auto"):
                    raise ValueError("MLX requires device=auto or mlx")
                try:
                    from .apple import AppleEvolve
                except (ImportError, RuntimeError, OSError) as exc:
                    from importlib.util import find_spec

                    if find_spec("mlx") is None:
                        raise ImportError(
                            "For MLX Evolve install origami-local[apple] on Apple Silicon"
                        ) from exc
                    raise RuntimeError(
                        "MLX is installed but could not initialize. Check Metal access and binary compatibility "
                        "with origami runtime doctor --backend mlx. " + str(exc)
                    ) from exc
                return object.__new__(AppleEvolve)
            if device == "mlx":
                raise ValueError("Choose backend=mlx")
        return object.__new__(cls)

    def _open(self, model, device, limit):
        from .fold import Fold

        base = TorchDecoder(model, device, False, None, limit)
        self.net = base.model
        self.device = base.device
        self.backend = "hf"
        self.tok = base.tokenizer
        self.vocab_size = self.net.config.vocab_size
        return base, Fold

    def __init__(
        self,
        model,
        *,
        config=EvolveConfig(),
        device="auto",
        max_weight_gb=4,
        backend="auto",
    ):
        start = perf_counter()
        if not isinstance(config, EvolveConfig):
            raise TypeError("Use EvolveConfig")
        if type(max_weight_gb) not in (float, int) or not 0 < max_weight_gb <= 64:
            raise ValueError("Check weight limit")
        base, Fold = self._open(model, device, int(1e9 * max_weight_gb))
        self.profile = base.fingerprint
        self.job_context = base.context
        self.config = config
        self.cfg = GenerationSettings(
            tokens=config.tokens,
            stop=config.stop,
            decode_batch=min(config.batch * 2, 32),
            max_length=min(1024, base.context),
            seed=config.seed,
        )
        if self.tok.eos_token_id is None:
            raise ValueError("Missing EOS")
        self.fold = Fold(self.net, self.profile, config)
        self.net.eval()
        self.work = dict(
            fit_positions=0, vocab_rows=0, decode_positions=0, candidates=0, updates=0
        )
        self.work["embedding_positions"] = 0
        self._use_scope = False
        self._scaffold = ""
        self.work["scope_positions"] = 0
        self._phase = "ready"
        self._report = dict(
            schema="origami.evolve.v1",
            backend=self.backend,
            settings=asdict(config),
            parameters=self.fold.count,
            setup_seconds=perf_counter() - start,
            rounds=[],
        )
        self._seen = set()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.net = self.fold = None
        self._scaffold = ""
        self._seen.clear()
        if hasattr(self, "_score_cache"):
            self._score_cache.clear()
        self._records = None
        self._plan = None
        self._phase = "closed"

    def _require(self, *phases):
        if self._phase not in phases:
            raise RuntimeError("Evolve session is " + self._phase)

    @contextmanager
    def _original(self):
        blocks = list(self.fold.blocks.values())
        state = [m.enabled for m in blocks]
        try:
            for m in blocks:
                m.enabled = False
            yield
        finally:
            for m, enabled in zip(blocks, state):
                m.enabled = enabled

    def _prompts(self, prompts, seen, panel="prompts"):
        if not isinstance(prompts, (list, tuple)) or not 1 <= len(prompts) <= 1024:
            raise ValueError("Use 1 to 1024 prompts")
        from ..learning.trainer import normalize

        rows = []
        for q in prompts:
            if not isinstance(q, str) or not q.strip() or len(q) > 32768:
                raise ValueError("Invalid prompt")
            ids = self.tok.encode(q, add_special_tokens=False)
            if not ids or len(ids) + self.cfg.tokens > self.cfg.max_length:
                raise ValueError(
                    f"Prompt too long or empty. {panel} row {len(rows)+1}: prompt={len(ids)}, generation budget={self.cfg.tokens}, context budget={self.cfg.max_length}"
                )
            keys = {normalize(q), tuple(ids)}
            if seen is not None and keys & seen:
                raise ValueError("Duplicate or overlapping prompts")
            if seen is not None:
                seen.update(keys)
            rows.append((ids, [], None, None))
        return rows

    def bind_dynamics(
        self, receiver, *, train, development, verification, protected, probe,
    ):
        """Learn a command reader from the effects of phrases on known short programs."""
        from .dynamics_language import bind

        return bind(
            self, receiver, train=train, development=development, verification=verification,
            protected=protected, probe=probe,
        )

    def crossed_receiver(
        self, *, train, development, verification, protected, labels, exclusive,
    ):
        """Resolve a two-by-two assignment with one positive per row and column."""
        if exclusive is not True:
            raise ValueError("The task must guarantee one positive per row and column")
        from .context_session import synthesize

        return synthesize(
            self, train=train, development=development, verification=verification,
            protected=protected, labels=labels, crossed=True,
        )

    def contextual_receiver(
        self, *, train, development, verification, protected, labels,
    ):
        """Learn from matched orders, verify on fresh sources, then answer one prompt at a time."""
        from .context_session import synthesize

        return synthesize(
            self, train=train, development=development, verification=verification,
            protected=protected, labels=labels,
        )

    def synthesize_receiver(
        self, *, train, development, verification, protected, labels, inverse, selective=False,
    ):
        """Build a frozen paired readout with separate confirmation and protection gates."""
        from .synthesis_session import synthesize

        return synthesize(
            self, train=train, development=development, verification=verification,
            protected=protected, labels=labels, inverse=inverse, selective=selective,
        )

    def engineer_receiver(
        self, *, train, development, labels, inverse, protected=(),
        epochs=(1, 4, 8), policy=None,
    ):
        """Diagnose, calibrate or train a reversible paired classifier in this session."""
        from .receiver_session import engineer

        return engineer(
            self, train=train, development=development, labels=labels,
            inverse=inverse, protected=protected, epochs=epochs, policy=policy,
        )

    def discover(
        self, *, train, development, labels, inverse, protected=(), holdout=(), plan=None,
        sweeps=1, strategies=("plain", "hard", "active"), keep_evidence=False,
    ):
        """Compare paired first-token training strategies, then restore the starting fold."""
        from .paired_search import discover

        return discover(
            self, train=train, development=development, labels=labels, inverse=inverse,
            protected=protected, holdout=holdout, plan=plan, sweeps=sweeps, strategies=strategies,
            keep_evidence=keep_evidence,
        )

    def relation_states(self, prompts, *, original=False):
        """Measure last-prompt residuals before the final block. Direct, unrouted diagnostic."""
        from .curriculum import hidden_forward

        self._require("ready", "audited", "mounted")
        if type(original) is not bool:
            raise ValueError("Use a boolean original flag")
        if self._phase == "audited" and not self._report["accepted"] and not original:
            raise RuntimeError("Audit blocked this branch. Use original=True")
        if (
            not original
            and (self.config.selective or self.config.scoped)
            and self._phase != "ready"
        ):
            raise ValueError("Use original=True for routed adapters")
        rows = self._prompts(prompts, set())
        width = min(self.config.batch, 16384 // max(len(r[0]) for r in rows))
        if self.backend == "hf":
            import torch

            context = torch.no_grad()
        else:
            context = nullcontext()
        out = []
        with self._original() if original else nullcontext(), context:
            for i in range(0, len(rows), width):
                # A one-token placeholder sets the projection width. No target enters the prompt.
                batch = [
                    (q, [self.tok.eos_token_id], None, None)
                    for q, *_ in rows[i : i + width]
                ]
                _, _, h = hidden_forward(self, batch)
                out.append(h.cpu().numpy() if self.backend == "hf" else np.asarray(h))
        value = np.vstack(out)
        if not np.isfinite(value).all():
            raise FloatingPointError("Nonfinite hidden states")
        return value

    def generate(self, prompts, *, original=False, fallback=False):
        """Greedy completions. None means review or no stop within budget.

        In selective mode, use decide() for reasons. Explicit fallback=True
        allows the original model to handle bypassed prompts.
        """
        self._require("ready", "fitted", "audited", "mounted")
        if self.config.selective and not (original or fallback):
            return [d["answer"] for d in self.decide(prompts)]
        rows = self._prompts(prompts, None)
        if self._phase == "audited" and not self._report["accepted"] and not original:
            raise RuntimeError("Audit blocked this branch. Use original=True")
        if original:
            with self._original():
                return self._decode(rows)
        return self._decode(rows)

    def _score(self, rows, features=False):
        import torch
        import torch.nn.functional as F

        losses = []
        vectors = []
        # Pool actual response states only, excluding the prompt and trailing stop.
        with torch.no_grad():
            for offset in range(0, len(rows), self.config.batch):
                group = rows[offset : offset + self.config.batch]
                width = max(len(x) + len(y) - 1 for x, y, *_ in group)
                tail = self.tok.encode("\n", add_special_tokens=False)
                n = sum(len(y) for x, y, *_ in group)
                if n * self.vocab_size > 32000000 or width * len(group) > 16384:
                    raise ValueError("Reduce trace batch")
                ids = [
                    x + y[:-1] + [0] * (width - len(x) - len(y) + 1)
                    for x, y, *_ in group
                ]
                with self._route(group):
                    h = self.net.model(
                        input_ids=torch.tensor(ids, device=self.device), use_cache=False
                    ).last_hidden_state
                chosen = []
                labels = []
                for i, (x, y, *_) in enumerate(group):
                    chosen.append(h[i, len(x) - 1 : len(x) + len(y) - 1])
                    labels.extend(y)
                    if features:
                        stop_len = 1 if y[-1] == self.tok.eos_token_id else len(tail)
                        if len(y) <= stop_len:
                            raise ValueError("Need at least one response state")
                        vectors.append(
                            h[i, len(x) : len(x) + len(y) - stop_len]
                            .float()
                            .mean(0)
                            .cpu()
                            .numpy()
                        )
                z = self.net.lm_head(torch.cat(chosen)).float()
                ce = F.cross_entropy(
                    z, torch.tensor(labels, device=self.device), reduction="none"
                )
                losses.extend(
                    [v.mean().item() for v in ce.split([len(y) for _, y, *_ in group])]
                )
                self.work["fit_positions"] += len(group) * width
                self.work["vocab_rows"] += n
        if not np.isfinite(losses).all():
            raise FloatingPointError("Invalid trace loss")
        return np.asarray(losses), vectors

    def _discover(
        self, questions, queries, hinted, verify, archive, prism, round_id, original
    ):
        cfg = self.config
        counts = Counter()
        sample = self._sampler(cfg.seed + 1009 * round_id)
        pending = list(range(len(questions)))
        scores = []
        for attempt in range(cfg.candidates):
            if not pending:
                break
            pool = hinted if attempt and hinted else queries
            paths = []
            responses = self._decode(
                [pool[i] for i in pending],
                paths=paths,
                sample=sample if attempt > int(bool(hinted)) else None,
            )
            counts["generated"] += len(pending)
            self.work["candidates"] += len(pending)
            proposals = []
            for i, text, ids in zip(pending, responses, paths, strict=True):
                if not text or repeated(text):
                    counts["unfinished" if not text else "repeated"] += 1
                    continue
                verdict = verify(questions[i], text)
                if type(verdict) is not bool:
                    raise TypeError("Verifier must return bool")
                if not verdict:
                    counts["wrong"] += 1
                    continue
                # Never train on unverified text following a stop embedded in a token.
                decoded = self.tok.decode(
                    ids[:-1] if ids[-1] == self.tok.eos_token_id else ids,
                    clean_up_tokenization_spaces=False,
                )
                if decoded.strip() != text or not (
                    decoded.endswith("\n") or ids[-1] == self.tok.eos_token_id
                ):
                    counts["unusable"] += 1
                    continue
                if ids[-1] != self.tok.eos_token_id:
                    tail = self.tok.encode("\n", add_special_tokens=False)
                    if not tail or len(ids) <= len(tail) or ids[-len(tail) :] != tail:
                        counts["fused_stop"] += 1
                        continue
                if attempt == 0:
                    counts["greedy_correct"] += 1
                proposals.append((i, (pool[i][0], ids, text, None)))
            prepared = proposals
            if prepared:
                ce, h = self._score([v for _, v in prepared], True)
                z = prism[int(pool is hinted)].score(h)
                if original is not prism:
                    fixed = original[int(pool is hinted)].score(h)
                    counts["rescued"] += int(
                        (
                            (fixed > cfg.max_z)
                            & (z <= cfg.max_z)
                            & (ce <= math.log(cfg.max_ppl))
                        ).sum()
                    )
                    counts["new_outliers"] += int(
                        (
                            (fixed <= cfg.max_z)
                            & (z > cfg.max_z)
                            & (ce <= math.log(cfg.max_ppl))
                        ).sum()
                    )
                for (i, row), loss, score in zip(prepared, ce, z, strict=True):
                    if not math.isfinite(score):
                        raise FloatingPointError("Invalid prism score")
                    if loss > math.log(cfg.max_ppl) or score > cfg.max_z:
                        counts["ppl" if loss > math.log(cfg.max_ppl) else "prism"] += 1
                        continue
                    scores.append((float(loss), float(score)))
                    pending.remove(i)
                    if attempt:
                        counts["recovered"] += 1
                    # The scaffold helps search only. Training always uses the bare request.
                    archive[i] = ((queries[i][0], *row[1:]), bool(attempt))
        return dict(
            counts=dict({"generated": 0}, **counts),
            archive=len(archive),
            frontier=sum(int(v[1]) for v in archive.values()),
            mean_nll=float(np.mean([s[0] for s in scores])) if scores else None,
            mean_z=float(np.mean([s[1] for s in scores])) if scores else None,
        )

    def _sampler(self, seed):
        import torch

        rng = torch.Generator().manual_seed(seed)

        def sample(logits):
            v, indices = logits.float().topk(min(40, logits.shape[1]), dim=1)
            col = torch.multinomial((v.cpu() / 0.75).softmax(-1), 1, generator=rng)
            return indices.gather(1, col.to(indices.device)).squeeze(1)

        return sample

    def _teacher(self, pairs):
        import torch

        with torch.no_grad():
            return [self._forward(pair)[0].log_softmax(-1).cpu() for pair in pairs]

    def _optimizer(self):
        import torch

        return torch.optim.AdamW(
            self.fold.params.values(), lr=self.config.lr, foreach=False
        )

    def _step(self, batch, pair, reference, sampler, draws, opt):
        import torch
        import torch.nn.functional as F

        cfg = self.config
        old, labels = self._forward(pair)
        ref = reference.to(self.device)
        mask = labels != -100
        kl = F.kl_div(old.log_softmax(-1), ref, log_target=True, reduction="none").sum(
            -1
        )
        kl = kl.masked_select(mask).mean()
        _, pos, u, v = divergence(pair)[0]
        interaction = paired_drift(old, ref, pos, u, v)
        geometry = old.new_zeros(())
        if cfg.curriculum != "off":
            from .curriculum import curriculum_forward

            logits, y, geometry, alignment = curriculum_forward(self, batch)
        else:
            logits, y = self._forward(batch)
        if sampler:
            sampler.observe(logits, batch, interaction.item())
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        rehearsal = F.cross_entropy(old.flatten(0, 1), labels.flatten())
        paired_loss = ce.new_zeros(())
        extra = [geometry.item(), alignment.item()] if cfg.curriculum != "off" else []
        penalty = ce.new_zeros(())
        form = ce.new_zeros(())
        if cfg.receiver_weight:
            geometry = self._reversal.loss(logits, batch, "hf")
            extra = [geometry.item()]
        if cfg.format_objective != "off":
            from .invariant import components

            i, j, u, v = torch.tensor(divergence(batch), device=logits.device).T
            a = logits[i, j, u] - logits[i, j, v]
            b = logits[i + 1, j, v] - logits[i + 1, j, u]
            values = components(a, b, cfg.format_objective, "hf")
            form = values[0]
            extra = [x.item() for x in values]
        elif cfg.interference:
            from .signal import components

            i, j, u, v = torch.tensor(
                divergence(batch[: draws * 2]), device=logits.device
            ).T
            a = logits[i, j, u] - logits[i, j, v]
            b = logits[i + 1, j, v] - logits[i + 1, j, u]
            paired_loss, penalty, shared, offset = components(a, b, "hf")
            extra = [penalty.item(), shared.item(), offset.item()]
        elif cfg.counterfactual:
            from ..learning.generative import contrast

            # The paired draws occupy the start of this batch. Compare only
            # at the first divergent answer token after a shared prefix.
            paired_loss = contrast(logits, divergence(batch[: draws * 2]))
        loss = (
            ce
            + (cfg.receiver_weight or cfg.geometry_weight) * geometry
            + cfg.format_weight * form
            + cfg.counterfactual * paired_loss
            + cfg.interference * penalty
            + 0.1 * rehearsal
            + 0.4 * kl
            + (0.2 if cfg.policy == "invariant" else 0.0) * interaction
        )
        if getattr(self, "_plain_sft", False):
            loss = ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            list(self.fold.params.values()), 1.0, foreach=False
        )
        if not torch.isfinite(norm) or not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training")
        if any(p.grad is None for p in self.fold.params.values()):
            raise RuntimeError("Disconnected adapter")
        opt.step()
        return [ce.item(), kl.item(), interaction.item(), paired_loss.item(), *extra]

    def _learn(self, archive, pairs, teacher, rng, lessons):
        cfg = self.config
        opt = self._optimizer()
        hard = [r for r, b in archive.values() if b]
        easy = [r for r, b in archive.values() if not b]
        pool = hard + easy
        sampler = None
        if cfg.rehearsal != "legacy":
            sampler = Rehearsal(
                cfg,
                archive,
                lessons,
                self._discovery_pairs,
                random.Random(rng.getrandbits(64)),
            )
        plan = None
        if cfg.receiver_weight:
            from .mastery import Reversal

            if archive:
                raise ValueError("Mastery requires only verified lessons")
            self._reversal = Reversal(lessons)
        if cfg.curriculum != "off":
            from .curriculum import CurriculumBatches

            if archive:
                raise ValueError("Curriculum needs verified paired lessons only")
            plan = CurriculumBatches(lessons, cfg, sampler.rng)
        if cfg.format_objective != "off":
            from .invariant import FormatBatches
            from .signal import verify_endpoints

            if archive:
                raise ValueError(
                    "Format rehearsal requires verified lesson groups only"
                )
            verify_endpoints(self.tok, lessons)
            plan = FormatBatches(lessons, cfg, sampler.rng)
        stats = []
        peak = 0.0
        sampled = Counter()
        practice_ids = {id(r) for r in pool}
        contractions = 0
        for step in range(cfg.steps):
            draws = 0
            if plan:
                batch, draws = plan.draw()
            elif sampler:
                batch, draws = sampler.draw()
            else:
                # Both policies use the same sampling rule. Later archives may diverge.
                size = cfg.batch
                batch = []
                if lessons:
                    # Always rehearse both sides of the task, even if self-search
                    # recovers only one action. Keep the total batch size fixed.
                    width = len(lessons[0])
                    draws = max(1, size // (2 * width)) if pool else size // width
                    batch = [
                        row for unit in rng.choices(lessons, k=draws) for row in unit
                    ]
                    size -= len(batch)
                if size:
                    if not easy or not hard:
                        batch += rng.choices(pool, k=size)
                    else:
                        n = round(size * cfg.frontier)
                        batch += rng.choices(hard, k=n) + rng.choices(easy, k=size - n)
            sampled.update(id(row) for row in batch if id(row) in practice_ids)
            j = rng.randrange(len(pairs))
            stats.append(self._step(batch, pairs[j], teacher[j], sampler, draws, opt))
            if cfg.step_projection:
                # Project before the next gradient, retaining AdamW moments.
                raw = self.fold.relative()
                peak = max(peak, raw)
                if raw > cfg.max_relative:
                    self.fold.contract(0.99 * cfg.max_relative / raw)
                    contractions += 1
                    if self.fold.relative() > cfg.max_relative:
                        raise FloatingPointError("Could not enforce step projection")
            self.work["updates"] += 1
        from .signal import training_summary
        from .invariant import summarize

        return dict(
            **(
                {"formats": summarize(stats, plan)}
                if cfg.format_objective != "off"
                else {}
            ),
            **({"curriculum": plan.summary(stats)} if cfg.curriculum != "off" else {}),
            **(
                {"receiver_loss": float(np.mean(stats, axis=0)[4])}
                if cfg.receiver_weight
                else {}
            ),
            practice=dict(draws=sum(sampled.values()), distinct=len(sampled)),
            **({"preservation": training_summary(stats)} if cfg.interference else {}),
            **({"rehearsal": sampler.report()} if sampler else {}),
            **(
                {"projection": dict(peak=peak, contractions=contractions)}
                if cfg.step_projection
                else {}
            ),
            counterfactual=float(np.mean(stats, axis=0)[3]),
            ce=float(np.mean(stats, axis=0)[0]),
            kl=float(np.mean(stats, axis=0)[1]),
            interaction=float(np.mean(stats, axis=0)[2]),
        )

    def _panel(self, sets):
        if "unsupported" in sets and self.config.selective:
            raise ValueError("Reserve unsupported for review prompts")
        if len(sets) < 2:
            raise ValueError("Supply target and protected skills")
        panel = self._sets(sets, self._seen)
        from ..learning.trainer import normalize

        # Refuse direct prompt leakage through the optional shared few-shot prefix.
        if self._scaffold:
            context = normalize(self._scaffold)
            if any(
                normalize(item["prompt"]) in context
                for v in sets.values()
                for item in v
            ):
                raise ValueError("Evaluation prompt appears in the scaffold")
        return panel

    def _report_scores(self, sets, pred, base):
        out = {}
        for k, rows in sets.items():
            stats = compare(rows, pred[k], base[k])
            pairs = [g for g in group_examples(rows) if len(g) == 2]

            def right(paths, g):
                return all(paths[k][i] == rows[i][2] for i in g)

            stats["initial_pairs"] = sum(right(base, g) for g in pairs)
            stats["lost_pairs"] = sum(
                right(base, g) and not right(pred, g) for g in pairs
            )
            out[k] = stats
        return out

    def plan_corrections(
        self, corrections, references, *, verify, budget, choices=("A", "B")
    ):
        """Estimate transfer before training. Use **plan.job() with this session's fit."""
        from .predictive import plan_corrections

        return plan_corrections(
            self, corrections, references, verify=verify, budget=budget, choices=choices
        )

    def preflight(
        self,
        questions,
        validation,
        *,
        anchors,
        lessons,
        calibration,
        tests,
        scaffold="",
        unsupported=None,
        reject_calibration=None,
        unsupported_test=None,
        transfer=None,
        discovery_pairs=None,
        guide=None,
        development=None,
    ):
        """Check prompt overlap, token lengths and pair encodings without a forward pass.

        This checks input shape only. No evaluation scores enter training or selection.
        """
        self._require("ready")
        check_inputs(self.config, lessons, questions, discovery_pairs)
        if self.config.format_objective != "off" and (
            not transfer or self.config.transfer_guard != "stopped" or guide
        ):
            raise ValueError("Need supervised training with stopped transfer checks")
        self._reviewer(guide, discovery_pairs, scaffold)
        seen = self._seen.copy()
        if getattr(self, "_plan", None) is not None:
            self._plan._check(questions, discovery_pairs, guide)
        elif guide is not None and guide.strategy.startswith("planned_"):
            raise ValueError("Use plan_corrections in this session first")
        self._prompts(questions, seen, "discover")
        if scaffold:
            self._prompts([scaffold + q for q in questions], seen, "scaffold.discover")
        for panel, rows, paired in [
            ("lessons", lessons, self.config.min_pairs > 0),
            ("anchors", anchors, True),
            ("calibration", calibration, False),
        ]:
            encoded = encode_rows(
                self.tok,
                rows,
                seen,
                self.cfg,
                (
                    4096
                    if panel == "lessons"
                    and (
                        self.config.format_objective != "off"
                        or self.config.curriculum != "off"
                        or self.config.receiver_weight
                    )
                    else 256
                ),
                panel=panel,
            )
            if self.config.receiver_weight and panel == "lessons":
                from .mastery import Reversal

                Reversal(
                    [[encoded[i] for i in g] for g in group_examples(encoded, True)]
                )
            if self.config.curriculum != "off" and panel == "lessons":
                from .curriculum import CurriculumBatches

                items = [[encoded[i] for i in g] for g in group_examples(encoded, True)]
                CurriculumBatches(items, self.config, random.Random(0))
            if self.config.format_objective != "off" and panel == "lessons":
                from .invariant import FormatBatches
                from .signal import verify_endpoints

                pairs = [[encoded[i] for i in g] for g in group_examples(encoded, True)]
                verify_endpoints(self.tok, pairs)
                FormatBatches(pairs, self.config, random.Random(0))
            if self.config.interference and panel == "lessons":
                from .signal import verify_endpoints

                verify_endpoints(
                    self.tok,
                    ([encoded[i] for i in g] for g in group_examples(encoded, True)),
                )
            for g in group_examples(encoded, paired):
                if len(g) == 2:
                    divergence([encoded[i] for i in g])
        if scaffold:
            encode_rows(
                self.tok,
                [dict(r, prompt=scaffold + r["prompt"]) for r in calibration],
                seen,
                self.cfg,
                256,
                panel="scaffold.calibration",
            )
        self._sets(validation, seen, panel="validation")
        self._sets(tests, seen, panel="test")
        self._scaffold = scaffold
        self._negatives(unsupported, seen, "unsupported training")
        self._negatives(reject_calibration, seen, "unsupported calibration")
        self._negatives(unsupported_test, seen, "unsupported test", 1024)
        if self.config.counterfactual or self.config.interference:
            self._check_pairs(lessons, validation, tests)
        from .predictive import transfer_rows
        from .evidence import digest_report

        self._check_layouts(development, transfer)
        if development is not None:
            transfer_rows(self, development, seen)
            self._development_digest = digest_report(development)
        if transfer is None and self.config.transfer_guard != "margin":
            raise ValueError("Explicit transfer protection requires transfer panels")
        if transfer is not None:
            transfer_rows(self, transfer, seen)
            self._transfer_digest = digest_report(transfer)

    def _check_layouts(self, *panels):
        if self._scaffold:
            from ..learning.trainer import normalize

            context = normalize(self._scaffold)
            for layouts in panels:
                if isinstance(layouts, dict):
                    for rows in layouts.values():
                        if isinstance(rows, (tuple, list)) and any(
                            isinstance(r, dict)
                            and isinstance(r.get("prompt"), str)
                            and normalize(r["prompt"]) in context
                            for r in rows
                        ):
                            raise ValueError(
                                "Alternate evaluation prompt appears in scaffold"
                            )

    def _check_pairs(self, lessons, *panels):
        if (
            not lessons
            or self.config.batch % 2
            or any("pair" not in r for r in lessons)
        ):
            raise ValueError(
                "Counterfactual training requires paired lessons and an even batch"
            )
        for panel in panels:
            if not any("pair" in r for r in panel["target"]):
                raise ValueError(
                    "Counterfactual training requires validation and test pairs"
                )

    def _reviewer(self, guide, pairs, scaffold):
        if guide is None:
            return None
        from .guide import DecisionGuide

        if not isinstance(guide, DecisionGuide):
            raise TypeError("Use a DecisionGuide")
        return guide._start(self, pairs, scaffold)

    def fit(
        self,
        questions,
        validation,
        *,
        anchors,
        verify,
        scaffold="",
        calibration=None,
        lessons=None,
        unsupported=None,
        reject_calibration=None,
        progress=None,
        discovery_pairs=None,
        guide=None,
        development=None,
    ):
        """Practice verified completions or acquire trusted paired corrections with a guide."""
        self._require("ready")
        if not callable(verify) or not isinstance(scaffold, str):
            raise TypeError("Supply a local verifier and text scaffold")
        if progress is not None and not callable(progress):
            raise ValueError("progress must be callable")
        if self.config.counterfactual or self.config.interference:
            self._check_pairs(lessons, validation)
        check_inputs(self.config, lessons, questions, discovery_pairs)
        self._discovery_pairs = (
            tuple(discovery_pairs) if discovery_pairs is not None else None
        )
        reviewer = self._reviewer(guide, self._discovery_pairs, scaffold)
        if getattr(self, "_plan", None) is not None:
            strategy = self._plan._check(questions, discovery_pairs, guide)
            if self.fold.identifier() != self._plan._identifier:
                raise ValueError("Plan is stale. Reopen the model and forecast again.")
            self._report["planning"] = dict(
                **self._plan.estimate(strategy),
                gradients=len(self._plan.forecasts) + 2 * self._plan.references,
                seconds=self._plan.seconds,
            )
        elif guide is not None and guide.strategy.startswith("planned_"):
            raise ValueError("Use plan_corrections in this session first")
        if guide is not None and (
            self.config.format_objective != "off"
            or self.config.curriculum != "off"
            or self.config.receiver_weight
        ):
            raise ValueError("Use supervised mode for structured lessons")
        if reviewer is not None:
            self._report["guidance"] = dict(
                strategy=guide.strategy,
                budget=guide.budget,
                **(dict(inquiry=guide.inquiry.describe()) if guide.inquiry else {}),
            )
        from .evidence import digest_report

        if hasattr(
            self, "_development_digest"
        ) and self._development_digest != digest_report(development):
            raise ValueError("Supply the same development layouts as preflight")
        self._phase = "fitting"
        initial = self.fold.snapshot()
        try:
            self._run(
                questions,
                validation,
                anchors,
                verify,
                scaffold,
                calibration,
                lessons,
                unsupported,
                reject_calibration,
                progress,
                reviewer,
                development,
            )
            self._phase = "fitted"
        except BaseException:
            self.fold.restore(initial)
            self._phase = "failed"
            raise
        return self.report()

    def _run(
        self,
        questions,
        validation,
        anchors,
        verify,
        scaffold,
        calibration,
        lessons,
        unsupported,
        reject_calibration,
        progress,
        reviewer,
        development,
    ):
        start = perf_counter()
        cfg = self.config
        queries = self._prompts(questions, self._seen)
        questions = tuple(questions)
        self._scaffold = scaffold
        if scaffold:
            from ..learning.trainer import normalize

            context = normalize(scaffold)
            if any(normalize(q) in context for q in questions):
                raise ValueError("Discovery prompt in scaffold")
        hinted = (
            self._prompts([scaffold + q for q in questions], self._seen)
            if scaffold
            else []
        )
        neg = self._negatives(unsupported, self._seen, "unsupported training")
        hold = self._negatives(
            reject_calibration, self._seen, "unsupported calibration"
        )
        pairs_for_training = []
        if lessons is not None:
            if cfg.batch < 2 or cfg.batch % 2:
                raise ValueError("Use an even batch with paired lessons")
            seed_rows = encode_rows(
                self.tok,
                lessons,
                self._seen,
                self.cfg,
                (
                    4096
                    if cfg.format_objective != "off"
                    or cfg.curriculum != "off"
                    or cfg.receiver_weight
                    else 256
                ),
            )
            unpaired = cfg.min_pairs == 0 and all(row[3] is None for row in seed_rows)
            pairs_for_training = [
                [seed_rows[i] for i in g]
                for g in group_examples(seed_rows, not unpaired)
            ]
            if unpaired:
                self._report["lesson_examples"] = len(seed_rows)
            if cfg.interference:
                from .signal import verify_endpoints

                verify_endpoints(self.tok, pairs_for_training)
            if cfg.counterfactual or cfg.rehearsal != "legacy":
                for pair in pairs_for_training:
                    divergence(pair)
            for row in lessons:
                if verify(row["prompt"], row["answer"].strip()) is not True:
                    raise ValueError("Lesson rejected by verifier")
        if not cfg.candidates and not pairs_for_training:
            raise ValueError("Supply verified paired lessons for supervised-only mode")
        self._report["lesson_pairs"] = sum(len(g) == 2 for g in pairs_for_training)
        rows = encode_rows(self.tok, anchors, self._seen, self.cfg, 256)
        pairs = [[rows[i] for i in g] for g in group_examples(rows, True)]
        if len(pairs) < 6:
            raise ValueError("Use at least six anchor pairs")
        if (
            sum(max(len(r[1]) for r in pair) * 2 for pair in pairs)
            * 4
            * self.vocab_size
            > 512000000
        ):
            raise ValueError("Reduce teacher cache below 512 MB")
        from .predictive import transfer_rows

        self._check_layouts(development)
        extra = transfer_rows(self, development, self._seen)
        panel = self._panel(validation)
        guards = sum((v for k, v in panel.items() if k != "target"), [])
        base = self._measure(panel)
        best = self._report_scores(panel, base, base)
        if any(not r["initial"] for k, r in best.items() if k != "target"):
            missing = [k for k, r in best.items() if k != "target" and not r["initial"]]
            raise ValueError(
                "Each protected skill needs at least one correct baseline. Check prompt format and stops for "
                + ", ".join(missing)
            )
        base_loss = float(self._score(guards)[0].mean())
        self._report.update(
            baseline=best,
            guard_nll=base_loss,
            questions=len(questions),
            scaffolded=bool(scaffold),
        )
        # Model unfamiliar task outputs in the context in which they were generated.
        # No gradients or selection labels enter either reference fit.
        reference = (
            rows
            if calibration is None
            else encode_rows(self.tok, calibration, self._seen, self.cfg, 256)
        )
        refs = [reference]
        if scaffold:
            if calibration is None:
                refs.append(reference)
            else:
                views = [dict(r, prompt=scaffold + r["prompt"]) for r in calibration]
                context = encode_rows(self.tok, views, self._seen, self.cfg, 256)
                refs.append(context)
        prism = original = [Prism(self._score(v, True)[1], cfg.seed) for v in refs]
        self._report["calibration"] = len(reference)
        self._report["anchors"] = len(rows)
        teacher = self._teacher(pairs)
        if cfg.scoped:
            positive = queries[:256]
            w = fit_scope(self._features(positive + rows), len(positive), cfg.support)
            self.fold.vector("scope")[:] = w
            if cfg.selective:
                self._fit_boundary(
                    (list(seed_rows) if lessons else []) + positive, neg, hold
                )
            self._use_scope = True
        dev_best = self._measure(extra) if extra else None
        rng = random.Random(cfg.seed)
        archive = {}
        for r in range(1, cfg.rounds + 1):

            def emit(stage, **details):
                if progress:
                    progress(
                        dict(
                            stage=stage,
                            round=r,
                            elapsed=perf_counter() - start,
                            work=self.work.copy(),
                            **details,
                        )
                    )

            emit("practice")
            t = perf_counter()
            # New weights change hidden coordinates. Re-read fixed, disjoint references
            # after promotion, never use self-generated examples as calibration labels.
            if cfg.refresh and r > 1 and self._report["rounds"][-1]["promoted"]:
                prism = [Prism(self._score(v, True)[1], cfg.seed) for v in refs]
            if reviewer is not None:
                inquiry = reviewer.guide.inquiry
                with self._original() if inquiry and inquiry.frozen else nullcontext():
                    review = reviewer.collect(self, questions, queries, verify, archive)
            discovery = self._discover(
                questions, queries, hinted, verify, archive, prism, r, original
            )
            report = dict(round=r, search=discovery, search_seconds=perf_counter() - t)
            if reviewer is not None:
                report["review"] = review
            emit("training", archive=discovery["archive"])
            if not archive and not pairs_for_training:
                report.update(
                    promoted=False, reasons=["no verified traces"], candidate=best
                )
            else:
                chosen = self.fold.snapshot()
                t = perf_counter()
                training = self._learn(archive, pairs, teacher, rng, pairs_for_training)
                relative = self.fold.relative()
                if cfg.project:
                    report["proposed_relative"] = relative
                    if relative > cfg.max_relative:
                        self.fold.contract(0.99 * cfg.max_relative / relative)
                        relative = self.fold.relative()
                report.update(
                    training=training,
                    relative=relative,
                    training_seconds=perf_counter() - t,
                )
                t = perf_counter()
                current = self._measure(panel)
                if cfg.selective:
                    current["target"] = [
                        a if on else None
                        for a, on in zip(
                            current["target"], self._switches(panel["target"])
                        )
                    ]
                candidate = self._report_scores(panel, current, base)
                if cfg.receiver_weight:
                    from .mastery import receiver_action

                    taught = self._measure({"target": seed_rows})
                    labels = [r[2] for r in seed_rows]
                    hit = sum(a == b for a, b in zip(taught["target"], labels))
                    both = sum(
                        all(taught["target"][i] == labels[i] for i in g)
                        for g in group_examples(seed_rows, True)
                    )
                    measured = dict(pairs=len(seed_rows) // 2, both=both, correct=hit)
                    report["mastery"] = dict(
                        teaching=measured,
                        action=receiver_action(measured, candidate["target"]),
                    )
                drift = math.expm1(float(self._score(guards)[0].mean()) - base_loss)
                reasons = []
                if relative > cfg.max_relative:
                    reasons.append("adapter norm")
                if not math.isfinite(drift) or drift > cfg.max_drift:
                    reasons.append("reference loss")
                if any(row["lost"] for k, row in candidate.items() if k != "target"):
                    reasons.append("protected regression")
                if cfg.preserve_target and candidate["target"]["lost"]:
                    reasons.append("target regression")
                if candidate["target"]["correct"] <= best["target"]["correct"]:
                    reasons.append("no validation gain")
                if candidate["target"]["both"] < best["target"]["both"]:
                    reasons.append("pair regression")
                if extra:
                    from .layouts import compare_development

                    comparison, dev_trial = compare_development(self, extra, dev_best)
                    report["development"] = comparison
                    reasons.extend(
                        "lost development answers on " + name
                        for name, v in comparison.items()
                        if v["lost"]
                    )
                if reasons:
                    self.fold.restore(chosen)
                else:
                    best = candidate
                    if extra:
                        dev_best = dev_trial
                report.update(
                    promoted=not reasons,
                    reasons=reasons,
                    candidate=candidate,
                    drift=drift,
                    validation_seconds=perf_counter() - t,
                )
            if extra and "development" not in report:
                from .layouts import compare_development

                report["development"], _ = compare_development(self, extra, dev_best)
            if "mastery" in report:
                step = report["mastery"]
                step["next"] = step["action"] if report["promoted"] else "preserve"
            report.update(retained=best, identifier=self.fold.identifier())
            self._report["rounds"].append(report)
            emit(
                "validation",
                correct=report["candidate"]["target"]["correct"],
                n=best["target"]["n"],
                promoted=report["promoted"],
                reasons=list(report["reasons"]),
            )
        self._report["fit_seconds"] = perf_counter() - start

    def check_transfer(self, transfer):
        """Inspect fresh complementary panels on a mounted adapter. No re-certification."""
        from .predictive import transfer_rows, transfer_check

        self._require("mounted")
        if transfer is None:
            raise ValueError("Supply at least one transfer panel")
        return transfer_check(self, transfer_rows(self, transfer, set()))

    def audit(
        self,
        tests,
        *,
        predictions=False,
        unsupported=None,
        records=False,
        transfer=None,
        record_context=None,
    ):
        """Seal training. Compare base and promoted branch on disjoint prompts once."""
        self._require("fitted")
        if record_context is not None:
            if (
                not records
                or not isinstance(record_context, tuple)
                or len(record_context) != 2
            ):
                raise ValueError(
                    "Private context requires records and a (primary_layout, groups) tuple"
                )
            primary, groups = record_context
            if (
                not isinstance(primary, str)
                or not primary.strip()
                or not isinstance(groups, dict)
                or any(not isinstance(g, str) or not g.strip() for g in groups.values())
            ):
                raise ValueError(
                    "Supply a primary layout and group names keyed by pair"
                )
        if type(predictions) is not bool:
            raise ValueError("Use a boolean for predictions")
        if hasattr(self, "_transfer_digest"):
            from .evidence import digest_report

            if transfer is None or self._transfer_digest != digest_report(transfer):
                raise ValueError("Supply the same transfer panels as preflight")
        if transfer is None and self.config.transfer_guard != "margin":
            raise ValueError("Explicit transfer protection requires transfer panels")
        formatted = self.config.format_objective != "off"
        if formatted and (not transfer or self.config.transfer_guard != "stopped"):
            raise ValueError("Format export requires a stopped alternate panel")
        self._phase = "sealed"
        start = perf_counter()
        if type(records) is not bool:
            raise ValueError("records must be boolean")
        if (self.config.counterfactual or self.config.interference) and not any(
            "pair" in r for r in tests["target"]
        ):
            raise ValueError("Missing counterfactual test pairs")
        panel = self._panel(tests)
        transfer_records = [] if records or formatted else None
        outside = self._negatives(unsupported, self._seen, "unsupported test", 1024)
        if transfer is not None:
            from .predictive import transfer_rows, transfer_check

            self._check_layouts(transfer)
            transfer_inputs = transfer_rows(self, transfer, self._seen)
            self.work["transfer_pairs"] = sum(
                len(rows) // 2 for rows in transfer_inputs.values()
            )
            self._report["transfer"] = transfer_check(
                self, transfer_inputs, records=transfer_records
            )
        if panel.keys() != self._report["baseline"].keys():
            raise ValueError("Audit every validation skill")
        from .layouts import Paths

        before, after = Paths(), Paths()
        capture = record_context is not None
        with self._original():
            base = self._measure(panel, **({"paths": before} if capture else {}))
        final = self._measure(panel, **({"paths": after} if capture else {}))
        active = final
        flags = {k: [True] * len(v) for k, v in panel.items()}
        if self.config.scoped:
            flags = {k: self._switches(v).tolist() for k, v in panel.items()}
        if self.config.selective:
            final["target"] = [
                a if on else None for a, on in zip(final["target"], flags["target"])
            ]
        stats = self._report_scores(panel, final, base)
        if self.config.scoped:
            routed = {k: sum(v) for k, v in flags.items()}
            with self._force_on():
                active = self._measure(panel)
            self._report.update(
                forced=self._report_scores(panel, active, base), routed=routed
            )
        from .evidence import class_scores, records_for, extra_reasons

        self._report["classes"] = class_scores(
            panel["target"], final["target"], flags["target"]
        )
        self._records = None
        if records:
            self._records = records_for(tests, base, final, active, flags)
            if capture:
                for i, item in enumerate(self._records):
                    before.attach(item, "original", i)
                    after.attach(item, "deployed", i)
        if outside:
            switches = self._switches(outside).tolist()
            with self._original():
                old = self._decode(outside)
            with self._force_on():
                forced = self._decode(outside)
            results = [a if on else None for a, on in zip(forced, switches)]
            self._report["unsupported"] = dict(
                n=len(outside),
                activated=sum(switches),
                answered=sum(bool(a) for a in results),
                forced_answers=sum(bool(a) for a in forced),
            )
            if records:
                for q, b, a, f, on in zip(unsupported, old, results, forced, switches):
                    self._records.append(
                        dict(
                            panel="unsupported",
                            prompt=q,
                            expected=None,
                            original=b,
                            deployed=a,
                            forced=f,
                            routed=on,
                            action="answer" if a else "review",
                        )
                    )
        if records:
            import hashlib

            if record_context is not None:
                primary, groups = record_context
                for row in self._records:
                    if row["panel"] == "target":
                        row.update(layout=primary, group=groups[row["pair"]])
                for row in transfer_records:
                    row.update(group=groups[row["pair"]])
            self._records.extend(transfer_records)
            digest = hashlib.sha256()
            for line in self._prediction_lines():
                digest.update(line)
            self._report["predictions_sha256"] = digest.hexdigest()
        if formatted:
            from .invariant import joint_audit

            primary = records_for(tests, base, final, active, flags)
            self._report["format_audit"] = joint_audit(
                primary + transfer_records,
                transfer,
                preserve_format=self.config.preserve_format,
            )
        reasons = release_reasons(stats, self.config) + extra_reasons(
            self._report, self.config
        )
        if not any(r["promoted"] for r in self._report["rounds"]):
            reasons.append("no promoted branch")
        self._report.update(
            audit=stats,
            accepted=not reasons,
            reasons=reasons,
            audit_seconds=perf_counter() - start,
        )
        self._audited = self.fold.identifier()
        self._report["identifier"] = self._audited
        self._report["work"] = self.work.copy()
        self._phase = "audited"
        return (self.report(), base, final) if predictions else self.report()

    def report(self):
        self._require("fitted", "audited")
        return copy.deepcopy(
            dict(self._report, work=self._report.get("work", self.work))
        )

    def _prediction_lines(self):
        for row in self._records:
            yield (json.dumps(row, ensure_ascii=False) + "\n").encode()

    def save_predictions(self, path):
        """Private, opt-in item evidence. Kept out of the portable report."""
        from .artifacts import write_once

        self._require("audited")
        if self._records is None:
            raise RuntimeError("Call audit with records=True")
        return write_once(path, self._prediction_lines())

    def save_report(self, path):
        from .artifacts import write_once

        return write_once(
            path, json.dumps(self.report(), allow_nan=False, indent=2).encode()
        )

    def export(self, path):
        self._require("audited")
        if not self._report["accepted"]:
            raise ValueError("Export blocked: " + ", ".join(self._report["reasons"]))
        if self.fold.identifier() != self._audited:
            raise RuntimeError("Fold changed after audit")
        from .evidence import digest_report, validate_report

        data = self.report()
        validate_report(data)
        return self.fold.export(path, audit_digest=digest_report(data))

    def mount(self, path, *, audit_digest=None):
        """Install a complete matching fold into a fresh inference session."""
        self._require("ready")
        stamp = self.fold.load(path, audit_digest=audit_digest)
        self._use_scope = self.config.scoped
        self._phase = "mounted"
        return stamp
