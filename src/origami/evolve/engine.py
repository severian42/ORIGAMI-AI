"""Verified recursive learning with separate discovery, selection and final testing."""

from collections import Counter
from contextlib import contextmanager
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

    def __post_init__(self):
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
        ]:
            x = getattr(self, name)
            if type(x) not in (int, float) or not lo <= x <= hi:
                raise ValueError("Invalid " + name)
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

    def __init__(self, model, *, config=EvolveConfig(), device="auto", max_weight_gb=4):
        from .fold import Fold

        start = perf_counter()
        if not isinstance(config, EvolveConfig):
            raise TypeError("Use EvolveConfig")
        if type(max_weight_gb) not in (float, int) or not 0 < max_weight_gb <= 64:
            raise ValueError("Check weight limit")
        base = TorchDecoder(model, device, False, None, int(1e9 * max_weight_gb))
        self.net = base.model
        self.device = base.device
        self.tok = base.tokenizer
        self.profile = base.fingerprint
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
        self._phase = "ready"
        self._report = dict(
            schema="origami.evolve.v1",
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

    def _prompts(self, prompts, seen):
        if not isinstance(prompts, (list, tuple)) or not 1 <= len(prompts) <= 1024:
            raise ValueError("Use 1 to 1024 prompts")
        from ..learning.trainer import normalize

        rows = []
        for q in prompts:
            if not isinstance(q, str) or not q.strip() or len(q) > 32768:
                raise ValueError("Invalid prompt")
            ids = self.tok.encode(q, add_special_tokens=False)
            if not ids or len(ids) + self.cfg.tokens > self.cfg.max_length:
                raise ValueError("Prompt too long or empty")
            keys = {normalize(q), tuple(ids)}
            if keys & seen:
                raise ValueError("Duplicate or overlapping prompts")
            seen.update(keys)
            rows.append((ids, [], None, None))
        return rows

    def generate(self, prompts, *, original=False):
        """Greedy completions. None means the stop was not reached within budget."""
        self._require("ready", "fitted", "audited", "mounted")
        rows = self._prompts(prompts, set())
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
                if (
                    n * self.net.config.vocab_size > 32000000
                    or width * len(group) > 16384
                ):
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
        import torch

        cfg = self.config
        counts = Counter()
        rng = torch.Generator().manual_seed(cfg.seed + 1009 * round_id)

        def sample(logits):
            v, indices = logits.float().topk(min(40, logits.shape[1]), dim=1)
            col = torch.multinomial((v.cpu() / 0.75).softmax(-1), 1, generator=rng)
            return indices.gather(1, col.to(indices.device)).squeeze(1)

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

    def _learn(self, archive, pairs, teacher, rng, lessons):
        import torch
        import torch.nn.functional as F

        cfg = self.config
        opt = torch.optim.AdamW(self.fold.params.values(), lr=cfg.lr, foreach=False)
        hard = [r for r, b in archive.values() if b]
        easy = [r for r, b in archive.values() if not b]
        pool = hard + easy
        stats = []
        for step in range(cfg.steps):
            # Both policies use the same sampling rule. Later archives may diverge.
            size = cfg.batch
            batch = []
            if lessons:
                # Always rehearse both sides of the task, even if self-search
                # recovers only one action. Keep the total batch size fixed.
                width = len(lessons[0])
                draws = max(1, size // (2 * width)) if pool else size // width
                batch = [row for unit in rng.choices(lessons, k=draws) for row in unit]
                size -= len(batch)
            if size:
                if not easy or not hard:
                    batch += rng.choices(pool, k=size)
                else:
                    n = round(size * cfg.frontier)
                    batch += rng.choices(hard, k=n) + rng.choices(easy, k=size - n)
            j = rng.randrange(len(pairs))
            old, labels = self._forward(pairs[j])
            ref = teacher[j].to(self.device)
            mask = labels != -100
            kl = F.kl_div(
                old.log_softmax(-1), ref, log_target=True, reduction="none"
            ).sum(-1)
            kl = kl.masked_select(mask).mean()
            _, pos, u, v = divergence(pairs[j])[0]
            interaction = paired_drift(old, ref, pos, u, v)
            logits, y = self._forward(batch)
            ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            rehearsal = F.cross_entropy(old.flatten(0, 1), labels.flatten())
            loss = (
                ce
                + 0.1 * rehearsal
                + 0.4 * kl
                + (0.2 if cfg.policy == "invariant" else 0.0) * interaction
            )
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
            self.work["updates"] += 1
            stats.append([ce.item(), kl.item(), interaction.item()])
        return dict(
            ce=float(np.mean(stats, axis=0)[0]),
            kl=float(np.mean(stats, axis=0)[1]),
            interaction=float(np.mean(stats, axis=0)[2]),
        )

    def _panel(self, sets):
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
    ):
        """Check prompt overlap, token lengths and pair encodings without a forward pass.

        This checks input shape only. No evaluation scores enter training or selection.
        """
        self._require("ready")
        seen = set()
        self._prompts(questions, seen)
        if scaffold:
            self._prompts([scaffold + q for q in questions], seen)
        for rows, paired in [
            (lessons, self.config.min_pairs > 0),
            (anchors, True),
            (calibration, False),
        ]:
            encoded = encode_rows(self.tok, rows, seen, self.cfg, 256)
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
            )
        self._sets(validation, seen)
        self._sets(tests, seen)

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
    ):
        """Search for externally verified completions. Train only on accepted responses and anchors."""
        self._require("ready")
        if not callable(verify) or not isinstance(scaffold, str):
            raise TypeError("Supply a local verifier and text scaffold")
        self._phase = "fitting"
        initial = self.fold.snapshot()
        try:
            self._run(
                questions, validation, anchors, verify, scaffold, calibration, lessons
            )
            self._phase = "fitted"
        except BaseException:
            self.fold.restore(initial)
            self._phase = "failed"
            raise
        return self.report()

    def _run(
        self, questions, validation, anchors, verify, scaffold, calibration, lessons
    ):
        import torch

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
        pairs_for_training = []
        if lessons is not None:
            if cfg.batch < 2 or cfg.batch % 2:
                raise ValueError("Use an even batch with paired lessons")
            seed_rows = encode_rows(self.tok, lessons, self._seen, self.cfg, 256)
            unpaired = cfg.min_pairs == 0 and all(row[3] is None for row in seed_rows)
            pairs_for_training = [
                [seed_rows[i] for i in g]
                for g in group_examples(seed_rows, not unpaired)
            ]
            if unpaired:
                self._report["lesson_examples"] = len(seed_rows)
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
            * self.net.config.vocab_size
            > 512000000
        ):
            raise ValueError("Reduce teacher cache below 512 MB")
        panel = self._panel(validation)
        guards = sum((v for k, v in panel.items() if k != "target"), [])
        base = self._measure(panel)
        best = self._report_scores(panel, base, base)
        if any(not r["initial"] for k, r in best.items() if k != "target"):
            raise ValueError("Each protected skill needs at least one correct baseline")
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
        with torch.no_grad():
            teacher = [self._forward(pair)[0].log_softmax(-1).cpu() for pair in pairs]
        if cfg.scoped:
            positive = queries[:256]
            w = fit_scope(self._features(positive + rows), len(positive), cfg.support)
            self.fold.scope.copy_(torch.from_numpy(w))
            self._use_scope = True
        rng = random.Random(cfg.seed)
        archive = {}
        for r in range(1, cfg.rounds + 1):
            t = perf_counter()
            # New weights change hidden coordinates. Re-read fixed, disjoint references
            # after promotion, never use self-generated examples as calibration labels.
            if cfg.refresh and r > 1 and self._report["rounds"][-1]["promoted"]:
                prism = [Prism(self._score(v, True)[1], cfg.seed) for v in refs]
            discovery = self._discover(
                questions, queries, hinted, verify, archive, prism, r, original
            )
            report = dict(round=r, search=discovery, search_seconds=perf_counter() - t)
            if not archive and not pairs_for_training:
                report.update(
                    promoted=False, reasons=["no verified traces"], candidate=best
                )
            else:
                chosen = self.fold.snapshot()
                t = perf_counter()
                training = self._learn(archive, pairs, teacher, rng, pairs_for_training)
                relative = self.fold.relative()
                report.update(
                    training=training,
                    relative=relative,
                    training_seconds=perf_counter() - t,
                )
                t = perf_counter()
                current = self._measure(panel)
                candidate = self._report_scores(panel, current, base)
                drift = math.expm1(float(self._score(guards)[0].mean()) - base_loss)
                reasons = []
                if relative > cfg.max_relative:
                    reasons.append("adapter norm")
                if not math.isfinite(drift) or drift > cfg.max_drift:
                    reasons.append("reference loss")
                if any(row["lost"] for k, row in candidate.items() if k != "target"):
                    reasons.append("protected regression")
                if candidate["target"]["correct"] <= best["target"]["correct"]:
                    reasons.append("no validation gain")
                if candidate["target"]["both"] < best["target"]["both"]:
                    reasons.append("pair regression")
                if reasons:
                    self.fold.restore(chosen)
                else:
                    best = candidate
                report.update(
                    promoted=not reasons,
                    reasons=reasons,
                    candidate=candidate,
                    drift=drift,
                    validation_seconds=perf_counter() - t,
                )
            report.update(retained=best, identifier=self.fold.identifier())
            self._report["rounds"].append(report)
        self._report["fit_seconds"] = perf_counter() - start

    def audit(self, tests, *, predictions=False):
        """Seal training. Compare base and promoted branch on disjoint prompts once."""
        self._require("fitted")
        if type(predictions) is not bool:
            raise ValueError("Use a boolean for predictions")
        self._phase = "sealed"
        start = perf_counter()
        panel = self._panel(tests)
        if panel.keys() != self._report["baseline"].keys():
            raise ValueError("Audit every validation skill")
        with self._original():
            base = self._measure(panel)
        final = self._measure(panel)
        stats = self._report_scores(panel, final, base)
        if self.config.scoped:
            routed = {k: int(self._switches(v).sum()) for k, v in panel.items()}
            with self._force_on():
                active = self._measure(panel)
            self._report.update(
                forced=self._report_scores(panel, active, base), routed=routed
            )
        reasons = release_reasons(stats, self.config)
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
        self._phase = "audited"
        return (self.report(), base, final) if predictions else self.report()

    def report(self):
        self._require("fitted", "audited")
        return copy.deepcopy(dict(self._report, work=self.work))

    def save_report(self, path):
        from .fold import write_once

        return write_once(
            path, json.dumps(self.report(), allow_nan=False, indent=2).encode()
        )

    def export(self, path):
        self._require("audited")
        if not self._report["accepted"]:
            raise ValueError("Export blocked: " + ", ".join(self._report["reasons"]))
        if self.fold.identifier() != self._audited:
            raise RuntimeError("Fold changed after audit")
        return self.fold.export(path)

    def mount(self, path):
        """Install a complete matching fold into a fresh inference session."""
        self._require("ready")
        stamp = self.fold.load(path)
        self._use_scope = self.config.scoped
        self._phase = "mounted"
        return stamp
