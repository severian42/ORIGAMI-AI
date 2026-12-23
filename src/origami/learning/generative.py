"""Full-parameter causal tuning with paired answer contrasts and generation gates."""

import copy
import json
import os
import random
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter
from .trainer import normalize
from ..portable.backend import TorchDecoder, select_device


@dataclass(frozen=True)
class GenerationSettings:
    strategy: str = "distill"
    lr: float = 2e-5
    steps: int = 32
    check_every: int = 8
    batch: int = 16
    replay_batch: int = 6
    decode_batch: int = 32
    tokens: int = 32
    max_length: int = 256
    max_lost: int = 0
    stop: str = "eos"
    seed: int = 42

    def __post_init__(self):
        if self.strategy not in (
            "sft",
            "replay",
            "distill",
            "relational",
            "shuffled",
        ) or self.stop not in ("line", "eos"):
            raise ValueError("Check strategy and stop rule")
        if type(self.lr) not in (float, int) or not 1e-9 <= self.lr <= 0.01:
            raise ValueError("Bad learning rate")
        for k, lo, hi in [
            ("steps", 1, 10000),
            ("check_every", 1, 10000),
            ("batch", 1, 128),
            ("replay_batch", 0, 64),
            ("decode_batch", 1, 128),
            ("tokens", 1, 512),
            ("max_length", 8, 2048),
            ("max_lost", 0, 1024),
            ("seed", 0, 2**32 - 1),
        ]:
            if type(getattr(self, k)) != int or not lo <= getattr(self, k) <= hi:
                raise ValueError("Invalid " + k)
        if (
            self.steps % self.check_every
            or self.steps // self.check_every > 64
            or self.tokens >= self.max_length
        ):
            raise ValueError(
                "Use at most 64 regular checkpoints and reserve prompt space"
            )


def encode_rows(tok, rows, seen, settings, limit, train=False, *, panel="rows"):
    if not isinstance(rows, (tuple, list)) or not 1 <= len(rows) <= limit:
        raise ValueError(f"Require 1 to {limit} examples")
    examples = []
    for r in rows:
        if not isinstance(r, dict) or not {"prompt", "answer"} <= set(r) <= {
            "prompt",
            "answer",
            "pair",
        }:
            raise ValueError("Use prompt, answer and optional pair")
        if any(
            not isinstance(r[k], str) or len(r[k]) > 32768 or not r[k].strip()
            for k in ("prompt", "answer")
        ):
            raise ValueError("Use nonempty text")
        if "pair" in r and (
            not isinstance(r["pair"], str)
            or not r["pair"].strip()
            or len(r["pair"]) > 100
        ):
            raise ValueError("Use a nonempty pair identifier")
        q = tok.encode(r["prompt"], add_special_tokens=False)
        answer = r["answer"]
        if settings.stop == "line" and "\n" in answer:
            raise ValueError("Line mode requires single-line answers")
        y = tok.encode(answer, add_special_tokens=False)
        tail = (
            tok.encode("\n", add_special_tokens=False)
            if settings.stop == "line"
            else [tok.eos_token_id]
        )
        if not q or not y or not tail or None in tail or tok.eos_token_id in y:
            raise ValueError("Invalid prompt, response or stop token")
        if len(q) + max(len(y) + len(tail), settings.tokens) > settings.max_length or (
            not train and len(y) + len(tail) > settings.tokens
        ):
            raise ValueError(
                f"Increase max_length or generation tokens. No truncation applied. {panel} row {len(examples)+1}: "
                f"prompt={len(q)}, response including stop={len(y)+len(tail)}, "
                f"generation budget={settings.tokens}, context budget={settings.max_length}"
            )
        keys = {normalize(r["prompt"]), tuple(q)}
        if keys & seen:
            raise ValueError("Duplicate or overlapping prompts")
        seen.update(keys)
        examples.append((q, y + tail, answer.strip(), r.get("pair")))
    return examples


def group_examples(rows, paired=False):
    groups = {}
    for i, (_, _, _, key) in enumerate(rows):
        if paired and key is None:
            raise ValueError("Supply counterfactual pairs")
        groups.setdefault(key if key is not None else i, []).append(i)
    for k, g in groups.items():
        if isinstance(k, str) and (len(g) != 2 or rows[g[0]][2] == rows[g[1]][2]):
            raise ValueError("Each named pair needs two different answers")
    return list(groups.values())


def divergence(rows):
    """Return positions and competing tokens only where both prefixes match."""
    idx = []
    for i in range(0, len(rows), 2):
        a, b = rows[i][1], rows[i + 1][1]
        for j, (u, v) in enumerate(zip(a, b)):
            if u != v:
                idx.append((i, j, u, v))
                break
        else:
            raise ValueError("Paired answers must diverge")
    return idx


def contrast(logits, index):
    import torch

    i, j, u, v = torch.tensor(index, device=logits.device).T
    a = logits[i, j, u] - logits[i, j, v]
    b = logits[i + 1, j, v] - logits[i + 1, j, u]
    # The shared preference for one answer cancels. Supervised CE still trains both views.
    return torch.nn.functional.softplus(1 - (a + b) * 0.5).mean()


def compare(rows, pred, base):
    ok = [p == r[2] for r, p in zip(rows, pred, strict=True)]
    old = [p == r[2] for r, p in zip(rows, base, strict=True)]
    groups = [g for g in group_examples(rows) if len(g) == 2]
    return dict(
        n=len(rows),
        correct=sum(ok),
        initial=sum(old),
        lost=sum(a and not b for a, b in zip(old, ok)),
        gained=sum(b and not a for a, b in zip(old, ok)),
        changed=sum(a != b for a, b in zip(base, pred)),
        pairs=len(groups),
        both=sum(all(ok[i] for i in g) for g in groups),
    )


def rank(stats, limit):
    new = stats["target"]
    old = [r for k, r in stats.items() if k != "target"]
    return (
        all(v["lost"] <= limit for v in old),
        new["correct"],
        new["both"],
        -sum(v["lost"] for v in old),
        -sum(v["changed"] for v in old),
    )


class ResponseOps:
    """Shared prompt encoding, response projection and cached decoding."""

    def _forward(self, rows):
        import torch

        width = max(len(x) + len(y) - 1 for x, y, *_ in rows)
        m = max(len(y) for _, y, *_ in rows)
        if (
            len(rows) * width > 16384
            or len(rows) * m * self.net.config.vocab_size > 65000000
        ):
            raise ValueError("Reduce training batch or response length")
        ids = []
        positions = []
        labels = []
        for q, y, *_ in rows:
            seq = q + y[:-1]
            ids.append(seq + [0] * (width - len(seq)))
            positions.append(list(range(len(q) - 1, len(seq))) + [0] * (m - len(y)))
            labels.append(y + [-100] * (m - len(y)))
        h = self.net.model(
            input_ids=torch.tensor(ids, device=self.device), use_cache=False
        ).last_hidden_state
        chosen = h[
            torch.arange(len(rows), device=self.device)[:, None],
            torch.tensor(positions, device=self.device),
        ]
        self.work["fit_positions"] += len(rows) * width
        self.work["vocab_rows"] += len(rows) * m
        return self.net.lm_head(chosen).float(), torch.tensor(
            labels, device=self.device
        )

    def _decode(self, rows, *, paths=None, sample=None):
        import torch

        cfg = self.cfg
        results = []
        self.net.eval()
        with torch.inference_mode():
            for start in range(0, len(rows), cfg.decode_batch):
                group = rows[start : start + cfg.decode_batch]
                w = max(len(r[0]) for r in group)
                if len(group) * (w + cfg.tokens) > 16384:
                    raise ValueError("Reduce decode_batch")
                # A causal prefill ignores future padding. Gather each real last position,
                # then mask cached padding and advance RoPE from each prompt length.
                inputs = torch.tensor(
                    [r[0] + [0] * (w - len(r[0])) for r in group], device=self.device
                )
                mask = torch.tensor(
                    [[1] * len(r[0]) + [0] * (w - len(r[0])) for r in group],
                    device=self.device,
                )
                # Keep the full budget even after a stop for matched experiments.
                lengths = mask.sum(1, keepdim=True)
                pos = torch.arange(w, device=self.device)[None, :].expand(
                    len(group), -1
                )
                at = (torch.arange(len(group), device=self.device), lengths[:, 0] - 1)
                cache = None
                pieces = []
                for step in range(cfg.tokens):
                    out = self.net.model(
                        input_ids=inputs,
                        attention_mask=mask if step else None,
                        position_ids=pos,
                        past_key_values=cache,
                        use_cache=True,
                    )
                    cache = out.past_key_values
                    logits = self.net.lm_head(
                        out.last_hidden_state[:, -1]
                        if step
                        else out.last_hidden_state[at]
                    )
                    if not pieces and hasattr(paths, "batch"):
                        paths.batch(
                            range(len(paths), len(paths) + len(group)), w, logits.dtype
                        )
                    pieces.append(
                        (
                            logits.argmax(1) if sample is None else sample(logits)
                        ).masked_fill(~torch.isfinite(logits).all(1), -1)
                    )
                    inputs = pieces[-1][:, None]
                    mask = torch.cat([mask, torch.ones_like(inputs)], dim=1)
                    pos = lengths + step
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite generation")
                self.work["decode_positions"] += (w + cfg.tokens - 1) * len(group)
                for ids in torch.stack(pieces, dim=1).tolist():
                    if -1 in ids:
                        raise FloatingPointError("Invalid generated logits")
                    if paths is not None:
                        for j, token in enumerate(ids, 1):
                            if token == self.tok.eos_token_id or (
                                cfg.stop == "line"
                                and "\n"
                                in self.tok.decode(
                                    ids[:j], clean_up_tokenization_spaces=False
                                )
                            ):
                                break
                        paths.append(ids[:j])
                    stopped = self.tok.eos_token_id in ids
                    if stopped:
                        ids = ids[: ids.index(self.tok.eos_token_id)]
                    text = self.tok.decode(ids, clean_up_tokenization_spaces=False)
                    if cfg.stop == "line" and "\n" in text:
                        text = text.split("\n", 1)[0]
                        stopped = True
                    results.append(text.strip() if stopped else None)
        return results

    def _measure(self, sets, *, paths=None):
        extra = {"paths": paths} if paths is not None else {}
        pred = self._decode([v for rows in sets.values() for v in rows], **extra)
        out = {}
        offset = 0
        for k, v in sets.items():
            out[k] = pred[offset : offset + len(v)]
            offset += len(v)
        return out

    def _sets(self, sets, seen, *, panel="panel"):
        if (
            not isinstance(sets, dict)
            or "target" not in sets
            or len(sets) > 16
            or any(not isinstance(k, str) or not k.strip() or len(k) > 80 for k in sets)
        ):
            raise ValueError(
                "Name the new skill target and supply up to 15 guard skills"
            )
        data = {
            k: encode_rows(self.tok, v, seen, self.cfg, 1024, panel=f"{panel}.{k}")
            for k, v in sets.items()
        }
        for v in data.values():
            group_examples(v)
        return data


class GenerativeTrainer(ResponseOps):
    """Own one local model and a recoverable initial state. Each fit starts at base."""

    def __init__(self, model, *, device="auto", max_weight_gb=4):
        import torch

        start = perf_counter()
        self.device = select_device(torch, device)
        backend = TorchDecoder(model, "cpu", False, None, int(max_weight_gb * 1e9))
        self.tok = backend.tokenizer
        if self.tok.eos_token_id is None:
            raise ValueError("Require EOS token")
        self.profile = backend.fingerprint
        self.context = backend.context
        self.net = backend.model
        self.count = sum(p.numel() for p in self.net.parameters())
        self._base = self._snapshot()
        self.net.to(self.device)
        self.setup = perf_counter() - start
        self._report = None
        self._sealed = False

    def restart(self):
        """Discard a complete trial, including its report. Always return to the original decoder."""
        if self.net is None:
            raise RuntimeError("Closed training session")
        self._restore(self._base)
        self._sealed = False
        self._report = None
        self._seen = set()

    def _snapshot(self):
        return {
            k: v.detach().to("cpu", copy=True) for k, v in self.net.state_dict().items()
        }

    def _restore(self, state):
        self.net.load_state_dict(state, strict=True)
        self.net.eval().requires_grad_(False)
        self.net.zero_grad(set_to_none=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.net = self._base = None
        self._seen = set()

    def fit(
        self,
        train,
        monitor,
        *,
        replay=(),
        settings=GenerationSettings(),
        preservation=None,
        protect=None,
    ):
        """Optimize all parameters and restore the best feasible monitored checkpoint."""
        if self.net is None or self._sealed:
            raise RuntimeError("Closed or audited training session")
        if (
            not isinstance(settings, GenerationSettings)
            or settings.max_length > self.context
        ):
            raise ValueError("Check settings or context length")
        if self._report is not None:
            raise RuntimeError(
                "Use restart() for an independent trial from the original model"
            )
        self.cfg = settings
        self._restore(self._base)
        self.work = dict(fit_positions=0, vocab_rows=0, decode_positions=0)
        self._seen = set()
        data = encode_rows(self.tok, train, self._seen, settings, 50000, True)
        memory = (
            encode_rows(self.tok, replay, self._seen, settings, 2048, True)
            if replay
            else []
        )
        gates = self._sets(monitor, self._seen)
        from .preservation import Preservation

        if (preservation is None) != (protect is None):
            raise ValueError("Supply both preservation and protect")
        guards = None
        if preservation is not None:
            if (
                not isinstance(preservation, Preservation)
                or not isinstance(protect, dict)
                or not protect
                or len(protect) > 128
                or any(
                    not isinstance(k, str) or not k.strip() or len(k) > 80
                    for k in protect
                )
            ):
                raise ValueError(
                    "Specify a preservation policy and named protection sets"
                )
            guards = {
                k: encode_rows(self.tok, v, self._seen, settings, 128)
                for k, v in protect.items()
            }
        try:
            import torch

            if (
                sum(len(v[1]) for v in memory) * self.net.config.vocab_size * 4
                > 1_000_000_000
            ):
                raise ValueError(
                    "Replay teacher cache exceeds 1 GB. Reduce replay tokens"
                )
            devices = [torch.cuda.current_device()] if self.device == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(settings.seed)
                if self.device == "cuda":
                    torch.cuda.manual_seed(settings.seed)
                if self.device == "mps":
                    original = torch.mps.get_rng_state()
                    torch.mps.manual_seed(settings.seed)
                try:
                    self._report = self._train(
                        data, memory, gates, preservation, guards
                    )
                finally:
                    if self.device == "mps":
                        torch.mps.set_rng_state(original)
        except BaseException:
            self._restore(self._base)
            raise
        return self.report()

    def _train(self, data, memory, gates, preservation, guards):
        import torch
        import torch.nn.functional as F

        cfg = self.cfg
        start = perf_counter()
        paired = cfg.strategy in ("relational", "shuffled")
        if memory and not cfg.replay_batch:
            raise ValueError("Use a positive replay batch with replay data")
        if cfg.strategy != "sft" and not (memory and cfg.replay_batch):
            raise ValueError("Provide replay examples, or use sft")
        groups = group_examples(data, paired)
        for group in groups:
            if len(group) == 2:
                divergence([data[i] for i in group])
        if not all(len(g) == len(groups[0]) for g in groups) or cfg.batch % len(
            groups[0]
        ):
            raise ValueError("Use uniform groups and aligned batch size")
        size = cfg.batch // len(groups[0])
        if size > len(groups) or cfg.replay_batch > len(memory) and memory:
            raise ValueError("Batch exceeds dataset")
        if cfg.strategy == "shuffled" and size < 2:
            raise ValueError("Need multiple pairs")
        rng = random.Random(cfg.seed)
        history = []
        base = self._measure(gates)
        baseline = {k: compare(v, base[k], base[k]) for k, v in gates.items()}
        best = rank(baseline, cfg.max_lost)
        chosen = self._base
        selected = 0
        # Same output support and teacher forwards across matched arms.
        teacher = {}
        with torch.no_grad():
            for i in range(0, len(memory), max(1, cfg.replay_batch)):
                batch = memory[i : i + max(1, cfg.replay_batch)]
                logits, _ = self._forward(batch)
                for j, r in enumerate(batch):
                    teacher[i + j] = (
                        logits[j, : len(r[1])].log_softmax(-1).cpu().clone()
                    )
        from .preservation import Preflight

        guard = (
            Preflight(self, preservation, guards) if preservation is not None else None
        )
        self.net.requires_grad_(True)
        opt = torch.optim.AdamW(
            self.net.parameters(), lr=cfg.lr, weight_decay=0.01, foreach=False
        )
        pressure = 1.0
        trace = []
        for step in range(1, cfg.steps + 1):
            new = [data[i] for g in rng.sample(groups, size) for i in g]
            ix = rng.sample(range(len(memory)), cfg.replay_batch) if memory else []
            rows = new + [memory[i] for i in ix]
            self.net.train()
            opt.zero_grad(set_to_none=True)
            logits, y = self._forward(rows)
            loss = F.cross_entropy(
                logits.flatten(0, 1), y.flatten(), reduction="none"
            ).view_as(y)
            valid = y != -100
            ce = loss.sum(1) / valid.sum(1)
            objective = ce[: cfg.batch].mean()
            if ix:
                old = logits[cfg.batch :]
                target = torch.stack(
                    [
                        F.pad(teacher[i], (0, 0, 0, old.size(1) - len(teacher[i])))
                        for i in ix
                    ]
                ).to(self.device)
                # Padding log probabilities are ignored before reducing.
                kl = F.kl_div(
                    old.log_softmax(-1), target, log_target=True, reduction="none"
                ).sum(-1)
                keep = valid[cfg.batch :]
                kl = ((kl * keep).sum(1) / keep.sum(1)).mean()
                old_ce = ce[cfg.batch :].mean()
                weight = 0 if cfg.strategy == "sft" else 0.4 * pressure
                mix = 1 if cfg.strategy == "replay" else 0.25
                objective = objective + weight * (mix * old_ce + (1 - mix) * kl)
            if len(groups[0]) == 2:
                views = logits[: cfg.batch]
                if cfg.strategy == "shuffled":
                    permutation = list(range(cfg.batch))
                    # Break true pairings within a common first answer token. Keep all individual labels.
                    for prefix in sorted({r[1][0] for r in new}):
                        cols = [
                            j for j in range(1, len(new), 2) if new[j][1][0] == prefix
                        ]
                        for offset in range(1, len(cols)):
                            perm = cols[offset:] + cols[:offset]
                            if all(
                                new[a - 1][1] != new[b][1] for a, b in zip(cols, perm)
                            ):
                                for a, b in zip(cols, perm):
                                    permutation[a] = b
                                break
                    self.work["swapped_pairs"] = self.work.get(
                        "swapped_pairs", 0
                    ) + sum(i != j for i, j in enumerate(permutation))
                    views = views[permutation]
                    new = [new[i] for i in permutation]
                term = contrast(views, divergence(new))
                objective = objective + (0.25 if paired else 0.0) * term
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                self.net.parameters(), 1.0, foreach=False
            )
            if not torch.isfinite(norm).item() or not torch.isfinite(objective).item():
                raise FloatingPointError("Invalid training step")
            if step == 1 and (
                not norm.item() or any(p.grad is None for p in self.net.parameters())
            ):
                raise RuntimeError("Disconnected decoder gradients")
            if guard is None:
                opt.step()
            else:
                guard.step()
            trace.append([float(objective.item()), float(norm.item())])
            if step % cfg.check_every == 0:
                pred = self._measure(gates)
                stats = {k: compare(v, pred[k], base[k]) for k, v in gates.items()}
                candidate = rank(stats, cfg.max_lost)
                history.append(
                    dict(
                        step=step, stats=stats, feasible=candidate[0], pressure=pressure
                    )
                )
                if candidate > best:
                    selected = step
                    chosen = self._snapshot()
                    best = candidate
                pressure = (
                    min(4.0, pressure * 1.5)
                    if not candidate[0]
                    else max(1.0, pressure * 0.8)
                )
        self._restore(chosen)
        if guard:
            # Check real cached generation again, including numerical differences from path scoring.
            protected_report = guard.report()
            baseline_paths = guard.before
            del guard
            protected_report["selected_check"] = {}
            offset = 0
            for name, rows in guards.items():
                protected_report["selected_check"][name] = compare(
                    rows,
                    self._decode(rows),
                    baseline_paths[offset : offset + len(rows)],
                )
                offset += len(rows)
        return dict(
            **({"preservation": protected_report} if preservation else {}),
            schema="origami.generation.v1",
            settings=asdict(cfg),
            parameters=self.count,
            device=self.device,
            baseline=baseline,
            steps=trace,
            trials=history,
            selected=selected,
            action="update" if selected else "preserve",
            work=self.work,
            seconds=perf_counter() - start,
            setup_seconds=self.setup,
        )

    def report(self):
        if self._report is None:
            raise RuntimeError("Fit a model first")
        return copy.deepcopy(self._report)

    def audit(self, tests, *, predictions=False):
        """Seal this trial. Compare fresh model generations with base responses on separate prompts."""
        if type(predictions) is not bool:
            raise ValueError("Use a boolean to opt in to raw predictions")
        if self._sealed or self.net is None or self._report is None:
            raise RuntimeError("Require an unaudited fit")
        sets = self._sets(tests, self._seen.copy())
        if set(sets) != set(self._report["baseline"]):
            raise ValueError("Audit every monitored skill using the same names")
        self._sealed = True
        start = perf_counter()
        final = self._measure(sets)
        state = self._snapshot()
        try:
            self._restore(self._base)
            base = self._measure(sets)
        finally:
            self._restore(state)
        scores = {k: compare(v, final[k], base[k]) for k, v in sets.items()}
        self._report["audit"] = copy.deepcopy(scores)
        self._report["audit_seconds"] = perf_counter() - start
        return (scores, base, final) if predictions else scores

    def save_report(self, path):
        obj = self.report()
        with Path(path).open("x", encoding="utf-8") as f:
            json.dump(obj, f, allow_nan=False, indent=2)

    def acceptance(self, *, min_accuracy=0.8, min_pair_accuracy=0.7):
        """Require improved target performance and no lost correct answers on any protected test."""
        if not self._report or "audit" not in self._report:
            raise RuntimeError("Audit before acceptance")
        if any(
            type(v) not in (float, int) or not 0 <= v <= 1
            for v in (min_accuracy, min_pair_accuracy)
        ):
            raise ValueError("Use fractional thresholds")
        scores = self._report["audit"]
        target = scores["target"]
        reasons = []
        for name, row in (
            self._report.get("preservation", {}).get("selected_check", {}).items()
        ):
            if row["lost"]:
                reasons.append("lost protected generation on " + name)
        if len(scores) == 1:
            reasons.append("no protected skills")
        if target["correct"] <= target["initial"]:
            reasons.append("no improvement")
        if target["correct"] / target["n"] < min_accuracy:
            reasons.append("target below floor")
        if target["pairs"] and target["both"] / target["pairs"] < min_pair_accuracy:
            reasons.append("pair accuracy below floor")
        for name, r in scores.items():
            if name == "target":
                continue
            if not r["initial"]:
                reasons.append("no correct baseline for " + name)
            if r["lost"]:
                reasons.append("lost correct answers on " + name)
        return dict(passed=not reasons, reasons=reasons)

    def save_verified(self, directory, *, min_accuracy=0.8, min_pair_accuracy=0.7):
        result = self.acceptance(
            min_accuracy=min_accuracy, min_pair_accuracy=min_pair_accuracy
        )
        if not result["passed"]:
            raise ValueError(", ".join(result["reasons"]))
        return self.save_pretrained(directory)

    def save_pretrained(self, directory):
        """Research export of the selected model. For an audit gate use save_verified instead."""
        if self.net is None or not self._report:
            raise RuntimeError("Fit before exporting")
        path = Path(directory)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            self.net.save_pretrained(tmp, safe_serialization=True)
            self.tok.save_pretrained(tmp)
            if path.exists() or path.is_symlink():
                raise FileExistsError(path)
            os.rename(tmp, path)
        return path
