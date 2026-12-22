"""Learn a second, explicit review decision from nearby unsupported requests."""

from collections import OrderedDict
import re
import zlib

import numpy as np

from .traces import unit


BINS = 4096


def lexical(text):
    """Stable signed hashing. Keep local order, including word transitions."""
    words = re.findall(r"\w+|[^\w\s]", text.casefold())
    x = np.zeros((2, BINS), dtype=np.float32)
    line = " " + " ".join(words) + " "
    for k, seq, sizes in ((0, line, (3, 4, 5)), (1, words, (1, 2))):
        for n in sizes:
            for i in range(len(seq) - n + 1):
                item = seq[i : i + n]
                if k:
                    item = " ".join(item)
                h = zlib.crc32(item.encode())
                x[k, h % BINS] += 1 if h & (1 << 31) else -1
    return unit(np.sign(x) * np.log1p(abs(x))).flatten()


def fit_boundary(positive, negative, calibration, budget):
    """Balanced kernel ridge with a cutoff fixed before any audit prompts."""
    x = np.vstack((positive, negative)).astype(np.float64)
    n = len(positive)
    m = len(negative)
    if not n or not m or not len(calibration):
        raise ValueError("Missing scope examples")
    y = np.repeat([1.0, -1.0], [n, m])
    # Each class has equal total weight even for unequal panel sizes.
    reg = 0.15 * np.repeat([n, m], [n, m]) * 2 / (n + m)
    w = x.T @ np.linalg.solve(x @ x.T + np.diag(reg), y)
    scores = np.sort(calibration @ w)[::-1]
    # Strict comparison and a small buffer for roundoff across devices.
    threshold = max(0.0, scores[int(budget * len(scores))] + 1e-5)
    if not np.isfinite(w).all() or not np.isfinite(threshold):
        raise FloatingPointError("Nonfinite scope calibration")
    return np.r_[w, threshold].astype(np.float32)


class Boundary:
    def _boundary_features(self, rows):
        import torch

        ids = [tuple(row[0]) for row in rows]
        # Cache scalar decisions only during a job. Never serialize prompts.
        results = []
        with torch.no_grad(), self._original():
            for i in range(0, len(ids), 8):
                group = ids[i : i + 8]
                width = max(map(len, group))
                tokens = torch.tensor(
                    [q + (0,) * (width - len(q)) for q in group], device=self.device
                )
                states = self.net.model(
                    input_ids=tokens, use_cache=False
                ).last_hidden_state.float()
                lengths = torch.tensor(list(map(len, group)), device=self.device)
                mask = (
                    torch.arange(width, device=self.device)[None, :] < lengths[:, None]
                )
                pool = (states * mask[:, :, None]).sum(1).cpu().numpy()
                last = (
                    states[torch.arange(len(group), device=self.device), lengths - 1]
                    .cpu()
                    .numpy()
                )
                lex = np.stack(
                    [
                        lexical(self.tok.decode(q, clean_up_tokenization_spaces=False))
                        for q in group
                    ]
                )
                results.append(np.hstack([unit(pool), unit(last), lex]) / 2)
                self.work["scope_positions"] += tokens.numel()
        return np.vstack(results)

    def _boundary_scores(self, rows):
        if not hasattr(self, "_score_cache"):
            self._score_cache = OrderedDict()
        cache = self._score_cache
        key = [tuple(r[0]) for r in rows]
        missing = [r for r, k in zip(rows, key) if k not in cache]
        if missing:
            vec = self.fold.boundary.numpy()
            s = self._boundary_features(missing) @ vec[:-1] - vec[-1]
            if not np.isfinite(s).all():
                raise FloatingPointError("Nonfinite scope score")
            cache.update((tuple(r[0]), float(v)) for r, v in zip(missing, s))
        scores = np.array([cache[k] for k in key])
        while len(cache) > 2048:
            cache.popitem(last=False)
        return scores

    def _negatives(self, prompts, seen, name, maximum=256):
        if not self.config.selective:
            if prompts is not None:
                raise ValueError("Unsupported panels require selective=True")
            return []
        if not isinstance(prompts, (list, tuple)) or not 1 <= len(prompts) <= maximum:
            raise ValueError(f"Supply 1 to {maximum} distinct {name} prompts")
        from ..learning.trainer import normalize

        if self._scaffold and any(
            isinstance(q, str) and normalize(q) in normalize(self._scaffold)
            for q in prompts
        ):
            raise ValueError("Unsupported prompt appears in scaffold")
        return self._prompts(prompts, seen)

    def _fit_boundary(self, positive, negative, calibration):
        import torch

        x = self._boundary_features(positive)
        y = self._boundary_features(negative)
        c = self._boundary_features(calibration)
        vec = fit_boundary(x, y, c, self.config.max_false_activation)
        self.fold.boundary.copy_(torch.from_numpy(vec))
        self._report["boundary"] = dict(
            positive=len(x),
            negative=len(y),
            calibration=len(c),
            threshold=float(vec[-1]),
            calibration_on=int((c @ vec[:-1] > vec[-1]).sum()),
        )

    def decide(self, prompts):
        """Selective serving. A refusal never returns the base model as a label."""
        if not self.config.selective:
            raise ValueError("Use selective=True and supply unsupported examples")
        self._require("mounted", "audited")
        if self._phase == "audited" and not self._report["accepted"]:
            raise RuntimeError("Audit blocked this branch")
        rows = self._prompts(prompts, None)
        active = self._switches(rows)
        selected = [row for row, flag in zip(rows, active) if flag]
        with self._force_on():
            answers = iter(self._decode(selected) if selected else [])
        result = []
        for flag in active:
            a = next(answers) if flag else None
            result.append(
                dict(
                    action="answer" if a else "review",
                    answer=a or None,
                    routed=bool(flag),
                    reason="outside"
                    if not flag
                    else "answered"
                    if a
                    else "no completion",
                )
            )
        return result
