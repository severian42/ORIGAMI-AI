"""Pair-preserving rehearsal. No access to validation or test examples."""

from collections import Counter, defaultdict
import math

from ..learning.generative import divergence


def check_inputs(cfg, lessons, questions, pair_ids):
    if cfg.rehearsal != "legacy":
        if not lessons or any(
            not isinstance(x, dict) or "pair" not in x for x in lessons
        ):
            raise ValueError("Rehearsal requires paired lessons")
    if pair_ids is not None:
        if (
            not isinstance(pair_ids, (list, tuple))
            or len(pair_ids) != len(questions)
            or any(
                not isinstance(x, str) or not x.strip() or len(x) > 100
                for x in pair_ids
            )
            or any(n != 2 for n in Counter(pair_ids).values())
        ):
            raise ValueError(
                "Supply one discovery pair ID per question, exactly twice per ID"
            )


def verified_pairs(archive, lessons, pair_ids):
    """Join only verified endpoints. Explicit groups take precedence over inference."""
    if pair_ids is not None:
        groups = defaultdict(list)
        for i in archive:
            groups[pair_ids[i]].append(i)
        candidates = [tuple(g) for g in groups.values() if len(g) == 2]
    else:
        # Infer only a single token replacement observed in a teaching pair.
        # Index by token and answer, not by the order of discovery questions.
        rules = defaultdict(set)
        for a, b in lessons:
            if len(a[0]) != len(b[0]):
                continue
            edits = [(u, v) for u, v in zip(a[0], b[0]) if u != v]
            if len(edits) == 1:
                u, v = edits[0]
                rules[u, a[2]].add((v, b[2]))
                rules[v, b[2]].add((u, a[2]))
        by_prompt = {tuple(r[0]): i for i, (r, _) in archive.items()}
        candidates = []
        for i, (r, _) in archive.items():
            q = list(r[0])
            for pos, token in enumerate(q):
                options = rules.get((token, r[2]), ())
                if len(options) != 1:
                    continue
                other, answer = next(iter(options))
                if rules.get((other, answer)) != {(token, r[2])}:
                    continue
                q[pos] = other
                j = by_prompt.get(tuple(q))
                q[pos] = token
                if j is not None and i < j and archive[j][0][2] == answer:
                    candidates.append((i, j))
    degree = Counter(i for edge in candidates for i in edge)
    result = []
    for i, j in candidates:
        if degree[i] != 1 or degree[j] != 1:
            continue
        a, b = archive[i][0], archive[j][0]
        if a[2] != b[2] and any(u != v for u, v in zip(a[1], b[1])):
            result.append((i, j))
    return result


class Rehearsal:
    """Round-local sampler. Keep protected-anchor draws independent of task draws."""

    def __init__(self, cfg, archive, lessons, pair_ids, rng):
        self.cfg = cfg
        self.archive = archive
        self.lessons = lessons
        self.rng = rng
        self.edges = verified_pairs(archive, lessons, pair_ids)
        self.uses = Counter()
        self.priority = {}
        self.pressure = 0.0
        self.credit = 0.0
        self.exposure = Counter()
        self.reduced = 0
        self.weak = 0
        self.observed = 0
        self.pair_ids = pair_ids

    def _select(self, keys, n):
        # Coverage first. Among equally exposed pairs rehearse weak forks earlier.
        return sorted(
            keys,
            key=lambda k: (self.uses[k], -self.priority.get(k, 0.5), self.rng.random()),
        )[:n]

    def draw(self):
        cfg = self.cfg
        slots = cfg.batch // 2
        limit = slots // 2
        if cfg.rehearsal == "uniform":
            n = min(limit, len(self.archive) // 2)
            ids = self.rng.sample(list(self.archive), 2 * n)
            picked = []
        else:
            limit = min(limit, len(self.edges))
            n = limit
            if cfg.rehearsal == "adaptive":
                # Reduce the share when the archive is thin or anchor drift is rising.
                self.credit += (
                    limit
                    * min(1.0, len(self.edges) / len(self.lessons))
                    / (1 + self.pressure)
                )
                n = min(limit, int(self.credit))
                self.credit -= n
                self.reduced += limit - n
            picked = self._select(range(len(self.edges)), n)
            ids = [i for k in picked for i in self.edges[k]]
        trusted = []
        while len(trusted) < slots - n:
            # Refill only after exhausting the whole lesson bank.
            keys = self._select(range(-len(self.lessons), 0), slots - n - len(trusted))
            trusted.extend(keys)
            self.uses.update(keys)
        self.uses.update(picked)
        self.exposure.update(ids)
        self.keys = trusted + picked
        task = [row for k in trusted for row in self.lessons[k]]
        task.extend(self.archive[i][0] for i in ids)
        # Uniform archive rows have no guaranteed counterfactual relationship.
        return task, len(self.keys)

    def observe(self, logits, rows, anchor_drift):
        if self.cfg.rehearsal != "adaptive":
            return
        import torch

        with torch.no_grad():
            i, j, u, v = torch.tensor(divergence(rows), device=logits.device).T
            a = logits[i, j, u] - logits[i, j, v]
            b = logits[i + 1, j, v] - logits[i + 1, j, u]
            # Minimum signed evidence at the fork = interaction minus absolute bias.
            need = torch.sigmoid(-torch.minimum(a, b)).tolist()
        self.feedback(need, anchor_drift)

    def feedback(self, need, anchor_drift):
        self.priority.update(zip(self.keys, need, strict=True))
        self.weak += sum(n >= 0.5 for n in need)
        self.observed += len(need)
        self.pressure = 0.75 * self.pressure + 0.25 * math.sqrt(max(0.0, anchor_drift))

    def report(self):
        counts = self.exposure
        n = sum(counts.values())
        return dict(
            pairing="declared" if self.pair_ids is not None else "inferred",
            eligible_pairs=len(self.edges),
            lesson_rows=self.cfg.steps * self.cfg.batch - n,
            archive_rows=n,
            retry_rows=sum(x for i, x in counts.items() if self.archive[i][1]),
            distinct_rows=len(counts),
            peak_reuse=max(counts.values(), default=0),
            returned_pairs=self.reduced,
            weak_pairs=self.weak,
            observed_pairs=self.observed,
        )
