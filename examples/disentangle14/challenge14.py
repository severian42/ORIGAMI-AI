"""Full-vocabulary free role and ordinal generation plus a separately metered QA stress test."""

from __future__ import annotations
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import json, random, sys, time, shutil
import numpy as np
from fit import seal, design
from records import panel, rehearsal
from origami.evolve.disentangle import OrderLearner, order_event
from origami.evolve.nexus import digest, _file, _read, _atomic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nexus"))
from lessons import protect


def articles(path, count=32):
    data = json.loads(path.read_bytes())["data"]
    rng = random.Random(5827)
    rng.shuffle(data)
    events = []
    seen = set()
    for doc in data:
        if doc["title"] in seen:
            continue
        candidates = []
        for para in doc["paragraphs"]:
            text = para["context"]
            if not 180 <= len(text) <= 540 or "<|" in text:
                continue
            opts = []
            for item in para["qas"]:
                q = item["question"].strip()
                answers = {a["text"].strip() for a in item["answers"]}
                if (
                    len(answers) != 1
                    or not 12 < len(q) <= 100
                    or item.get("is_impossible")
                ):
                    continue
                answer = next(iter(answers))
                if (
                    not 2 <= len(answer) <= 40
                    or any(x in answer for x in "\n{}")
                    or answer not in text
                ):
                    continue
                opts.append((item["id"], q, answer))
            for left, right in combinations(opts, 2):
                a, b = left[2].casefold(), right[2].casefold()
                if (
                    a in b
                    or b in a
                    or left[1].casefold() == right[1].casefold()
                    or set(a.split()) & set(b.split())
                ):
                    continue
                if any(v in q[1].casefold() for q in (left, right) for v in (a, b)):
                    continue
                candidates.append((text, left, right))
        if not candidates:
            continue
        text, l, r = rng.choice(candidates)
        if rng.randrange(2):
            l, r = r, l
        item = order_event(
            f"article-{len(events)}",
            ("A", "B"),
            ("{name}. " + l[2], "{name}. " + r[2]),
            (l[1], r[1]),
            prefix=text + "\n",
            suffix=" Reply with just the letter.\nAnswer:",
        )
        events.append(dict(article=doc["title"], ids=[l[0], r[0]], rows=item["role"]))
        seen.add(doc["title"])
        if len(events) == count:
            break
    if len(events) < 2:
        raise ValueError("Insufficient articles")
    return events


class Prefix:
    """Exact, prompt-only frozen prefix at fixed batch shapes, checked against uncached calls."""

    def __init__(self, n, rows):
        import mlx.core as mx

        self.rows = rows
        self.blocks = []
        groups = defaultdict(list)
        self.length = 0
        self.identity = (n.profile, n.cut)
        self.x = []
        self.options = []
        for i, r in enumerate(rows):
            ids = n.encode(r["prompt"])
            if not 0 < len(ids) <= 512:
                raise ValueError("Out of bounds prompt")
            self.length += len(ids)
            groups[len(ids)].append((i, ids))
            self.x.append(ids)
            opts = [n.encode(" " + x) for x in r.get("options", ["A", "B"])]
            if any(len(o) != 1 for o in opts):
                raise ValueError("Require single-token choices")
            self.options.append([o[0] for o in opts])
        if self.length > 100000:
            raise ValueError("Reduce the QA panel")
        for group in groups.values():
            for i in range(0, len(group), 16):
                b = group[i : i + 16]
                idx = [k for k, _ in b]
                ids = mx.array([q for _, q in b])
                h = n.prefix(ids)
                mx.eval(h)
                self.blocks.append((idx, ids, h))

    def score(self, n, check=False):
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask

        if (n.profile, n.cut) != self.identity:
            raise ValueError("Changed prefix")
        predictions = [None] * len(self.rows)
        for idx, ids, h in self.blocks:
            mask = create_attention_mask(h)
            for layer in n.m.layers[n.cut :]:
                h = layer(h, mask)
            z = n.m.embed_tokens.as_linear(n.m.norm(h)[:, -1]).astype(mx.float32)
            if check:
                ref = n.m.embed_tokens.as_linear(n.m(ids)[:, -1]).astype(mx.float32)
                if not mx.all(ref == z).item():
                    raise ArithmeticError("Prefix equality")
                n.work["qa_checks"] += ids.size
            n.work["qa_suffix"] += ids.size
            if not mx.isfinite(z).all().item():
                raise ArithmeticError("Invalid output")
            z = np.asarray(z)
            for i, logits in zip(idx, z, strict=True):
                r = self.rows[i]
                labels = r.get("options", ["A", "B"])
                opts = self.options[i]
                scores = logits[opts]
                y = r["answer"]
                pred = int(logits.argmax())
                predictions[i] = dict(
                    top=pred,
                    scores=scores.tolist(),
                    forced=labels[int(scores.argmax())],
                    tie=bool((scores == scores.max()).sum() > 1),
                    correct=pred == opts[labels.index(y)],
                )
        return predictions


def audit(root, key, model, parquet, squad):
    import mlx.core as mx

    mx.set_cache_limit(640 * 1024**2)
    start = time.monotonic()
    history = seal(root)
    if history != (root / "history.lock").read_text().strip():
        raise ValueError("Incomplete training")
    inputs = dict(
        primary=panel("test", 28, paraphrase=True),
        literal=panel("test", 28),
        articles=articles(squad),
        guards=protect(parquet, test=True),
        copy=rehearsal(70, 24),
    )
    mark = digest(inputs)
    out = root / "audit" / key
    out.mkdir(mode=0o700, exist_ok=True, parents=True)
    rowset = sum((x["rows"] for x in inputs["articles"]), []) + inputs["guards"]
    panel_file = out / "panel.json"
    raw = dict(history=history, inputs=inputs, squad=_file(squad))
    if not panel_file.exists():
        _atomic(panel_file, raw)
    if _read(panel_file) != raw:
        raise ValueError("Changed panels")
    entries = list(design(key, False))
    obj = bank = None
    try:
        for name, cfg in [(key + "-base", entries[0][1])] + entries:
            if (
                (root / "STOP").exists()
                or time.monotonic() - start > 3600
                or mx.get_active_memory() > 26 * 1024**3
                or shutil.disk_usage(root).free < 5 * 1024**3
            ):
                raise TimeoutError("Paused")
            result = out / (name + ".json")
            vec = out / (name + ".npy")
            if result.exists():
                prev = _read(result)
                if (
                    prev["inputs"] != mark
                    or prev["history"] != history
                    or prev["axes"] != _file(vec)
                ):
                    raise ValueError("Mismatched audit")
                continue
            now = time.monotonic()
            if obj is None or obj.engine.config.seed != cfg.seed:
                if obj:
                    obj.close()
                obj = OrderLearner(model, seed=cfg.seed)
                n = obj.engine.n
                if (
                    n.profile
                    != _read(root / entries[0][0] / "run.json")["spec"]["base"]
                ):
                    raise ValueError("Model changed")
            obj.engine.config = cfg
            if name != key + "-base":
                obj.load_candidate(root / name)
            stamp = n.fold.identifier()
            work = n.work.copy()
            first = bank is None
            if first:
                bank = Prefix(n, rowset)
                tokens = dict(
                    questions=bank.x,
                    options=bank.options,
                    primary=[
                        n.encode(r["prompt"])
                        for g in inputs["primary"]
                        for task in ("role", "order")
                        for r in g[task]
                    ],
                )
                _atomic(out / "tokens.json", tokens)
            qa = bank.score(n, check=first or name.endswith("-selective"))
            predictions = {k: obj.audit(inputs[k]) for k in ("primary", "literal")}
            guards = obj.generate([row["prompt"] for row in inputs["copy"]], tokens=12)
            t = time.monotonic()
            details, D = obj.intervene(inputs["primary"])
            if n.fold.identifier() != stamp or not np.isfinite(D).all():
                raise ArithmeticError("Invalid replay")
            np.save(vec, D, allow_pickle=False)
            record = dict(
                inputs=mark,
                history=history,
                weights=stamp,
                predictions=predictions,
                qa=qa,
                copy=guards,
                details=details,
                axes=_file(vec),
                work=dict(n.work - work),
                seconds=time.monotonic() - now,
                replay_seconds=time.monotonic() - t,
                peak=mx.get_peak_memory(),
            )
            _atomic(result, record)
            v = predictions["primary"]["profile"]
            print(
                name,
                "complete, flips, role, order, joint",
                *[v[k] for k in ("complete", "flips", "role", "order", "joint")],
                round(record["seconds"], 1),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    finally:
        if obj:
            obj.close()


if __name__ == "__main__":
    audit(
        Path(sys.argv[1]),
        sys.argv[2],
        sys.argv[3],
        Path(sys.argv[4]),
        Path(sys.argv[5]),
    )
