"""Locked, live challenge. Supply local SQuAD dev JSON and NEXUS validation parquet files."""

import json, sys, random, shutil, time, re
from collections import Counter
from pathlib import Path
from itertools import combinations
from copy import deepcopy
import numpy as np
from fit_study import paths, locked
from origami.evolve.nexus import digest, _read, _atomic, _file
from origami.evolve.binding import BindingLearner, _flatten
from dispatch import events
from cases import families, protection

for example in ("nexus", "homeostasis"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / example))
from lessons import protect


def qa_pairs(file):
    # One paragraph per article. Require agreement on a short span from >=2 annotators.
    inp = json.loads(file.read_text())["data"]
    rng = random.Random(1307)
    rng.shuffle(inp)
    groups = []
    for article in inp:
        options = []
        for p in article["paragraphs"]:
            text = p["context"]
            if not 180 <= len(text) <= 640 or "<|" in text:
                continue
            eligible = []
            for q in p["qas"]:
                answers = [a["text"].strip() for a in q["answers"]]
                if (
                    len(answers) < 2
                    or len(set(answers)) != 1
                    or len(q["question"]) > 120
                    or not 1 <= len(answers[0]) <= 44
                    or answers[0] not in text
                ):
                    continue
                eligible.append((q["id"], q["question"], answers[0]))
            for l, r in combinations(eligible, 2):
                a, b = l[2].casefold(), r[2].casefold()
                if a in b or b in a or set(a.split()) & set(b.split()) or l[1] == r[1]:
                    continue
                if any(s in q[1].casefold() for s in (a, b) for q in (l, r)):
                    continue
                options.append((text, l, r))
        if not options:
            continue
        text, l, r = rng.choice(options)
        if rng.randrange(2):
            l, r = r, l
        rows = []
        for x, y in ((l, r), (r, l)):
            for q in (l, r):
                rows.append(
                    dict(
                        prompt=f"{text}\nA. {x[2]}\nB. {y[2]}\n{q[1]} Answer with the letter only.\nAnswer:",
                        answer="A" if q == x else "B",
                    )
                )
        groups.append(dict(article=article["title"], ids=[l[0], r[0]], rows=rows))
        if len(groups) == 40:
            break
    if not groups:
        raise ValueError("No SQuAD pairs")
    return groups


def panel(data, file):
    fresh = events("test", 56)
    familiar = deepcopy(fresh)
    for g in familiar:
        for row in g["rows"]:
            x = row["answer"]
            convert = lambda m: chr(ord("A") + ord(m.group(0)) - ord("S"))
            row["answer"] = re.sub(r"[S-Z]", convert, x)
            row["prompt"] = re.sub(r"\b[S-Z]\b", convert, row["prompt"])
    prior = []
    for tag, k in (("test", 24), ("hotel", 16)):
        for known in (True, False):
            for g in families(tag, k, familiar=known):
                prior.extend(g["views"]["anchor"] + g["views"]["roles"])
    return dict(
        fresh=fresh,
        familiar=familiar,
        prior=prior,
        qa=qa_pairs(file),
        protect=protect(data, test=True),
        replay=protection("audit", 24),
    )


def choices(n, rows):
    from mlx import core as mx

    answers = []
    scores = []
    positions = 0
    for start in range(0, len(rows), 12):
        subset = rows[start : start + 12]
        q = [n.encode(r["prompt"]) for r in subset]
        length = max(map(len, q))
        if length > 512:
            raise ValueError("Control overflow")
        ids = mx.array([s + [0] * (length - len(s)) for s in q])
        positions += ids.size
        h = n.m(ids)[mx.arange(len(q)), mx.array([len(s) - 1 for s in q])]
        z = np.asarray(n.m.embed_tokens.as_linear(h).astype(mx.float32))
        for r, logits in zip(subset, z, strict=True):
            opts = [n.encode(" " + x) for x in r["options"]]
            if not all(len(t) == 1 for t in opts):
                raise ValueError("Non-token choice")
            scores.append(logits[[v[0] for v in opts]].tolist())
            answers.append(r["options"][int(np.argmax(scores[-1]))])
    return dict(answers=answers, logits=scores, positions=positions)


def run(root, key, path, data, file):
    from origami.evolve.binding_mlx import mx
    from origami.evolve.homeostasis_mlx import Bank
    from origami.evolve.binding_mlx import diagnose

    start = time.monotonic()
    mx.set_cache_limit(640 * 1024**2)
    seal = locked(root)
    if seal != (root / "history.lock").read_text().strip():
        raise ValueError("Unsealed trajectories")
    out = root / "audit" / key
    out.mkdir(exist_ok=True, parents=True, mode=0o700)
    p = panel(data, file)
    qa = sum([g["rows"] for g in p["qa"]], [])
    mark = digest(p)
    entries = list(paths(root, key))
    raw = out / "panel.json"
    rec = dict(panel=p, lock=seal, squad=_file(file))
    if not raw.exists():
        _atomic(raw, rec)
    if _read(raw) != rec:
        raise ValueError("Unmatched panel")
    obj = None
    bank = None
    try:
        for name, cfg in [(key + "-base", entries[0][1])] + entries:
            if (
                (root / "STOP").exists()
                or time.monotonic() - start > 3600
                or shutil.disk_usage(out).free < 5 * 1024**3
                or mx.get_active_memory() > 26 * 1024**3
            ):
                raise TimeoutError("Paused")
            dest = out / (name + ".json")
            vec = out / (name + ".npy")
            if dest.exists():
                r = _read(dest)
                if (r["seal"], r["inputs"], r["vectors"]) != (seal, mark, _file(vec)):
                    raise ValueError("Mismatched audit")
                continue
            now = time.monotonic()
            if obj is None or cfg.seed != obj.config.seed:
                bank = None
                if obj:
                    obj.close()
                obj = BindingLearner(path, config=cfg)
                n = obj.n
                if n.profile != _read(root / "dev" / (key + ".json"))["base"]:
                    raise ValueError("Model changed")
            obj.config = cfg
            before = n.work.copy()
            if name != key + "-base":
                obj.load_candidate(root / name)
            state = n.fold.identifier()
            fresh = obj.audit(p["fresh"])
            fam = obj.audit(p["familiar"])

            def live(rows, tokens):
                answers = obj.generate([r["prompt"] for r in rows], tokens=tokens)
                return dict(
                    answers=answers,
                    hits=[a == r["answer"] for r, a in zip(rows, answers)],
                )

            ext = live(qa, 6)
            old = live(p["prior"], 12)
            guard = live(p["replay"], 12)
            protect_result = choices(n, p["protect"])
            if bank is None:
                bank = Bank(n, _flatten(p["fresh"]))
                _atomic(
                    out / f"tokens-{cfg.seed}.json",
                    dict(x=bank.x, y=bank.y, fork=bank.fork),
                )
            details, D = obj.intervene(p["fresh"])
            cached, alt = diagnose(n, bank, len(p["fresh"]), cfg.tap)
            prefill = dict(
                relative=float(
                    np.linalg.norm(alt - D) / max(1.0e-8, np.linalg.norm(D))
                ),
                changed=sum(
                    a != b
                    for x, y in zip(details, cached)
                    for a, b in zip(
                        x["runs"]["native"]["top"], y["runs"]["native"]["top"]
                    )
                ),
            )
            if not np.isfinite(D).all() or n.fold.identifier() != state:
                raise ArithmeticError("Changed state")
            np.save(vec, D, allow_pickle=False)
            rec = dict(
                seal=seal,
                inputs=mark,
                weights=state,
                fresh=fresh,
                familiar=fam,
                prior=old,
                qa=ext,
                guard=guard,
                controls=protect_result,
                details=details,
                prefill=prefill,
                vectors=_file(vec),
                seconds=time.monotonic() - now,
                work=dict(n.work - before),
                peak=mx.get_peak_memory(),
            )
            _atomic(dest, rec)
            print(
                name,
                "complete",
                fresh["complete"],
                fam["complete"],
                "rows",
                fresh["exact"],
                "external",
                sum(ext["hits"]),
                "s",
                round(rec["seconds"], 2),
                "elapsed",
                round(time.monotonic() - start, 2),
                flush=True,
            )
    finally:
        if obj:
            obj.close()


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        sys.argv[2],
        sys.argv[3],
        Path(sys.argv[4]),
        Path(sys.argv[5]),
    )
