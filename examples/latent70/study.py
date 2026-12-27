"""No class IDs, option indices or joint outcomes enter either learner or live route."""

import json, sys
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from origami import LatentComposer
from origami.evolve.latent70 import fit_axes, _packed
from origami.evolve.attention70 import features
from origami.evolve.engram_memory import unit

FIELDS = ("bank", "clinc")
ARMS = (
    "linked",
    "pca",
    "shuffled",
    "prototype",
    "no_bank",
    "no_clinc",
    "blank",
    "rotate",
    "mismatch",
    "bit",
    "plain",
)
SETS = (
    (" Alice", " Bob", " Tom", " Lucy"),
    (" Anna", " Jim", " Ben", " Jack"),
    (" Mark", " Peter", " Lisa", " Bob"),
)


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False)


def train(m, root, folder):
    teach = json.loads((root / "teach.json").read_text())
    seen = set()
    out = {}
    learners = {}
    for field in FIELDS:
        pairs = teach[field]
        roster = json.loads((root / "verify.json").read_text())[field]
        t = clock()
        rows = [text for pair in pairs for text in pair]
        ids = m._inputs(rows, seen)
        # Match the public verification contract without paying for repeated encodings.
        assert len(pairs) == 224 and all(
            roster[a] == roster[b] and a != b for a, b in pairs
        )
        x = features(m._n, ids)
        extraction = clock() - t
        info = dict(
            encoding=extraction,
            positions=sum(
                max(map(len, ids[i : i + 16])) * len(ids[i : i + 16])
                for i in range(0, len(ids), 16)
            ),
            fits={},
        )
        variants = {}
        for method in ("linked", "shuffled", "pca"):
            start = clock()
            data = x
            if method == "shuffled":
                data = x.copy()
                data[1::2] = np.roll(x[1::2], 17, axis=0)
            skill, spectrum = fit_axes(
                data, m._rank, m._ridge, "pca" if method == "pca" else "linked"
            )
            info["fits"][method] = dict(seconds=clock() - start, spectrum=spectrum)
            variants[method] = skill
        # Store the same map format as fit(). Independent replay checks public fit/load.
        m._skills[field] = variants["linked"]
        info["digest"] = m.save_skill(field, folder / (field + ".safetensors"))
        learners[field] = variants, x
        out[field] = info
    return out, learners, seen


def encode(m, records, learners, seen):
    all_vectors = {}
    costs = {}
    for field in FIELDS:
        methods, train_x = learners[field]
        rows = [
            text
            for record in records[field]
            for key in ("ref", "query")
            for text in record[key]
        ]
        t = clock()
        ids = m._inputs(rows, seen)
        x = features(m._n, ids)
        timer = dict(
            encoding=clock() - t,
            positions=sum(
                max(map(len, ids[i : i + 16])) * len(ids[i : i + 16])
                for i in range(0, len(ids), 16)
            ),
        )
        views = {}
        for method in ("linked", "pca", "shuffled", "prototype", "bit", "full"):
            t = clock()
            if method == "prototype":
                ref = methods["linked"].project(train_x)
                z = ref[(views["linked"] @ ref.T).argmax(1)]
            elif method == "bit":
                z = np.zeros_like(views["linked"])
                z[:, 0] = np.where(views["linked"][:, -1] >= 0, 1, -1)
            elif method == "full":
                z = unit(x - methods["linked"].center)
            else:
                z = methods[method].project(x)
            views[method] = z
            timer[method] = clock() - t
        costs[field] = timer
        all_vectors[field] = {
            k: v.reshape(-1, 2, 2, 8, v.shape[-1]) for k, v in views.items()
        }
    return all_vectors, costs


def layouts(groups, seed):
    rng = np.random.default_rng(seed)
    table = []
    for _ in range(groups):
        rows = []
        for j in range(8):
            order = rng.permutation(4)
            # A derangement gives the identical candidate contents different output names.
            rotated = np.roll(order, 1)
            rows.append([order.tolist(), rotated.tolist()])
        table.append(rows)
    return np.asarray(table)


def batch(z, order, field):
    # Four query crossings x two name assignments. Each side is encoded in isolation.
    groups = len(order)
    v = z.shape[-1]
    pairs = np.array([0, 0, 1, 1]) if field == "bank" else np.array([0, 1, 0, 1])
    candidates = z[:, :, 0].transpose(0, 2, 1, 3)
    requests = z[:, :, 1].transpose(0, 2, 1, 3)
    q = np.broadcast_to(requests[:, :, None, pairs, :], (groups, 8, 2, 4, v))
    idx = pairs[order]
    block = candidates[
        np.arange(groups)[:, None, None, None], np.arange(8)[None, :, None, None], idx
    ]
    k = np.broadcast_to(block[:, :, :, None, :, :], (groups, 8, 2, 4, 4, v))
    return q.reshape(-1, v), k.reshape(-1, 4, v)


def plan(vectors, order, method):
    return [batch(vectors[field][method], order, field) for field in FIELDS]


def conventional(parts):
    # Same signals. No transformer routing. No hidden labels or class IDs.
    scores = sum(np.einsum("ij,ikj->ik", q, k) for q, k in parts)
    return scores.argmax(axis=1).tolist()


def compare(m, vectors, order, out, dev, seed):
    g = len(order)
    programs = {}
    for method in ("linked", "pca", "shuffled", "prototype", "full"):
        t = clock()
        programs[method] = dict(
            predictions=conventional(plan(vectors, order, method)), seconds=clock() - t
        )
    arms = {}
    h0 = None
    variants = list(ARMS)
    offset = seed % len(variants)
    for arm in variants[offset:] + variants[:offset]:
        t = clock()
        parts = plan(
            vectors,
            order,
            arm if arm in ("pca", "shuffled", "prototype", "bit") else "linked",
        )
        q = _packed([v[0] for v in parts], m._r.width)
        k = _packed([v[1] for v in parts], m._r.width)
        if arm in ("no_bank", "no_clinc"):
            start = 0 if arm == "no_bank" else m._rank
            q[:, start : start + m._rank] = 0
            k[:, :, start : start + m._rank] = 0
        if arm in ("rotate", "mismatch"):
            # Common rotation preserves the ideal score matrix. One-sided rotation destroys it.
            u = np.random.default_rng(7003).permutation(q.shape[1])
            q = q[:, u]
            if arm == "rotate":
                k = k[:, :, u]
        if arm == "blank":
            q *= 0
            k *= 0
        traces = []
        states = []
        for j in range(0, len(q), 32):
            names = (
                (" James", " Paul", " Emma", " Jane")
                if dev
                else SETS[(j // 64) % len(SETS)]
            )
            rec, h = m._r.read(
                names, q[j : j + 32], k[j : j + 32], () if arm == "plain" else m._sites
            )
            traces.append(dict(names=names, **rec))
            if arm == "linked":
                states.append(h)
        elapsed = clock() - t
        arms[arm] = dict(seconds=elapsed, batches=traces)
        if states:
            h0 = np.vstack(states)
    np.savez_compressed(out, final=h0, **{f: vectors[f]["linked"] for f in FIELDS})
    return dict(order=order.tolist(), native=arms, reference=programs)


def prompt_control(m, records, order, dev):
    """One unmodified decoder pass with all real messages and all alternatives visible."""
    import mlx.core as mx
    from origami.evolve.consolidation_backend import matrix

    n = m._n
    if n.backend != "mlx":
        raise ValueError("Comparison runner needs MLX")
    t = clock()
    batches = []
    for group in range(len(order)):
        names = (
            (" James", " Paul", " Emma", " Jane") if dev else SETS[group % len(SETS)]
        )
        name_ids = mx.array(
            [n.tok.encode(v, add_special_tokens=False)[0] for v in names]
        )
        rows = []
        for j in range(8):

            def describe(i, source):
                return " | ".join(
                    records[f][group * 2 + c][source][j]
                    for f, c in zip(FIELDS, divmod(i, 2))
                )

            for layout in order[group, j]:
                keys = "".join(
                    "Name:" + name + "\nTasks: " + describe(idx, "ref") + "\n"
                    for idx, name in zip(layout, names)
                )
                for i in range(4):
                    prompt = (
                        "Choose the person matching both requests. Answer with the name only.\n"
                        + keys
                        + "Requests: "
                        + describe(i, "query")
                        + "\nName:"
                    )
                    rows.append(n.tok.encode(prompt, add_special_tokens=False))
        for off in range(0, len(rows), 8):
            chunk = rows[off : off + 8]
            a = matrix(chunk)
            if a.shape[1] > 1024:
                raise ValueError("Full prompt too long")
            with n._original():
                state = n.net.model(mx.array(a))[
                    mx.arange(len(chunk)), mx.array([len(row) - 1 for row in chunk])
                ]
                head = getattr(n.net, "lm_head", None)
                logits = (
                    head(state)
                    if head is not None
                    else n.net.model.embed_tokens.as_linear(state)
                ).astype(mx.float32)
                pred = mx.argmax(logits, axis=-1).tolist()
                labels = mx.argmax(logits[:, name_ids], axis=-1).tolist()
            batches.append(
                dict(
                    positions=a.size,
                    names=names,
                    best=labels,
                    answers=[n.tok.decode([v]) for v in pred],
                )
            )
    return dict(batches=batches, seconds=clock() - t)


def run(path, tag, phase, folder, root, backend):
    out = folder / tag
    out.mkdir()
    t = clock()
    with LatentComposer(path, backend=backend) as m:
        load = clock() - t
        t = clock()
        calibration = m.calibrate()
        cal_time = clock() - t
        if not m._sites:
            raise RuntimeError("Calibration abstained")
        train_log, learners, seen = train(m, root, out)
        save(
            out / "fit.json",
            dict(
                load=load,
                calibrate=cal_time,
                selection=calibration,
                training=train_log,
                rank=m._rank,
                ridge=m._ridge,
            ),
        )
        print(tag, "sites", m._sites, flush=True)
        # No evaluation data is loaded before both fittings and calibration have finished.
        data = json.loads((root / (phase + ".json")).read_text())
        for index, stratum in enumerate(("new_pair", "new_intent")):
            records = {f: data[f][stratum] for f in FIELDS}
            vectors, timers = encode(m, records, learners, seen)
            seed = 7021 + index
            order = layouts(len(records["bank"]) // 2, seed)
            result = compare(
                m, vectors, order, out / (stratum + ".npz"), phase == "dev", seed
            )
            result["prompt"] = prompt_control(m, records, order, phase == "dev")
            save(out / (stratum + ".json"), dict(costs=timers, **result))
            print(tag, stratum, "completed", len(order) * 64, flush=True)


if __name__ == "__main__":
    _, phase, folder, output, qwen, smol, *extra = sys.argv
    if extra:
        raise ValueError("Measured study requires MLX")
    if not __debug__ or phase not in ("dev", "test"):
        raise ValueError("Use dev or test with assertions enabled")
    import mlx.core as mx

    # Keep varied full-prompt lengths from growing the process cache.
    mx.set_cache_limit(256 * 1024**2)
    dest = Path(output)
    dest.mkdir()
    for name, model in [("qwen", qwen), ("smol", smol)]:
        run(model, name, phase, dest, Path(folder), extra[0] if extra else "mlx")
