"""Can a different frozen backbone supply an existing answer interface?"""

from time import perf_counter

import numpy as np

from ..bridge import fit_bridge
from .train import aligned, write, publish_or_compare
from .receiver import center
from .convergence import digest, TASKS
from .trial import locked, checked_cost, verify_run
from .panel import rows
from .readouts import PanelReceiver


def flat(x):
    return x.reshape(-1, x.shape[-1]).astype(float)


def aggregate(logits, k):
    return aligned(logits.reshape(-1, k, k)).mean(1)


def paired_map(x, z, n, head):
    """Tune and confirm on disjoint questions. No correctness labels enter."""
    total, k, _ = x.shape
    if z.shape[:2] != (total, k) or n < 2 or total - n < 4:
        raise ValueError("Incomplete paired interface")
    split = (
        ["fit"] * n
        + ["tune"] * ((total - n) // 2)
        + ["confirm"] * (total - n - (total - n) // 2)
    )
    return fit_bridge(
        flat(x),
        flat(z),
        split=[s for s in split for _ in range(k)],
        groups=[str(i) for i in range(total) for _ in range(k)],
        receiver=head.T,
    )


def direct_map(x, z, n, head):
    """Compact ridge only on teacher scores. Same tuning data and penalty grid."""
    k = x.shape[1]
    target = flat(z) @ head.T
    source = flat(x)
    i, j = n * k, (n + (len(x) - n) // 2) * k
    mx = source[:i].mean(0)
    my = target[:i].mean(0)
    u, s, v = np.linalg.svd(source[:i] - mx, full_matrices=False)
    projected = u.T @ (target[:i] - my)
    best = None
    for penalty in (0.001, 0.03, 1.0):
        coef = v.T @ ((s / (s * s + penalty * s[0] ** 2))[:, None] * projected)
        bias = my - mx @ coef
        err = source[i:j] @ coef + bias - target[i:j]
        loss = float(np.mean(err**2) + np.mean(center(err.reshape(-1, k, k), 1) ** 2))
        if best is None or loss < best[0]:
            best = loss, coef, bias
    return best[1:]


def compact(bridge, head):
    """Fuse the accepted linear map with the target head, dropping the target model."""
    if not bridge.accepted:
        return None
    coef = bridge._left @ (bridge._right @ head.T)
    return coef, bridge._native @ head.T - bridge._source @ coef


def transfer_one(x, z, n, source_head, target_head, test, seed):
    k = x.shape[1]
    head = center(target_head.astype(float), 0)
    rng = np.random.default_rng(seed)
    decoy = x.copy()
    # Derange complete training questions. Keep slot identities and order structure intact.
    order = rng.permutation(n)
    decoy[order] = x[np.roll(order, 1)]
    positive = paired_map(x, z, n, head)
    negative = paired_map(decoy, z, n, head)
    baseline = direct_map(x, z, n, head)
    raw = flat(test)
    source = aggregate(raw @ source_head.T, k)
    scores = {"native": source, "direct": aggregate(raw @ baseline[0] + baseline[1], k)}
    packed = None
    for name, bridge in [("bridge", positive), ("mispaired", negative)]:
        coefs = compact(bridge, head)
        if coefs is None:
            scores[name] = source
            continue
        a, b = coefs
        response = raw @ a + b
        if not np.allclose(
            bridge.transform(raw) @ head.T, response, atol=1.0e-7, rtol=1.0e-7
        ):
            raise ArithmeticError("Compact receiver changed the teacher projection")
        scores[name] = aggregate(response, k)
        if name == "bridge":
            packed = coefs
    info = {
        "accepted": bool(positive.accepted),
        "mispaired_accepted": bool(negative.accepted),
        "method": positive.method,
        "parameters": sum(v.size for v in packed) if packed else 0,
        "pairing": positive.report["pairing"],
        "confirmation": positive.report["confirm"],
    }
    return {name: zs.argmax(1) for name, zs in scores.items()}, info, packed


def run_transfer(inputs, output):
    """Fit on stored anchor states. Rejected maps preserve source decisions."""
    root, out, conf, _ = verify_run(inputs, output)
    locked(out)
    for arm in ("joint", "frozen", "small"):
        checked_cost(out, arm)
    if (out / "transfer.json").exists():
        raise FileExistsError("Transfer scored already")
    start = perf_counter()
    info, predictions = replay_maps(out, conf, save=True)
    # No teacher validation states or validation labels above this line.
    publish_or_compare(out / "transfer-predictions.json", predictions)
    with np.load(out / "observations" / "joint.npz", allow_pickle=False) as target:
        for t in TASKS:
            gold = np.array([r["label"] for r in rows(root, t, True)])
            w = PanelReceiver.load(out / "readouts" / "joint" / (t + ".npz")).head
            y = aggregate(flat(target[t]) @ w.T, len(w)).argmax(1)
            for arm in info:
                details = info[arm][t]
                details.update(
                    n=len(y),
                    teacher_correct=int((y == gold).sum()),
                    scores={
                        key: dict(
                            agree=int((y == v).sum()), correct=int((gold == v).sum())
                        )
                        for key, v in predictions[arm][t].items()
                    },
                )
    report = dict(
        methods=info,
        seconds=perf_counter() - start,
        lock=digest(out / "decisions.json"),
        predictions=digest(out / "transfer-predictions.json"),
    )
    write(out / "transfer.json", report)
    return report


def replay_maps(out, conf, *, arms=("small", "frozen"), tasks=TASKS, save=False):
    """Refit score-space gates and negative controls from locked anchors. No labels."""
    folder = out / "bridges"
    if save:
        folder.mkdir(exist_ok=True)
    info = {}
    predictions = {}
    for arm in arms:
        if save:
            print("Transfer", arm, flush=True)
        info[arm] = {}
        predictions[arm] = {}
        local = out / "readouts" / arm
        teacher = out / "readouts" / "joint"
        with (
            np.load(local / "anchors.npz", allow_pickle=False) as source,
            np.load(teacher / "anchors.npz", allow_pickle=False) as native,
            np.load(out / "observations" / (arm + ".npz"), allow_pickle=False) as test,
        ):
            for t in tasks:

                def combine(z):
                    return np.concatenate([z["fit_" + t], z["dev_" + t]])

                x, z = combine(source), combine(native)
                sw = PanelReceiver.load(local / (t + ".npz")).head
                tw = PanelReceiver.load(teacher / (t + ".npz")).head
                pred, report, compact_pair = transfer_one(
                    x, z, len(source["fit_" + t]), sw, tw, test[t], conf["seed"]
                )
                if compact_pair is not None:
                    a, b = compact_pair
                    file = folder / (arm + "-" + t + ".npz")
                    if file.exists() or not save:
                        with np.load(file, allow_pickle=False) as prior:
                            if not all(
                                prior[k].shape == v.shape
                                and np.allclose(prior[k], v, rtol=1e-10, atol=1e-12)
                                for k, v in dict(coef=a, bias=b, head=sw).items()
                            ):
                                raise ValueError("Conflicting bridge coefficients")
                    else:
                        import tempfile, os

                        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
                            tmp = f.name
                            np.savez(f, coef=a, bias=b, head=sw)
                        try:
                            os.link(tmp, file)
                        finally:
                            os.unlink(tmp)
                    report["sha256"] = digest(folder / (arm + "-" + t + ".npz"))
                predictions[arm][t] = {k: v.tolist() for k, v in pred.items()}
                info[arm][t] = report
    return info, predictions


def verify_maps(out, info, predictions, *, arms=("small", "frozen"), tasks=TASKS):
    from .convergence import read_json
    from .validation import same

    for arm in arms:
        checked_cost(out, arm)
    gates, expected = replay_maps(
        out, read_json(out / "panel.json"), arms=arms, tasks=tasks
    )
    for arm in arms:
        for t in tasks:
            row = info[arm][t]
            saved = {
                k: v
                for k, v in row.items()
                if k not in ("n", "teacher_correct", "scores")
            }
            same(saved, gates[arm][t], "transfer gate " + arm + "/" + t)
            same(
                predictions[arm][t],
                expected[arm][t],
                "transfer decisions " + arm + "/" + t,
            )
