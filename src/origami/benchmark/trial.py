"""Lock receivers before any labels are read. Keep all measured work with each run."""

import gc
from pathlib import Path
from time import perf_counter

import numpy as np

from .convergence import (
    TASKS,
    ARMS,
    PINS,
    prepare_panel,
    partition,
    dataset,
    read_json,
    write,
    work,
    network,
    digest,
    limited_mlx,
    capture,
)
from .panel import rows, keys, PRIMARY, MODELS
from .readouts import PanelReceiver, fit_receiver
from .evaluate import metrics
from .train import publish_or_compare


def verify_run(inputs, output):
    root = prepare_panel(inputs)
    out = Path(output)
    conf = read_json(out / "panel.json")
    manifest = read_json(out / "trained.json")
    if (
        conf["inputs"] != PINS
        or digest(out / "panel.json") != manifest["config"]
        or partition(root, conf["seed"], conf["smoke"]) != conf["partition"]
    ):
        raise ValueError("Inputs or training split changed")
    verify_history(out)
    return root, out, conf, manifest


def verify_history(out):
    """Check provenance even when the source dataset is unavailable."""
    manifest = read_json(out / "trained.json")
    if digest(out / "panel.json") != manifest["config"]:
        raise ValueError("Training configuration changed")
    for a in ARMS:
        if digest(out / a / "work.json") != manifest["logs"][a]:
            raise ValueError("Training log changed")
    return manifest


def location(root, out, arm):
    if arm in ("small", "frozen"):
        return root / ("model" if arm == "frozen" else "small")
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    path = out / arm
    if digest(path / "model.safetensors") != read_json(path / "work.json")["weights"]:
        raise ValueError("Checkpoint changed")
    for p in ("config.json", "tokenizer.json"):
        if digest(path / p) != PINS["model/" + p]:
            raise ValueError("Checkpoint interface changed")
    return path


def select_rival(scores, t, *, simple=False):
    attr = "simple" if simple else "policy"
    options = [[arm, scores[arm][t][attr]] for arm in ("ce", "consistency")]
    return max(options, key=lambda pair: scores[pair[0]][t]["dev"][pair[1]])


def compile_panel(inputs, output):
    """Fit receivers on the training fold. Freeze all policies before evaluation."""
    root, out, conf, info = verify_run(inputs, output)
    if not (conf["smoke"] or info["converged"]):
        raise ValueError("At least one arm hit its safety cap. Report as unconverged.")
    return limited_mlx(_compile)(root, out, conf, backend=conf["backend"])


def _compile(root, out, conf, *, backend):
    start = perf_counter()
    lock = out / "decisions.json"
    if lock.exists():
        raise FileExistsError("Decisions already frozen")
    panels = {key: dataset(root, conf["partition"], key) for key in ("fit", "dev")}
    scores = {}
    costs = {}
    hashes = {}
    for arm in MODELS:
        t0 = perf_counter()
        folder = out / "readouts" / arm
        folder.mkdir(parents=True, exist_ok=True)
        record = folder / "fitted.json"
        if record.exists():
            saved = read_json(record)
            if saved["training"] != digest(out / "trained.json"):
                raise ValueError("Stale compiled model")
            scores[arm] = saved["scores"]
            costs[arm] = saved["cost"]
            hashes[arm] = saved["hashes"]
            continue
        print("Compiling", arm, flush=True)
        net = network(location(root, out, arm), arm, conf, panels["fit"]["cb"][1])
        cost = work()
        cost["setup"] = perf_counter() - t0
        fit, dev = (
            capture(net, panels[key], cost, conf["budget"]) for key in ("fit", "dev")
        )
        del net
        gc.collect()
        cost["states_seconds"] = perf_counter() - t0
        data = {}
        saved = {}
        for task in TASKS:
            if not np.array_equal(fit[task][1], dev[task][1]):
                raise ArithmeticError("Inconsistent output rows")
            x, w = fit[task]
            d = dev[task][0]
            rx, details = fit_receiver(
                x, panels["fit"][task][2], d, panels["dev"][task][2], w, conf["seed"]
            )
            # All fit artifacts are rebuildable until the arm manifest is written.
            pending = folder / (task + ".next")
            with pending.open("wb") as f:
                np.savez(f, **vars(rx))
            pending.replace(folder / (task + ".npz"))
            saved[task + ".npz"] = digest(folder / (task + ".npz"))
            data[task] = details
        np.savez(
            folder / "anchors.npz",
            **{
                f"{s}_{t}": zs[t][0]
                for s, zs in (("fit", fit), ("dev", dev))
                for t in TASKS
            },
        )
        saved["anchors.npz"] = digest(folder / "anchors.npz")
        cost["seconds"] = perf_counter() - t0
        write(
            record,
            dict(
                training=digest(out / "trained.json"),
                scores=data,
                cost=cost,
                hashes=saved,
            ),
        )
        scores[arm], costs[arm], hashes[arm] = data, cost, saved
    decision = dict(
        scores=scores,
        hashes=hashes,
        costs=costs,
        conventional={t: select_rival(scores, t) for t in TASKS},
        simple={t: select_rival(scores, t, simple=True) for t in TASKS},
        trained=digest(out / "trained.json"),
        wall_seconds=perf_counter() - start,
    )
    write(lock, decision)
    return decision


def check_receiver(path, selection):
    """A valid digest is insufficient if the plan describes another policy."""
    rx = PanelReceiver.load(path)
    if rx.policy != selection["policy"]:
        raise ValueError(
            "Policy mismatch between compiled receiver and frozen selection"
        )
    for value, field in ((rx.mix, "weights"), (rx.simple_mix, "simple_weights")):
        if not np.array_equal(value, selection[field]) or not np.isfinite(value).all():
            raise ValueError(
                "Blend mismatch between compiled receiver and frozen selection"
            )


def locked(out):
    verify_history(out)
    decisions = read_json(out / "decisions.json")
    if digest(out / "trained.json") != decisions["trained"]:
        raise ValueError("Training manifest changed")
    from .validation import require_keys, check_selection

    check_selection(decisions["scores"], decisions["conventional"], decisions["simple"])

    require_keys(decisions["hashes"], MODELS, "receiver arms")
    for arm in MODELS:
        require_keys(
            decisions["hashes"][arm],
            ["anchors.npz"] + [t + ".npz" for t in TASKS],
            "receiver files",
        )
        for name, sha in decisions["hashes"][arm].items():
            if digest(out / "readouts" / arm / name) != sha:
                raise ValueError("Compiled receiver changed")
        for task in TASKS:
            check_receiver(
                out / "readouts" / arm / (task + ".npz"), decisions["scores"][arm][task]
            )
    return decisions


def hidden_panel(inputs, output):
    """Run all checkpoints on every validation prompt. Never request validation labels."""
    root, out, conf, info = verify_run(inputs, output)
    locked(out)
    if not info["converged"] or conf["smoke"]:
        raise ValueError("Validation requires a converged full run")
    return limited_mlx(_observe)(root, out, conf, backend=conf["backend"])


def _observe(root, out, conf, *, backend):
    panels = dataset(root, conf["partition"], "validation")
    folder = out / "observations"
    folder.mkdir(exist_ok=True)
    costs = {}
    for arm in MODELS:
        path = folder / (arm + ".npz")
        record = path.with_suffix(".json")
        if record.exists():
            costs[arm] = checked_cost(out, arm)
            continue
        print("Blind validation", arm, flush=True)
        start = perf_counter()
        net = network(location(root, out, arm), arm, conf, panels["cb"][1])
        cost = work()
        cost["setup"] = perf_counter() - start
        states = capture(net, panels, cost, conf["budget"])
        del net
        gc.collect()
        for t in TASKS:
            rx = PanelReceiver.load(out / "readouts" / arm / (t + ".npz"))
            if not np.array_equal(rx.head, states[t][1]):
                raise ValueError("Wrong receiver")
        np.savez(path, **{t: states[t][0] for t in TASKS})
        cost.update(
            states=digest(path),
            lock=digest(out / "decisions.json"),
            seconds=perf_counter() - start,
        )
        write(record, cost)
        costs[arm] = cost
    return costs


def checked_cost(out, arm):
    path = out / "observations" / (arm + ".npz")
    cost = read_json(path.with_suffix(".json"))
    if cost["states"] != digest(path) or cost["lock"] != digest(out / "decisions.json"):
        raise ValueError("Observation mismatch")
    return cost


def cluster_ids(task, records):
    """Transitive components for questions sharing a sentence or premise."""
    p = list(range(len(records)))
    owners = {}

    def find(i):
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i

    for i, r in enumerate(records):
        for key in keys(task, r):
            p[find(i)] = find(owners.setdefault(key, i))
    return np.unique([find(i) for i in range(len(records))], return_inverse=True)[1]


def effects(y, chosen, other, groups, seed):
    if not (len(y) == len(chosen) == len(other) == len(groups)) or not len(y):
        raise ValueError("Unpaired observations")
    diff = (np.asarray(chosen) == y).astype(float) - (np.asarray(other) == y)
    counts = np.bincount(groups)
    sums = np.bincount(groups, weights=diff)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(20):
        ix = rng.integers(0, len(counts), size=(250, len(counts)))
        samples.append(sums[ix].sum(1) / counts[ix].sum(1))
    boot = np.concatenate(samples)
    stats = dict(
        delta=float(diff.mean()),
        n=len(y),
        clusters=len(counts),
        fixes=int((diff > 0).sum()),
        harms=int((diff < 0).sum()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
    )
    return stats, boot


def score_panel(inputs, output):
    """One terminal scoring pass. All outputs are local. Never optimize on this report."""
    root, out, conf, manifest = verify_run(inputs, output)
    if conf["smoke"] or not manifest["converged"]:
        raise ValueError("Validation requires convergence")
    plan = locked(out)
    if (out / "report.json").exists():
        raise FileExistsError("Run already scored")
    start = perf_counter()
    costs, pred, edits = replay_decisions(out, conf, plan)
    publish_or_compare(
        out / "predictions.json",
        dict(lock=digest(out / "decisions.json"), predictions=pred),
    )
    report = calculate_report(root, out, conf, plan, costs, pred, edits)
    report["seconds"] = perf_counter() - start
    write(out / "report.json", report)
    return report


def replay_decisions(out, conf, plan):
    """Recompute every prediction from the verified frozen states and receivers."""
    costs = {}
    pred = {}
    edits = {}
    for arm in MODELS:
        costs[arm] = checked_cost(out, arm)
        pred[arm] = {}
        edits[arm] = {}
        with np.load(out / "observations" / (arm + ".npz"), allow_pickle=False) as z:
            for t in TASKS:
                h = z[t]
                rx = PanelReceiver.load(out / "readouts" / arm / (t + ".npz"))
                scores = rx.scores(h)
                if rx.policy != plan["scores"][arm][t]["policy"]:
                    raise ValueError("Policy mismatch")
                edited, info = rx.interventions(h, scores["mix"], conf["seed"])
                edits[arm][t] = info
                scores.update(edited)
                scores["selected"] = scores[rx.policy]
                pred[arm][t] = {k: v.argmax(1).tolist() for k, v in scores.items()}
    return costs, pred, edits


def calculate_report(root, out, conf, plan, costs, pred, edits):
    report = dict(
        scores={},
        paired={},
        interventions=edits,
        costs=costs,
        decisions=digest(out / "decisions.json"),
        predictions=digest(out / "predictions.json"),
    )
    boot = {}
    for i, t in enumerate(TASKS):
        records = rows(root, t, True)
        y = np.array([r["label"] for r in records])
        groups = cluster_ids(t, records)
        k = 3 if t == "cb" else 2
        report["scores"][t] = {
            a: {name: metrics(y, np.array(p), k) for name, p in pred[a][t].items()}
            for a in MODELS
        }
        paths = pred["joint"][t]
        a, b = plan["conventional"][t]
        c, d = plan["simple"][t]
        checks = dict(
            conventional=(paths["selected"], pred[a][t][b]),
            simple=(paths["selected"], pred[c][t][d]),
            frozen=(paths["selected"], pred["frozen"][t]["selected"]),
            raw=(paths["selected"], pred["frozen"][t]["first"]),
            geometry=(paths["mean"], pred["consistency"][t]["mean"]),
            train_vs_ce=(paths["mean"], pred["ce"][t]["mean"]),
            controller=(paths["selected"], paths["mean"]),
            contrast=(paths["mix"], paths["simple_mix"]),
            inverse_vs_direct=(paths["inverse"], paths["mix"]),
        )
        report["paired"][t] = {}
        for name, pair in checks.items():
            stats, draws = effects(y, *pair, groups, conf["seed"] + 30 + i)
            report["paired"][t][name] = stats
            if t in PRIMARY:
                boot.setdefault(name, []).append(draws)
    main = {}
    for key, series in boot.items():
        deltas = [report["paired"][t][key]["delta"] for t in PRIMARY]
        main[key] = dict(
            delta=float(np.mean(deltas)),
            interval=np.quantile(np.mean(series, 0), [0.025, 0.975]).tolist(),
        )
    test = main["conventional"]
    report.update(
        primary=main,
        passed=passes(test, report["paired"]),
    )
    return report


def passes(test, paired):
    return bool(
        test["delta"] >= 0.03
        and test["interval"][0] > 0
        and min(paired[t]["conventional"]["delta"] for t in TASKS) >= -0.03
    )
