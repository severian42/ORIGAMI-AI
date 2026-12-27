"""Offline scoring for fixed trained runs. Requires NumPy and installed ORIGAMI only."""

from pathlib import Path
import argparse
import numpy as np
from origami.evolve.consolidation import VIEWS, _diagnose, _flatten, _stats, _hits
from origami.evolve.nexus import _read, _atomic, digest, change
from train_study import locked, design

PANELS = ("test-known", "test-new", "hotel-known", "hotel-new")
PRIOR = (
    "dispatch",
    "sentiment",
    "revision",
    "python",
    "duplicate",
    "handoff",
    "inventory",
    "move",
)
SKILLS = PRIOR + ("copy", "addition")


def comparison(diff):
    """Paired case bootstrap. Draw a matched scenario once for all renamings and seeds."""
    v = 100 * np.asarray(diff, dtype=float)
    if v.ndim != 1 or not len(v):
        raise ValueError("Empty contrast")
    resamples = np.random.default_rng(902).choice(v, (20000, len(v))).mean(axis=1)
    return dict(
        pp=float(v.mean()),
        interval=np.quantile(resamples, [0.025, 0.975]).tolist(),
        wins=int((v > 0).sum()),
        losses=int((v < 0).sum()),
        ties=int((v == 0).sum()),
    )


def panel_counts(rows, pred):
    n = len(rows) // 14
    actual = _hits([r["answer"] for r in rows], pred)
    obs = np.asarray(actual).reshape(n, 7, 2)
    quad = obs[:, [0, 2]].all((1, 2))
    result = _stats(actual, n)
    clarify = [i for i, r in enumerate(rows) if r["answer"] == "clarify"]
    result.update(
        quartets=int(quad.sum()),
        missed_clarification=sum(pred[i] != "clarify" for i in clarify),
        false_clarification=sum(
            r["answer"] != "clarify" and z == "clarify" for r, z in zip(rows, pred)
        ),
        no_stop=pred.count(None),
    )
    return result, obs


def outcomes(name, folder, panels, lock, prior=None):
    f = _read(folder / (name + ".json"))
    if (
        f["panel"] != digest(panels)
        or f["lock"] != lock
        or f["weights"] != f["families"]["weights"]
    ):
        raise ValueError("Changed audit")
    main = f["families"]
    ans = main["answers"]
    k = 0
    reports = {}
    raw = {}
    for label in PANELS:
        rows = _flatten(panels["groups"][label], seen_keys=set(), seen_text=set())
        score, bits = panel_counts(rows, ans[k : k + len(rows)])
        k += len(rows)
        reports[label] = score
        raw[label] = bits
    obs = np.concatenate(list(raw.values()))
    actual = obs.ravel().tolist()
    if (
        k != len(ans)
        or main["bits"] != actual
        or _stats(actual, len(obs)) != main["report"]
    ):
        raise ValueError("Corrupt generation summary")
    readout = _diagnose(f["diagnostic"], len(obs))
    if f["diagnosis"] != readout:
        raise ValueError("Corrupt diagnostic")
    readout["mismatch"] = int(
        np.sum(np.asarray(actual) != np.asarray(f["diagnostic"]["bits"]))
    )
    qa = _hits([r["answer"] for r in panels["questions"]], f["qa"]["answers"])
    old = {}
    for skill in SKILLS:
        old[skill] = _hits(
            [r["answer"] for r in panels["previous"][skill]],
            f["old"]["results"][skill]["answers"],
        )
    old["qa"] = qa
    previous = old if prior is None else prior
    deltas = {key: change(previous[key], y) for key, y in old.items()}
    for tag, names in [("prior", PRIOR), ("protected", ("copy", "addition"))]:
        deltas[tag] = change(
            sum((previous[z] for z in names), []), sum((old[z] for z in names), [])
        )
    name_ok = (raw["test-known"] & raw["test-new"]).all((1, 2))
    return (
        dict(
            panels=reports,
            diagnostic=readout,
            retention=deltas,
            through_both=int(name_ok.sum()),
            seconds=f["seconds"],
            work=f["work"],
        ),
        raw,
        old,
    )


def analyze(root):
    lock = locked(root)
    summaries = {}
    obs = {}
    contrasts = {}
    pid = None
    for model in ("smol", "qwen"):
        folder = root / "audit" / model
        p = _read(folder / "inputs.json")
        if p["lock"] != lock:
            raise ValueError("Inputs do not belong to the locked study")
        panel = p["panel"]
        if pid is not None and digest(panel) != pid:
            raise ValueError("Different evaluation panels")
        pid = digest(panel)
        base = model + "-base"
        summaries[base], obs[base], prev = outcomes(base, folder, panel, lock)
        for name, m, arm, cfg in design():
            if m != model:
                continue
            train = _read(root / (name + ".json"))
            last = _read(root / name / f"round-{cfg.rounds:03d}/decision.json")
            if last["tensor_digest"] != _read(folder / (name + ".json"))["weights"]:
                raise ValueError("Incorrect evaluation weights")
            result, z, _ = outcomes(name, folder, panel, lock, prev)
            summaries[name] = dict(**result, training=train)
            obs[name] = z

    def paired(prefixes, alt):
        masks = lambda side: np.stack(
            [
                np.stack(
                    [obs[k + "-" + side][label] for label in ("test-known", "test-new")]
                )
                for k in prefixes
            ]
        )
        x = masks("adaptive")
        y = masks(alt)

        def compare(reduce):
            d = reduce(x).astype(float) - reduce(y).astype(float)
            return dict(
                **comparison(d.mean((0, 1))), by_seed_pp=(d.mean((1, 2)) * 100).tolist()
            )

        return dict(
            complete=compare(lambda a: a.all((3, 4))),
            pairs=compare(lambda a: a.all(4).mean(3)),
            answers=compare(lambda a: a.mean((3, 4))),
            quartets=compare(lambda a: a[:, :, :, [0, 2]].all((3, 4))),
        )

    contrasts["primary"] = paired(["smol-1103", "smol-2017"], "standard")
    for k, m, arm, c in design():
        if arm == "adaptive":
            continue
        contrasts[k] = paired([k.rsplit("-", 1)[0]], arm)
    report = dict(lock=lock, panel=pid, runs=summaries, contrasts=contrasts)
    _atomic(root / "report.json", report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    result = analyze(ap.parse_args().root)
    for k, item in result["runs"].items():
        print(
            k,
            [(x["complete"], x["pairs"], x["exact"]) for x in item["panels"].values()],
            item["retention"]["prior"],
        )
    print(result["contrasts"]["primary"])
