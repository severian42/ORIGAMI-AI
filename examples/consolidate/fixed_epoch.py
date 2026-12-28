"""Replay the final scheduled update when development selected different epochs."""

import argparse
from pathlib import Path

from score import outcomes
from study import bind, load, save
from origami.evolve.job import _open
from origami.evolve.runtime import ledger
from origami.unified.balance import update
from origami.unified.qualification import schedule
from origami.unified.shared import _panel, _load, _manifest
from origami.evolve.episodes import generate


def last(model, root, backend, policy, report, prior):
    if report["trace"]["selected"] == 3:
        return report["observation"]
    m, job, _ = bind(model, root, "evolve", backend)
    m.open_run(job).verify()
    panel = load(root / "wave2.json")
    state, events = ledger.load(root / "evolve")
    cfg = state["binding"]["settings"]
    with _open(str(model), backend, cfg) as net:
        net._runtime_single = True
        if prior:
            path = root / f"{policy}-811-1" / "bundle"
            _load(net, path, _manifest(path, prior))
        else:
            ledger.mount(root / "evolve", net, events[state["active"]["svg"]])
        if net.fold.identifier() != report["initial"]:
            raise ValueError("Wrong start")
        opt = net._optimizer()
        bank = _panel(net, panel["teach"], set())
        sizes = {k: len(v) // 2 for k, v in bank.items()}
        for epoch, batches in zip(
            report["trace"]["rounds"], schedule(sizes, 3, 812), strict=True
        ):
            for batch in batches:
                rows = [
                    row for name, i in batch for row in bank[name][2 * i : 2 * i + 2]
                ]
                update(net, rows, policy, opt, report["lr"])
            if net.fold.identifier() != epoch["identifier"]:
                raise ValueError("Training did not reproduce exactly")
        return {k: generate(net, v) for k, v in panel["observe"].items()}


def fixed(model, root, backend):
    effects = {}
    for policy, summary in load(root / "inheritance-control.json").items():
        if len(set(summary["epochs"])) == 1:
            continue
        prior = load(root / f"{policy}-811-1" / "outcome.json")["bundle"]
        warm = load(root / f"{policy}-811-2" / "outcome.json")["result"]
        reset = load(root / f"no-inheritance-{policy}.json")
        path = root / f"last-{policy}.json"
        if not path.exists():
            save(
                path,
                dict(
                    inherited=last(model, root, backend, policy, warm, prior),
                    reset=last(model, root, backend, policy, reset, None),
                ),
            )
        answers = load(path)
        effects[policy] = outcomes(
            load(root / "answers.json"), answers["inherited"], answers["reset"]
        )
    save(root / "fixed-effects.json", effects)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--backend", choices=("mlx", "hf"), default="mlx")
    a = p.parse_args()
    fixed(a.model, a.root, a.backend)
