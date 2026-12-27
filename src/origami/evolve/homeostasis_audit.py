"""CPU-only verification of NEXUS homeostasis decisions and live retention metrics."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import numpy as np
from .nexus import digest, _read, _file, change


def _bound(root):
    from .homeostasis import HomeostasisConfig

    root = Path(root)
    if root.is_symlink() or (root / "run.json").is_symlink():
        raise ValueError("Use a local trajectory")
    info = _read(root / "run.json")
    spec = {
        k: v
        for k, v in info.items()
        if k not in ("binding", "completed", "research_only")
    }
    if (
        info["schema"] != "origami.homeostasis/1"
        or info["research_only"] is not True
        or digest(spec) != info["binding"]
    ):
        raise ValueError("Invalid homeostasis binding")
    HomeostasisConfig(**info["config"])
    if (
        type(info["completed"]) != int
        or not 0 <= info["completed"] <= len(info["order"]) <= 256
    ):
        raise ValueError("Invalid trajectory length")
    return info


def _event(root, info, visit):
    slot = Path(root) / f"v{visit:03d}"
    fp = slot / "selected.safetensors"
    if (
        slot.is_symlink()
        or fp.is_symlink()
        or not fp.is_file()
        or fp.stat().st_size > 130 * 1024**2
        or (slot / "decision.json").is_symlink()
    ):
        raise ValueError("Invalid checkpoint files")
    event = _read(slot / "decision.json")
    if (
        event["binding"] != info["binding"]
        or event["visit"] != visit
        or event["lesson"] != info["order"][visit - 1]
        or _file(fp) != event["sha256"]
    ):
        raise ValueError("Unbound checkpoint")
    return event, fp


def verify_homeostasis(folder):
    """Recheck the stored decision arithmetic and fold hashes without a model or GPU."""
    from .homeostasis import criterion, shrink, diagnose

    root = Path(folder)
    info = _bound(root)
    c = info["config"]
    choices = Counter()
    spent = 0.0
    hashes = []
    work = Counter()
    for j in range(1, info["completed"] + 1):
        event, _ = _event(root, info, j)
        hashes.append(digest(event))
        candidates = event["candidates"]
        steps = c["steps"]
        names = [f"step{steps//4}", f"step{steps//2}", f"step{steps}"]
        holds = sorted(
            (k for k in candidates if k.startswith("hold")), key=lambda k: int(k[4:])
        )
        if (
            len(holds) != c["depth"]
            or set(candidates) != set(names + holds)
            or len(event["losses"]) != steps
            or len(event["batches"]) != steps
            or event["work"]["updates"] != steps
            or not np.isfinite(event["losses"]).all()
        ):
            raise ValueError("Incomplete decision grid")
        before = event["before"]
        selected = before
        winner = "keep"
        best = 0.0
        layout = event["dev_ranges"]
        order = list(dict.fromkeys(info["order"][:j])) + info["protect"]
        if set(order) != set(layout):
            raise ValueError("Unexpected calibration task")
        # JSON keys are sorted on disk. Recreate chronological float summation.
        slices = {k: layout[k] for k in order}
        for name in names + holds:
            proposal = candidates[name]
            after = proposal["dev"]
            v, risk = criterion(before, after, slices, event["lesson"], info["protect"])
            if proposal["score"] != v or proposal["risk"] != risk:
                raise ValueError("Inconsistent candidate evidence")
            if v > best and proposal["norm"] <= c["max_norm"]:
                winner, best, selected = name, v, after
        if info.get("unconditional", False):
            winner = names[-1]
            selected = candidates[winner]["dev"]
        if winner != event["choice"] or event["selected"] != {
            k: diagnose(shrink(selected, r)) for k, r in layout.items()
        }:
            raise ValueError("Inconsistent visit decision")
        choices[winner] += 1
        work.update(event["work"])
        spent += event["seconds"]
    if (root / "locked.json").exists():
        if _read(root / "locked.json") != dict(run=digest(info), events=hashes):
            raise ValueError("Different study record")
    return dict(
        binding=info["binding"],
        visits=info["completed"],
        complete=info["completed"] == len(info["order"]),
        work=dict(work),
        choices=dict(choices),
        seconds=spent,
        ledger=digest(hashes),
        research_only=True,
    )


def retention(trace, order, protect):
    """Gross losses accumulate even if the next lesson repairs the same answer."""
    if (
        not order
        or len(trace) != len(order) + 1
        or not protect
        or set(order) & set(protect)
    ):
        raise ValueError("Incomplete trajectory")
    names = list(dict.fromkeys(order)) + list(protect)
    lost = []
    by_skill = {}
    no_regressions = True
    paired = True
    gains = 0
    for k in names:
        mask = np.asarray([t[k]["flags"] for t in trace], bool)
        if mask.ndim != 2 or not mask.shape[1] or mask.shape[1] % 2:
            raise ValueError("Incomplete pairs")
        start = 1 if k in protect else order.index(k) + 1
        known = mask[0].copy()
        ever = np.zeros_like(known)
        for j in range(start, len(trace)):
            bad = known & ~mask[j]
            if bad.any():
                lost.append(
                    {"visit": j, "name": k, "rows": np.flatnonzero(bad).tolist()}
                )
            ever |= bad
            known |= mask[j]
        full = mask.reshape(len(mask), -1, 2).all(2)
        delta = change(mask[0], mask[-1])
        both = change(full[0], full[-1])
        if k not in protect:
            paired &= bool(both["gain"] or full[-1].all())
            gains += delta["gain"]
        no_regressions &= not ever.any()
        by_skill[k] = dict(
            change=delta, pairs=both, ever_lost=int(ever.sum()), first_visit=start
        )
    return dict(
        skills=by_skill,
        loss_events=lost,
        no_regressions=bool(no_regressions),
        paired_evidence=bool(paired),
        passed=bool(no_regressions and paired and gains),
        research_only=True,
    )
