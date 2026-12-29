"""Capture a promising *pre-update* receiver without additional model calls."""

from __future__ import annotations
from dataclasses import asdict, dataclass
from string import hexdigits
import math
from ..evolve.artifacts import digest


@dataclass(frozen=True)
class ConsolidationWindows:
    """One nomination per epoch. A nomination can never authorize deployment."""

    mode: str = "adaptive"
    history: int = 3

    def __post_init__(self):
        if self.mode not in ("adaptive", "epoch", "loss"):
            raise ValueError("Unknown checkpoint selection mode")
        if type(self.history) is not int or not 1 <= self.history <= 32:
            raise ValueError("Use a history of 1–32 readings")


def reading(step, old):
    """Conservative support under a correct prefix, using both directions."""
    buckets = [[], []]
    for i, (key, _) in enumerate(step["batch"]):
        # Each paired fork already has an oriented contrast and a common bias.
        gap = step["contrast"][i] - abs(step["bias"][i])
        support = math.exp(-max(step["worst"][2 * i : 2 * i + 2]))
        opposition = 1 / (1 + math.exp(min(60, max(-60, -gap))))
        buckets[int(key not in old)].append((support, opposition))
    if not all(buckets):
        raise ValueError("Window capture requires old and new teaching pairs")
    old_min, new_min = (min(p for p, _ in pairs) for pairs in buckets)
    fork = min(q for pairs in buckets for _, q in pairs)
    return dict(
        old=old_min,
        new=new_min,
        fork=fork,
        loss=math.fsum(step["ce"]) / len(step["ce"]),
    )


def evidence(segments, reference, old):
    """Use live development margins only when Homeostasis has already measured them."""
    from .forecast import risk

    return {
        s["step"]: (s["final_id"], risk(reference, s["options"][s["choice"]], old, 1.0))
        for s in segments
        if "options" in s
    }


def nomination(cfg, readings, offset, probes):
    """Return local step, reason and a comparable key. Endpoint is the fallback."""
    if not readings or cfg.mode == "epoch":
        return None
    count = len(readings)
    if cfg.mode == "loss":
        return (count, "lowest_loss", (-readings[-1]["loss"],))
    decision = probes.get(offset + count)
    # A repaired snapshot can be good on the independent development witnesses
    # even when the subsequent, different training pair is hard.
    if decision is not None:
        _, (lost, erosion, neg_hits, neg_utility) = decision
        if lost:
            return None
        return count, "development_probe", (2, -neg_hits, -erosion, -neg_utility)
    now = readings[-1]
    if min(now["old"], now["new"], now["fork"]) <= 0.5:
        return None
    recent = readings[-cfg.history :]
    if len(recent) < cfg.history:
        return None
    # Retain the strongest recent lower envelope. The current reading must also
    # pass the bidirectional threshold so a trailing average cannot mask collapse.
    joint = [min(s["old"], s["new"], s["fork"]) for s in recent]
    return (
        count,
        "paired_support",
        (1, min(joint), joint[-1], math.fsum(joint) / len(joint)),
    )


class Capture:
    """Hold only the current pre-update weights and the strongest nomination."""

    def __init__(self, cfg, old, offset):
        self.cfg = cfg
        self.old = old
        self.offset = offset
        self.readings = []
        self.winner = None
        self.snapshot = None
        self.ids = []

    @staticmethod
    def before(net, index):
        if index == 1:
            return None
        return net.fold.snapshot()

    def observe(self, net, before, step, cycle):
        if before is None:
            return
        row = reading(step, self.old)
        self.readings.append(row)
        self.ids.append(digest(before, net.fold.meta))
        probes = {}
        if cycle and cycle.log["segments"]:
            probes = evidence(
                cycle.log["segments"][-1:], cycle.log["reference"], self.old
            )
        offer = self.offer(probes)
        if offer is not None and (self.winner is None or offer[2] > self.winner[2]):
            self.winner = offer
            self.snapshot = before

    def offer(self, probes):
        return nomination(self.cfg, self.readings, self.offset, probes)

    def choose(self, net):
        end = net.fold.snapshot()
        endpoint = digest(end, net.fold.meta)
        if self.winner is not None:
            step, reason, _ = self.winner
            net.fold.restore(self.snapshot)
            if net.fold.identifier() != self.ids[step - 1]:
                raise RuntimeError("Window did not restore the nominated state")
        else:
            step = len(self.readings) + 1
            reason = "epoch" if self.cfg.mode == "epoch" else "fallback"
        return end, dict(
            step=self.offset + step,
            reason=reason,
            endpoint=endpoint,
            identifiers=self.ids,
            readings=self.readings,
        )


def verify_windows(report, trace, development=None, checks=None):
    """Reconstruct every nomination using the recorded pre-update evidence."""
    from .qualification import _require

    settings = report.get("windows")
    if settings is None:
        _require(
            all("window" not in e for e in trace["rounds"]), "unconfigured windows"
        )
        return
    from .tracking import CapabilityTracking, validate, replay

    _require(isinstance(settings, dict), "window configuration")
    from .equivalence import ReceiverVerification, replay_checks

    tracking = "selector" in settings
    receiver = "checks_per_step" in settings
    if tracking:
        _require(
            set(settings)
            == (
                {"selector", "max_examples", "checks_per_step", "max_generations"}
                if receiver
                else {"selector", "max_examples"}
            )
            and development
            and checks,
            "tracking settings",
        )
        cfg = (
            ReceiverVerification(**settings)
            if receiver
            else CapabilityTracking(**settings)
        )
        if trace["rounds"]:
            validate(
                development,
                checks,
                cfg,
                len(trace["rounds"][0]["steps"]),
                len(trace["rounds"]),
            )
    else:
        _require(set(settings) == {"mode", "history"}, "window settings")
        cfg = ConsolidationWindows(**settings)
    old = set(report["previous_skills"])
    _require(
        report["initialization"] == "inherit"
        and report["lineage"]
        and old
        and old < set(report["skills"])
        and report["transfer"] is not None
        and report["policy"] == "relational"
        and asdict(cfg) == settings,
        "window scope",
    )
    home = report.get("homeostasis", {})
    probes = evidence(home.get("segments", []), home.get("reference", {}), old)
    offset = 0
    for epoch in trace["rounds"]:
        window = epoch.get("window")
        _require(isinstance(window, dict), "window receipt")
        steps = epoch["steps"]
        ids = window["identifiers"] + [window["endpoint"]]
        _require(
            len(ids) == len(steps)
            and all(
                isinstance(x, str) and len(x) == 64 and all(c in hexdigits for c in x)
                for x in ids
            ),
            "window states",
        )
        for i, x in enumerate(ids, 1):
            if offset + i in probes:
                _require(x == probes[offset + i][0], "proposal state")
        reads = [reading(step, old) for step in steps[1:]]
        _require(reads == window["readings"], "window signals")
        if tracking:
            ref = trace["rounds"][0]["window"]["reference"]
            _require(
                window["reference"] == ref
                and {k: len(v) for k, v in ref["values"].items()}
                == {k: len(v) for k, v in development.items()},
                "tracking baseline",
            )
            standard = {"values", "fit_positions", "vocab_rows"}
            _require(
                set(ref) == standard | ({"accepted"} if receiver else set())
                and all(
                    set(sample)
                    == standard
                    | ({"queries", "decode_positions"} if receiver else set())
                    for sample in window["samples"]
                ),
                "tracking fields",
            )
            local, reason = replay(window, reads, old, cfg.selector)
        else:
            _require(
                not {"reference", "local", "samples"}.intersection(window),
                "unexpected tracking",
            )
            offers = (
                nomination(cfg, reads[:i], offset, probes) for i in range(1, len(steps))
            )
            best = max(
                (o for o in offers if o is not None), key=lambda o: o[2], default=None
            )
            local, reason = (
                best[:2]
                if best
                else (len(steps), "epoch" if cfg.mode == "epoch" else "fallback")
            )
        _require(
            window["step"] == offset + local
            and window["reason"] == reason
            and epoch["identifier"] == ids[local - 1]
            and math.isfinite(window["end_norm"])
            and 0 <= window["end_norm"] <= report["norm_cap"],
            "window selection",
        )
        offset += len(steps)
    if tracking and offset:
        if receiver:
            replay_checks(
                cfg, trace, development, checks, old, report["work"]["decode_positions"]
            )
        samples = [ref] + [s for e in trace["rounds"] for s in e["window"]["samples"]]
        for key in ("fit_positions", "vocab_rows"):
            _require(
                all(sample[key] == ref[key] for sample in samples)
                and sum(s[key] for s in samples) < report["work"][key],
                "tracking work",
            )


def history(report):
    """Summaries with no prompts, labels, adapter identifiers or model outputs."""
    trace = report["trace"]
    offset = 0
    rows = []
    for epoch in trace["rounds"]:
        offset += len(epoch["steps"])
        if "window" not in epoch:
            continue
        w = epoch["window"]
        tasks = epoch["dev"].values()
        rows.append(
            dict(
                epoch=epoch["epoch"],
                step=w["step"],
                end=offset,
                reason=w["reason"],
                selected=epoch["epoch"] == trace["selected"],
                correct=sum(t["after"] for t in tasks),
                total=sum(t["n"] for t in tasks),
                lost=sum(t["lost"] for t in tasks),
                pairs=sum(t["pairs_after"] for t in tasks),
            )
        )
    return rows
