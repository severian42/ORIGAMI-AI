"""Coordinated consolidation of verified generative skills. No active model is patched."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
import math

import numpy as np

from ..evolve.episodes import delta
from ..evolve.job import _key
from .forecast import probe, intervene, forecast_counts, extrapolate, select, risk
from .sequence_memory import FastMemory, calibrate, mix, assess_memory


@dataclass(frozen=True)
class Homeostasis:
    """Policy for an inherited, fixed-rank adapter. Bounds include blocked proposals."""

    mode: str = "full"
    interval: int = 4
    rate: float = 0.15
    reserve: float = 0.6
    strength: float = 0.08
    max_blocks: int = 4

    def __post_init__(self):
        if self.mode not in (
            "full",
            "recovery",
            "no_memory",
            "anchor",
            "predict",
            "engram",
        ):
            raise ValueError("Unknown homeostasis mode")
        if (
            type(self.interval) is not int
            or not 1 <= self.interval <= 32
            or type(self.max_blocks) is not int
            or not 1 <= self.max_blocks <= 16
            or any(
                type(x) not in (int, float) or not 0 < x <= 1
                for x in (self.reserve, self.rate, self.strength)
            )
        ):
            raise ValueError("Invalid homeostasis bounds")

    @property
    def anchored(self):
        return self.mode in ("full", "recovery", "anchor", "no_memory")

    @property
    def memory(self):
        return self.mode in ("full", "recovery", "engram")

    @property
    def predictive(self):
        return self.mode in ("full", "recovery", "predict", "no_memory")

    @property
    def repair(self):
        return self.mode in ("full", "recovery", "no_memory")


def guidance(ids, old, cfg, record, current):
    """Allocate extra weight to eroding tasks and supported new contrasts."""
    if not (cfg.memory or cfg.repair):
        return None
    factor = []
    floor = []
    for k, j in ids:
        weight = 1.0
        if cfg.memory:
            confidence = record["support"][k][j]
            # Recall the old pairs whose labels are least predictable from
            # neighbors, and promote new examples with independent pair support.
            weight += 0.7 * ((1 - confidence) if k in old else confidence)
        if cfg.repair and k in old:
            idx = slice(2 * j, 2 * j + 2)
            base = np.asarray(record["reference"][k])
            live = np.asarray(current[k])
            if base.size != live.size:
                raise ValueError("Missing witness predictions")
            weakness = 1 / (1 + math.exp(float(np.clip(np.min(live), -30, 30))))
            erosion = float(np.max(np.clip((base - live) / 3, 0, 1)))
            weight += 1.5 * max(weakness, erosion)
            floor.extend(
                max(0.0, min(2.0, cfg.reserve * v)) for v in record["teacher"][k][idx]
            )
        else:
            floor.extend((0.0, 0.0))
        factor.append(weight)
    return dict(
        multiplier=factor, floor=floor, strength=cfg.strength if cfg.repair else 0.0
    )


def plan(strategy, dev, start, memory, checks):
    """Select a path once from development responses, before independent testing."""
    from .shared import _assess

    if strategy == "consolidate":
        return "train"
    if strategy == "memory":
        return "memory"

    def complete(output):
        return all(
            s["after"] == s["n"] for s in _assess(dev, start, output, checks).values()
        )

    if strategy != "auto":
        raise ValueError("Unsupported strategy")
    if complete(start):
        return "preserve"
    if memory and memory["threshold"] is not None:
        if complete(mix(start, memory["development"], memory["threshold"])):
            return "memory"
    return "train"


class Cycle:
    """A single private optimizer transaction. Qualification is owned by shared.py."""

    def __init__(self, cfg, net, old, bank, text, witnesses, check):
        self.cfg = cfg
        self.old = old
        self.net = net
        self.check = check
        self.memory = None
        self.start = net.fold.snapshot()
        self.witnesses = witnesses
        self.before = {}
        self.segment = None
        self.boundary = None
        self.count = 0
        self.log = dict(
            config=asdict(cfg),
            segments=[],
            reference={},
            teacher={},
            support={},
            memory=None,
            events=["snapshot"],
        )
        if cfg.memory:
            rows = [
                dict(skill=k, prompt=r["prompt"], answer=r["answer"])
                for k in sorted(text)
                for r in text[k]
            ]
            self.memory = FastMemory(net, rows, set(bank) - old or set(bank), check)
            self.log["events"].append("store")
            weights = iter(self.memory.table.support)
            self.log["support"] = {
                k: [next(weights) for _ in range(len(bank[k]) // 2)]
                for k in sorted(bank)
            }
        self.bank = bank

    def prepare(self, dev, start, checks, min_pairs, strategy="consolidate"):
        if self.memory is not None:
            guesses = self.memory.panel(dev)
            threshold = calibrate(dev, start, guesses, checks)
            self.memory.threshold = threshold
            self.log["memory"] = dict(
                threshold=threshold, development=guesses, min_pairs=min_pairs
            )
            self.log["events"].append(
                "calibrate" if threshold is not None else "abstain"
            )
        action = plan(strategy, dev, start, self.log["memory"], checks)
        if strategy != "consolidate":
            self.log.update(strategy=strategy, action=action)
        if action == "train":
            if self.cfg.predictive:
                self.before = probe(self.net, self.witnesses, self.check)
                self.log["reference"] = self.before
            if self.cfg.repair:
                self.log["teacher"] = probe(
                    self.net, {k: self.bank[k] for k in sorted(self.old)}, self.check
                )
        self.log["events"].append(action)
        return action

    def start_batch(self, ids):
        if self.count == 0 and self.cfg.predictive:
            self.segment = self.net.fold.snapshot()
            if self.cfg.mode == "recovery" and self.boundary is None:
                self.boundary = (self.segment, self.before)
        self.count += 1
        return guidance(ids, self.old, self.cfg, self.log, self.before)

    def finish_batch(self, index, last):
        if self.count < self.cfg.interval and not last:
            return False
        self.count = 0
        if not (self.cfg.predictive or self.cfg.anchored):
            return False
        work = dict(self.net.work)
        t = perf_counter()
        self.before, row = intervene(
            self.net,
            self.segment,
            self.start,
            self.before,
            self.log["reference"],
            self.old,
            self.witnesses,
            self.cfg,
            self.check,
            boundary=self.boundary if last else None,
        )
        if last:
            self.boundary = None
        row.update(step=index, work=delta(self.net, work), seconds=perf_counter() - t)
        self.log["segments"].append(row)
        self.segment = None
        # Do not carry gradients or momentum from a discarded block proposal.
        return row["choice"] == "revert" or row["choice"].startswith("restore.")

    def qualify(self, report, audit, protected, transfer, checks, observe):
        self.log["events"].append("verify_without_memory")
        if self.memory is None:
            return None
        mem = self.log["memory"]
        mem.update(
            audit=self.memory.panel(audit), protected=self.memory.panel(protected)
        )
        if transfer is not None:
            mem["transfer"] = self.memory.panel(transfer)
        mem["decision"] = assess_memory(
            mem,
            audit,
            protected,
            transfer,
            checks,
            self.old,
            report["before"],
            report["routed"],
            report["previous_guard"],
            report["base_guard"],
            report.get("transfer"),
        )
        self.log["events"].append("verify_memory")
        if mem["decision"]["passed"]:
            payload = self.memory.payload(report["initial"])
            payload["passed"] = True
            self.log["memory"]["bundle"] = _key(payload)
            return payload
        return None

    def observe(self, report, panel):
        if self.memory is not None:
            data = self.memory.panel(panel)
            report["memory_before"] = mix(
                report["reference"], data, self.memory.threshold
            )
            report["memory_after"] = mix(
                report["observation"], data, self.memory.threshold
            )
            report["memory_reads"] = data
        # After both decisions, never used in fitting or acceptance.


def verify_cycle(report, dev, audit, protected, transfer, checks, sizes):
    """Replay priorities, segment decisions and fast-memory gates from raw records."""
    from .qualification import _require

    r = report["homeostasis"]
    cfg = Homeostasis(**r["config"])
    old = set(report["previous_skills"])
    reference = current = r["reference"]
    trace = report["trace"]
    _require(
        report["initialization"] == "inherit"
        and report["lineage"]
        and report["policy"] == "relational",
        "cycle binding",
    )
    _require(
        bool(reference) == (cfg.predictive and bool(trace["rounds"]))
        and bool(r["teacher"]) == (cfg.repair and bool(trace["rounds"]))
        and bool(r["support"]) == cfg.memory,
        "enabled modules",
    )
    _require(
        old and old <= set(dev) and cfg.memory == (r["memory"] is not None),
        "controller scope",
    )

    def shape(values, counts):
        return set(values) == set(counts) and all(
            len(values[k]) == n
            and all(type(v) in (int, float) and math.isfinite(v) for v in values[k])
            for k, n in counts.items()
        )

    if cfg.memory:
        _require(
            shape(r["support"], sizes)
            and all(0 <= v <= 1 for row in r["support"].values() for v in row),
            "memory support",
        )
    if r["teacher"]:
        _require(shape(r["teacher"], {k: 2 * sizes[k] for k in old}), "teacher scope")
    witnesses = {k: len(rows) for k, rows in dev.items()}
    strategy = r.get("strategy", "consolidate")
    _require(
        transfer is not None and (strategy != "memory" or cfg.mode == "engram"),
        "controller scope",
    )
    action = plan(strategy, dev, trace["start"], r["memory"], checks)
    _require(
        r.get("action", "train") == action
        and bool(trace["rounds"]) == (action == "train"),
        "development action",
    )
    events = ["snapshot"]
    if cfg.memory:
        events.extend(
            [
                "store",
                "calibrate" if r["memory"]["threshold"] is not None else "abstain",
            ]
        )
    events.extend([action, "verify_without_memory"])
    if cfg.memory:
        events.append("verify_memory")
    events.append("consolidate" if report["passed"] else "preserve")
    _require(r["events"] == events, "event trace")
    if reference:
        _require(
            set(reference) == set(dev)
            and all(len(reference[k]) == len(dev[k]) for k in dev),
            "witness scope",
        )
    index = 0
    seen = 0
    prior_id = report["initial"]
    for epoch in trace["rounds"]:
        boundary = current
        boundary_id = prior_id
        for i, step in enumerate(epoch["steps"], 1):
            index += 1
            _require(
                step.get("guidance") == guidance(step["batch"], old, cfg, r, current),
                "adaptive rehearsal",
            )
            if (cfg.anchored or cfg.predictive) and (
                i % cfg.interval == 0 or i == len(epoch["steps"])
            ):
                _require(seen < len(r["segments"]), "missing proposal")
                d = r["segments"][seen]
                seen += 1
                _require(d["step"] == index, "proposal step")
                alarm = False
                if cfg.predictive:
                    _require(
                        all(
                            shape(x, witnesses)
                            for x in (
                                d["half"],
                                d["unrepaired"],
                                *d["options"].values(),
                            )
                        ),
                        "witness coverage",
                    )
                    pred = extrapolate(current, d["half"])
                    _require(pred == d["prediction"], "forecast")
                    _require(
                        forecast_counts(reference, pred, d["unrepaired"], old)
                        == d["confusion"],
                        "sign prediction",
                    )
                    options = d["options"]
                    primary = "anchored" if cfg.anchored else "raw"
                    alarm = any(
                        risk(reference, z, old, cfg.reserve)[:2] != (0, 0)
                        for z in (pred, options[primary])
                    )
                    recovery = cfg.mode == "recovery"
                    rollback = alarm and (not recovery or i == len(epoch["steps"]))
                    _require(
                        alarm == d["alarm"] and (("revert" in options) == rollback),
                        "prediction gate",
                    )
                    if rollback:
                        _require(
                            options["revert"] == (boundary if recovery else current),
                            "rollback comparison",
                        )
                        if d["choice"] == "revert":
                            _require(
                                d["final_id"]
                                == (boundary_id if recovery else prior_id),
                                "restored weights",
                            )
                    blocks = [k for k in options if k.startswith("restore.")]
                    if cfg.repair and alarm:
                        expected = sorted(d["blocks"], key=int, reverse=True)[
                            : cfg.max_blocks
                        ]
                        _require(
                            set(blocks) == {"restore." + k for k in expected},
                            "repair coverage",
                        )
                    if not cfg.anchored:
                        _require(
                            d["choice"] != "raw" or d["final_id"] == d["raw_id"],
                            "raw weights",
                        )
                        _require(
                            options["raw"] == d["unrepaired"], "unanchored proposal"
                        )
                    _require(
                        0 <= len(blocks) <= cfg.max_blocks
                        and bool(blocks) == (cfg.repair and alarm),
                        "block scope",
                    )
                    _require(
                        set(options)
                        == {primary, *blocks} | ({"revert"} if rollback else set()),
                        "repair set",
                    )
                    _require(
                        select(reference, old, cfg.reserve, options, recovery=recovery)
                        == d["choice"],
                        "repair decision",
                    )
                    current = options[d["choice"]]
                elif cfg.anchored:
                    _require(d["choice"] == "anchored", "anchoring only")
                if cfg.anchored:
                    rate = cfg.rate
                    if cfg.predictive and risk(
                        reference, d["prediction"], old, cfg.reserve
                    )[:2] != (0, 0):
                        rate = min(1.0, rate * 2)
                    _require(
                        d["rate"] == rate
                        and bool(d["blocks"])
                        and all(
                            0 <= x["after"] <= x["before"] + 1e-5
                            for x in d["blocks"].values()
                        ),
                        "effective contraction",
                    )
                prior_id = d["final_id"]
                if i == len(epoch["steps"]):
                    _require(
                        d["final_id"]
                        == epoch.get("window", {}).get("endpoint", epoch["identifier"]),
                        "segment endpoint",
                    )
    _require(len(r["segments"]) == seen, "segment count")
    mem = r["memory"]
    if cfg.memory:
        t = calibrate(dev, trace["start"], mem["development"], checks)
        _require(
            mem["min_pairs"] == report["min_pairs"] and t == mem["threshold"],
            "Engram calibration",
        )
        result = assess_memory(
            mem,
            audit,
            protected,
            transfer,
            checks,
            old,
            report["before"],
            report["routed"],
            report["previous_guard"],
            report["base_guard"],
            report.get("transfer"),
        )
        _require(
            result == mem["decision"] and result["passed"] == ("bundle" in mem),
            "Engram qualification",
        )
        if "reference" in report:
            for output, base in (
                ("memory_before", "reference"),
                ("memory_after", "observation"),
            ):
                _require(
                    report[output] == mix(report[base], report["memory_reads"], t),
                    "Engram observations",
                )
