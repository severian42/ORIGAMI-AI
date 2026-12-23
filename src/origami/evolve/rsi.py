"""One bounded workflow for application lessons, verified search and paired review."""

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import json

from .artifacts import write_once
from .receipts import distribution, learning, manifest, warnings, record_failures
from .engine import Evolve, EvolveConfig
from .evidence import validate_report
from .guide import DecisionGuide
from .lesson import validate
from .tasks import compile_binary, example_spec

PLANS = {
    "forecast": "relational",
    "alignment": "alignment",
    "planned_random": "random",
    "planned_uncertainty": "uncertainty",
}
MODES = (
    "search",
    "supervised",
    "uncertainty",
    "output",
    "inconsistency",
    "random",
    "opposition",
    *PLANS,
)


def _ledger(rows, groups):
    """Group complete requests, without assuming the prompts are independent."""
    by_group = defaultdict(list)
    for row in rows:
        if row["panel"] != "target":
            continue
        pair = row["pair"]
        by_group[groups.get(pair, pair) if pair else len(by_group)].append(row)

    def complete(key):
        return {
            g
            for g, items in by_group.items()
            if all(i[key] == i["expected"] for i in items)
        }

    before, after = complete("original"), complete("deployed")
    return dict(
        total=len(by_group),
        initial=len(before),
        correct=len(after),
        lost=len(before - after),
        gained=len(after - before),
    )


def _actions(rows, labels):
    action = {
        name: dict(total=0, initial=0, correct=0, lost=0, gained=0) for name in labels
    }
    seen = set()
    for row in rows:
        if row["panel"] != "target":
            continue
        reverse = row["pair"] in seen
        seen.add(row["pair"])
        y = row["expected"]
        d = action[labels[("AB".index(y)) ^ reverse]]
        old = row["original"] == y
        new = row["deployed"] == y
        for k, v in dict(
            total=1,
            initial=old,
            correct=new,
            lost=old and not new,
            gained=new and not old,
        ).items():
            d[k] += int(v)
    return action


class RSI:
    """Configure once, run independent bounded comparisons with fresh output directories."""

    def __init__(
        self, lesson, *, transfer=None, development=None, references=None, groups=None
    ):
        self._lesson = deepcopy(lesson)
        validate(self._lesson)
        self._transfer = deepcopy(transfer) or None
        self._development = deepcopy(development) or None
        self._references = deepcopy(references) or []
        self._groups = dict(groups or {})
        if self._groups and (
            set(self._groups) != {r.get("pair") for r in lesson["test"]["target"]}
            or any(
                not isinstance(x, str) or not x.strip() for x in self._groups.values()
            )
        ):
            raise ValueError("Map every test pair to one group")
        for panel in (self._development, self._transfer):
            if panel is not None and (
                not isinstance(panel, dict)
                or not all(isinstance(rows, (tuple, list)) for rows in panel.values())
            ):
                raise ValueError("Use a mapping of layout names to paired rows")
        if not isinstance(self._references, (tuple, list)):
            raise ValueError("Supply a list of paired references")
        self._binary = None

    @classmethod
    def binary(cls, records, *, instruction, labels, **options):
        """Turn arbitrary labeled cases into swapped choices and independent layouts."""
        data = compile_binary(
            records, instruction=instruction, labels=labels, **options
        )
        state = {
            k: data.pop(k)
            for k in (
                "states",
                "labels",
                "instruction",
                "demo",
                "coverage",
                "group_counts",
                "primary",
            )
        }
        obj = cls(**data)
        obj._binary = state
        return obj

    @classmethod
    def example(cls, *, wrap="plain"):
        """Synthetic render handoff task, including synthetic protection panels."""
        return cls.binary(**example_spec(), wrap=wrap)

    @classmethod
    def from_json(cls, path):
        """Read a binary task spec, a standard Evolve lesson, or a task with named panels."""
        p = Path(path)
        if p.stat().st_size > 32_000_000:
            raise ValueError("Oversized task")
        d = json.loads(p.read_text(encoding="utf8"))
        if not isinstance(d, dict):
            raise ValueError("Expected a JSON object")
        if "records" in d:
            if d.keys() - {
                "records",
                "instruction",
                "labels",
                "wrap",
                "layouts",
                "protection",
            }:
                raise ValueError("Unexpected binary task settings")
            return cls.binary(**d)
        return cls(**d) if "lesson" in d else cls(d)

    def lesson(self):
        """Return a copy of the primary Evolve lesson, without transfer or plan panels."""
        return deepcopy(self._lesson)

    def layout(self, name):
        """Return a copy of the named test target prompts, with answers and pair IDs."""
        if name == (self._binary["primary"] if self._binary else "primary"):
            return deepcopy(self._lesson["test"]["target"])
        return deepcopy((self._transfer or {})[name])

    def inspect(self):
        """Describe primary and alternate workloads and warn about misleading coverage."""
        warnings = []
        summary = dict(
            prompts=validate(self._lesson),
            reference_prompts=len(self._references),
            development_prompts={
                k: len(v) for k, v in (self._development or {}).items()
            },
            transfer_prompts={k: len(v) for k, v in (self._transfer or {}).items()},
            warnings=warnings,
        )
        if self._binary:
            b = self._binary
            summary.update(
                primary=b["primary"],
                groups_by_split=b["group_counts"].copy(),
                actions=deepcopy(b["coverage"]),
                test_groups=len(set(self._groups.values())),
            )
            if b["demo"]:
                warnings.append(
                    "Synthetic copy protection. Supply real old skills before relying on retention."
                )
            if not self._transfer:
                warnings.append("Only one layout. No transfer check.")
            for split, counts in b["coverage"].items():
                if sum(counts.values()) and not all(counts.values()):
                    warnings.append(
                        f"Only one semantic action in {split}. Swapping letters cannot test both decisions."
                    )
            if len(self._references) < 4:
                warnings.append("Planning needs at least two reference cases.")
        return summary

    def _fingerprint(self):
        from .evidence import digest_report

        return digest_report(
            dict(
                lesson=self._lesson,
                development=self._development,
                transfer=self._transfer,
                groups=self._groups,
                references=self._references,
                binary=self._binary,
            )
        )

    def verify_run(self, directory):
        """Recount a private completed audit with records. No weights are loaded."""
        from .recount import verify

        try:
            return verify(self, directory)
        except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
            raise ValueError("Malformed private evidence") from exc

    def _score(self, rows, cfg):
        meta = {}
        meta["groups"] = _ledger(rows, self._groups)
        if self._binary:
            meta["primary_layout"] = self._binary["primary"]
            meta["actions"] = _actions(rows, self._binary["labels"])
            meta["outputs"] = {
                self._binary["primary"]: distribution(rows, self._binary["labels"])
            }
            if cfg.transfer_guard == "stopped":
                combined = [v for v in rows if v["panel"] == "target"]
                views = {self._binary["primary"]: meta["actions"]}
                for layout in self._transfer:
                    alternate = [
                        dict(v, panel="target", deployed=v["candidate"])
                        for v in rows
                        if v["panel"] == "transfer" and v["layout"] == layout
                    ]
                    meta["outputs"][layout] = distribution(
                        alternate, self._binary["labels"]
                    )
                    views[layout] = _actions(alternate, self._binary["labels"])
                    pairs = list(
                        zip(
                            [v for v in rows if v["panel"] == "target"],
                            alternate,
                            strict=True,
                        )
                    )

                    def changes(field):
                        matched = [
                            (a[field], b[field])
                            for a, b in pairs
                            if a[field] in ("A", "B") and b[field] in ("A", "B")
                        ]
                        return dict(
                            comparable=len(matched),
                            flips=sum(a != b for a, b in matched),
                            unreadable=len(pairs) - len(matched),
                        )

                    meta.setdefault("layout_changes", {})[layout] = dict(
                        initial=changes("original"), retained=changes("deployed")
                    )
                    combined.extend(alternate)
                meta["actions_by_layout"] = views
                meta["all_layout_groups"] = _ledger(combined, self._groups)
        return meta

    def run(
        self,
        model,
        *,
        out,
        mode="search",
        budget=2,
        settings=None,
        backend="auto",
        device="auto",
        max_weight_gb=8,
        verify=None,
        review=None,
        scores=None,
        d1=None,
        records=False,
        check=False,
        baseline=False,
        samples=0,
        preview=False,
        require_stable=True,
        progress=None,
    ):
        """Train and seal a local run, or return after a check, preview or abstention."""
        start = perf_counter()
        dest = Path(out)
        if dest.exists():
            raise FileExistsError("Use a fresh output directory")
        if (
            type(samples) is not int
            or not 0 <= samples <= 10
            or (samples and not baseline)
            or (baseline and (preview or check or d1 is not None))
        ):
            raise ValueError("Use baseline alone with 0 to 10 private samples")
        if not all(
            type(v) is bool for v in (records, check, preview, require_stable, baseline)
        ):
            raise ValueError("Use boolean flags")
        if verify is not None and not callable(verify):
            raise TypeError("Supply a callable verifier")
        if mode not in MODES:
            raise ValueError(f"Choose a mode from {MODES}")
        guided = mode not in ("search", "supervised")
        planned = mode in PLANS
        if preview and (not planned or check):
            raise ValueError("Preview requires a planning mode without check")
        if not require_stable and not planned:
            raise ValueError("Stability applies only to planning")
        if review is not None and (not guided or planned):
            raise ValueError("Use review with a live guide")
        if (d1 is not None or scores is not None) and mode != "opposition":
            raise ValueError("Only opposition uses D1 or scores")
        if d1 is not None and (self._binary is None or scores is not None):
            raise ValueError("D1 needs one binary task and no other scores")
        data = self.lesson()
        opts = dict(data["settings"])
        if guided:
            opts.update(
                rehearsal=(
                    "paired"
                    if opts.get("rehearsal", "legacy") == "legacy"
                    else opts["rehearsal"]
                ),
                review_output=True,
            )
        if mode != "search":
            opts["candidates"] = 0
        if self._transfer:
            opts.setdefault("transfer_guard", "stopped")
        if self._binary:
            opts.setdefault("preserve_target", True)
        opts.update(settings or {})
        cfg = EvolveConfig(**opts)
        if (mode == "search") != bool(cfg.candidates):
            raise ValueError("Use candidates>0 for search only")
        if cfg.transfer_guard != "margin" and not self._transfer:
            raise ValueError("Missing alternate test layouts")
        if planned and not self._references:
            raise ValueError("Reserve a reference split for planning")
        if guided and (cfg.rehearsal not in ("paired", "adaptive") or cfg.selective):
            raise ValueError(
                "Guided modes require paired or adaptive rehearsal without selective routing"
            )
        if guided:
            data["scaffold"] = ""
        data["settings"] = opts
        validate(data)
        items = data["discover"]
        pair_ids = [r.get("pair") for r in items]
        if any(pair_ids) and not all(pair_ids):
            raise ValueError("Use consistent practice pair IDs")
        if guided:
            pairs = defaultdict(list)
            for r in items:
                pairs[r.get("pair")].append(r["answer"])
            if not all(pair_ids) or any(
                sorted(x) != ["A", "B"] for x in pairs.values()
            ):
                raise ValueError("Review requires complementary A/B practice pairs")
        gold = {r["prompt"]: r["answer"].strip() for r in items + data["lessons"]}
        if planned:
            for r in self._references:
                if r["prompt"] in gold:
                    raise ValueError("Keep planning references separate")
                gold[r["prompt"]] = r["answer"].strip()
        if verify is None:

            def verify(q, y):
                return gold.get(q) == y

        outside = data.get("unsupported", {})
        job = dict(
            questions=[r["prompt"] for r in items],
            discovery_pairs=pair_ids if all(pair_ids) else None,
            anchors=data["anchors"],
            lessons=data["lessons"],
            validation=data["validation"],
            calibration=data["calibration"],
            scaffold=data.get("scaffold", ""),
            unsupported=outside.get("train"),
            reject_calibration=outside.get("calibration"),
            development=self._development,
        )
        meta = dict(
            task_sha256=self._fingerprint(),
            mode=mode,
            warnings=self.inspect()["warnings"],
            protection=(
                "example" if self._binary and self._binary["demo"] else "provided"
            ),
        )
        if d1 is not None:
            from .d1 import D1Scorer

            reader = D1Scorer(d1)
            scores = reader.score_pairs(
                self._binary["states"],
                self._binary["instruction"],
                dict(zip("AB", self._binary["labels"])),
            )
            meta["reviewer_work"] = reader.work.copy()
            del reader
        if guided and not planned:
            job["guide"] = DecisionGuide(
                (lambda key: pairs[key][0]) if review is None else review,
                budget,
                scores,
                mode,
            )

        def save(name, data):
            write_once(
                dest / name, json.dumps(data, allow_nan=False, indent=2).encode()
            )

        with (
            record_failures(dest) as state,
            Evolve(
                model,
                config=cfg,
                backend=backend,
                device=device,
                max_weight_gb=max_weight_gb,
            ) as e,
        ):
            from .. import __version__
            from .evidence import digest_report

            meta["identity"] = dict(
                version=__version__,
                model=e.profile,
                backend=e.backend,
                seed=cfg.seed,
                mode=mode,
                review_budget=budget if guided else 0,
                steps=cfg.steps,
                rounds=cfg.rounds,
                candidates=cfg.candidates,
            )
            state.update(
                stage="baseline" if baseline else "planning",
                work=e.work,
                identity=meta["identity"],
            )
            if baseline:
                panel = e._sets(data["validation"], set(), panel="validation")
                with e._original():
                    results = e._measure(panel)
                scores = e._report_scores(panel, results, results)
                ready = all(v["correct"] for k, v in scores.items() if k != "target")
                meta["validation"] = scores
                if samples:
                    misses = []
                    for name, rows in sorted(
                        panel.items(), key=lambda pair: pair[0] == "target"
                    ):
                        for i, row in enumerate(rows):
                            if row[2] != results[name][i] and len(misses) < samples:
                                misses.append(
                                    dict(
                                        skill=name,
                                        prompt=data["validation"][name][i]["prompt"],
                                        expected=row[2],
                                        answer=results[name][i],
                                    )
                                )
                    meta["misses"] = misses
                status = "ready" if ready else "missing_baseline"
                summary = dict(
                    **meta,
                    status=status,
                    accepted=False,
                    seconds=perf_counter() - start,
                    work=e.work.copy(),
                )
                save("decision.json", summary)
                return dict(**summary, report=None)
            plan = None
            if planned:
                plan = e.plan_corrections(
                    items, self._references, verify=verify, budget=budget
                )
                policy = PLANS[mode]
                meta["forecast"] = plan.stability(policy)
                meta["alternatives"] = {p: plan.stability(p) for p in PLANS.values()}
                meta["forecast_seconds"] = plan.seconds
                job.update(plan.job(policy))
            state["stage"] = "preflight"
            e.preflight(
                **job,
                tests=data["test"],
                transfer=self._transfer,
                unsupported_test=outside.get("test"),
            )

            def finish(status, report=None):
                summary = dict(
                    **meta,
                    status=status,
                    accepted=status == "accepted",
                    seconds=perf_counter() - start,
                    work=e.work.copy(),
                )
                save("decision.json", summary)
                if report is not None:
                    save("manifest.json", manifest(dest, summary, report))
                return dict(**summary, report=report)

            if check:
                return finish("checked")
            if preview:
                return finish("preview")
            if planned and require_stable and not meta["forecast"]["supported"]:
                return finish("abstained")
            state["stage"] = "fit"
            e.fit(**job, verify=verify, progress=progress)
            state["stage"] = "audit"
            if planned and self._binary:
                from .predictive import _margins, transfer_rows
                import numpy as np

                panel = transfer_rows(
                    e, {"primary": data["validation"]["target"]}, set()
                )["primary"]

                def losses():
                    margins, _ = _margins(e, panel)
                    return np.logaddexp(0, np.logaddexp(-margins[:, 0], -margins[:, 1]))

                with e._original():
                    original = losses()
                realized = original - losses()
                meta["validation_check"] = dict(
                    pairs=len(panel) // 2,
                    mean_gain=float(realized.mean()),
                    harmed=int((realized < 0).sum()),
                    improved=int((realized > 0).sum()),
                    forecast_positive=meta["forecast"]["score"] > 0,
                    retained_positive=bool(realized.mean() > 0),
                )
            report = e.audit(
                data["test"],
                transfer=self._transfer,
                unsupported=outside.get("test"),
                records=True,
                record_context=(
                    (self._binary["primary"], self._groups) if self._binary else None
                ),
            )
            e._report["rsi_identity_sha256"] = digest_report(meta["identity"])
            report = e.report()
            validate_report(report)
            meta.update(self._score(e._records, cfg))
            meta["warnings"] = warnings(self, meta, report)
            meta["learning"] = learning(report)
            meta["reasons"] = report["reasons"].copy()
            meta["promoted_rounds"] = sum(r["promoted"] for r in report["rounds"])
            if planned:
                meta["validation_delta"] = (
                    report["rounds"][-1]["retained"]["target"]["correct"]
                    - report["baseline"]["target"]["correct"]
                )
            state["stage"] = "save"
            e.save_report(dest / "report.json")
            if records:
                e.save_predictions(dest / "predictions.jsonl")
            if not report["accepted"]:
                return finish("blocked", report)
            e.export(dest / "skill.safetensors")
            return finish("accepted", report)
