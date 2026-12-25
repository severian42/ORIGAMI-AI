"""Recount private evidence from a completed run without loading the model."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from .evidence import validate_report
from ..learning.generative import compare, group_examples


def _check(ok):
    if not ok:
        raise ValueError("RSI task, decision, report or private trace disagree")


def _read(path, limit):
    if path.stat().st_size > limit:
        raise ValueError("Oversized RSI evidence")
    return path.read_bytes()


def verify(task, directory):
    folder = Path(directory)
    decision = json.loads(_read(folder / "decision.json", 8000000))
    report = json.loads(_read(folder / "report.json", 8000000))
    cfg = validate_report(report)
    from .receipts import check_metadata, manifest

    receipt = folder / "manifest.json"
    current = (
        "identity" in decision or "rsi_identity_sha256" in report or receipt.exists()
    )
    if current:
        _check(receipt.is_file() and "identity" in decision)
        from .evidence import digest_report

        _check(
            digest_report(json.loads(_read(receipt, 8000000)))
            == digest_report(manifest(folder, decision, report))
        )
    check_metadata(task, decision, report, cfg, _check)
    _check(decision["task_sha256"] == task._fingerprint())
    _check(
        decision["work"] == report["work"]
        and decision["accepted"] is report["accepted"]
    )
    _check(decision["status"] == ("accepted" if report["accepted"] else "blocked"))
    _check(decision["reasons"] == report["reasons"])
    _check((folder / "skill.safetensors").is_file() == report["accepted"])
    if not (folder / "predictions.jsonl").exists():
        raise ValueError("Recount requires a completed run with --records")
    raw = _read(folder / "predictions.jsonl", 256000000)
    _check(sha256(raw).hexdigest() == report["predictions_sha256"])
    rows = [json.loads(s) for s in raw.splitlines()]
    by_panel = defaultdict(list)
    alternate = defaultdict(list)
    for row in rows:
        if row["panel"] == "transfer" and "expected_token" in row:
            alternate[row["layout"]].append(row)
        else:
            by_panel[row["panel"]].append(row)
    primary = task._lesson["test"]
    outside = task._lesson.get("unsupported", {}).get("test", [])
    _check(set(by_panel) == set(primary) | ({"unsupported"} if outside else set()))
    _check(set(report["audit"]) == set(primary))
    for name, prompts in primary.items():
        data = by_panel[name]
        entries = []
        _check(len(prompts) == len(data))
        for q, r in zip(prompts, data):
            _check(
                q["prompt"] == r["prompt"]
                and q["answer"].strip() == r["expected"]
                and q.get("pair") == r["pair"]
            )
            entries.append((None, None, r["expected"], r["pair"]))
            if current and task._binary:
                for side in ("original", "deployed"):
                    _check(r[side + "_stopped"] is (r[side] is not None))
            if name == "target" and task._binary:
                _check(
                    r["layout"] == task._binary["primary"]
                    and task._groups[r["pair"]] == r["group"]
                )

        def grade(field):
            base = [r["original"] for r in data]
            after = [r[field] for r in data]
            stats = compare(entries, after, base)
            unit = [
                dict(
                    panel="target",
                    expected=r["expected"],
                    pair=r["pair"],
                    original=r["original"],
                    deployed=r[field],
                )
                for r in data
                if r["pair"]
            ]
            from .rsi import _ledger

            paired = _ledger(unit, {})
            stats.update(initial_pairs=paired["initial"], lost_pairs=paired["lost"])
            return stats

        _check(grade("deployed") == report["audit"][name])
        if cfg.scoped:
            _check(grade("forced") == report["forced"][name])
            _check(sum(r["routed"] for r in data) == report["routed"][name])
    if outside:
        items = by_panel["unsupported"]
        _check([r["prompt"] for r in items] == outside)
        _check(
            report["unsupported"]
            == dict(
                n=len(items),
                activated=sum(r["routed"] for r in items),
                answered=sum(bool(r["deployed"]) for r in items),
                forced_answers=sum(bool(r["forced"]) for r in items),
            )
        )
    _check(
        set(alternate) == set(task._transfer or {}) == set(report.get("transfer", {}))
    )
    for name, data in alternate.items():
        expected = task._transfer[name]
        groups = group_examples(
            [(None, None, r["answer"], r["pair"]) for r in expected], True
        )
        _check(len(data) == len(expected))
        counts = Counter()
        for j, g in enumerate(groups):
            pair = data[2 * j : 2 * j + 2]
            for order, (i, r) in enumerate(zip(g, pair)):
                _check(
                    r["order"] == order
                    and r["pair"] == expected[i]["pair"]
                    and r["expected"] == expected[i]["answer"]
                )
                if task._binary:
                    _check(r["group"] == task._groups[r["pair"]])
            bits = []
            for side in ("original", "candidate"):
                bits.extend(r[side + "_margin"] > 0 for r in pair)
                bits.extend(
                    r[side + ("_scored_token" if current else "_token")]
                    == r["expected_token"]
                    for r in pair
                )
                if cfg.transfer_guard == "stopped":
                    bits.extend(r[side] == r["expected"] for r in pair)
            counts["".join(str(int(b)) for b in bits)] += 1
        if current and cfg.transfer_guard != "margin":
            from .layouts import emissions

            for row in data:
                for key in ("original", "candidate"):
                    _check(row[key + "_stopped"] is (row[key] is not None))
            _check(emissions(data) == report["transfer"][name]["emission"])
        _check(dict(counts) == report["transfer"][name]["exact"]["patterns"])
    if cfg.format_objective != "off":
        from .invariant import joint_audit

        _check(
            joint_audit(rows, task._transfer, preserve_format=cfg.preserve_format)
            == report["format_audit"]
        )
    for k, v in task._score(rows, cfg).items():
        if current or k != "outputs":
            _check(decision[k] == v)
    return dict(
        integrity="bound" if current else "legacy_unbound",
        status=decision["status"],
        records=len(rows),
        transfer_layouts=len(alternate),
        groups=decision["groups"],
    )
