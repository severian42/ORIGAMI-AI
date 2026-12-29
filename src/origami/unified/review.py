"""Aggregate-only review of one consolidation decision."""

from collections import Counter
from html import escape
from ..evolve.artifacts import write_once
from ..evolve.runtime.dashboard import PAGE


def _review_cycle(report):
    cycle = report["homeostasis"]
    mem = cycle["memory"]
    choice = cycle.get("action", "train")
    title = {
        "train": "Train privately",
        "memory": "Use memory if it qualifies",
        "preserve": "Keep the parent",
    }[choice]
    items = [
        "<h2>Relational homeostasis</h2>",
        f"<p>Development decision · {title}. The two exports have separate gates.</p>",
    ]
    if mem is None:
        items.append("<article>Fast memory disabled</article>")
    else:
        verdict = mem["decision"]
        state = "Qualified with parent only" if verdict["passed"] else "Blocked"
        changes = sum(
            a != b
            for k, old in report["before"].items()
            for a, b in zip(old, verdict["answers"][k], strict=True)
        )
        items.append(
            f"<article><b>Fast memory · {state}</b> · {changes} changed audit responses using the original adapter. Read threshold {escape(str(mem['threshold']))}.</article>"
        )
        if verdict["reasons"]:
            items.append(
                "<ul>"
                + "".join(f"<li>{escape(r)}</li>" for r in verdict["reasons"])
                + "</ul>"
            )
    rows = cycle["segments"]
    if not rows:
        return items
    counts = Counter()
    for r in rows:
        counts.update(r.get("confusion", {}))
    items.append("<h3>Private proposals</h3>")
    if counts:
        items.append(
            f"<p>Across repeated development probes, the halfway forecast flagged {counts['tp']} of {counts['tp']+counts['fn']} actual margin sign losses. False alarms {counts['fp']}. Misses {counts['fn']}. This measures provisional updates before repair.</p>"
        )
    if all(r["choice"] == "revert" for r in rows):
        items.append(
            "<article><b>Training stalled.</b> Every segment was rolled back. The original weights survived but the adapter acquired no new skill.</article>"
        )
    items.append(
        "<div style='overflow:auto'><table><tr><th>Step</th><th>Alarm</th><th>Anchor</th><th>Block trials</th><th>Decision</th><th>Probe seconds</th></tr>"
    )
    for r in rows:
        n = sum(k.startswith("restore.") for k in r.get("options", {}))
        alarm = {True: "Yes", False: "No", None: "Off"}[r.get("alarm")]
        items.append(
            f"<tr><td>{r['step']}</td><td>{alarm}</td><td>{r.get('rate','—')}</td><td>{n}</td><td>{escape(r['choice'])}</td><td>{r['seconds']:.2f}</td></tr>"
        )
    items.append("</table></div>")
    if rows[-1].get("blocks"):
        items.append(
            "<h3>Last proposal before block repair</h3><p>Effective adapter distance from the verified parent, before and after anchoring. The proposal may have been discarded.</p>"
        )
        for name, b in sorted(rows[-1]["blocks"].items()):
            items.append(
                f"<article>Block {escape(name)} · {b['before']:.5f} → {b['after']:.5f}</article>"
            )
    return items


def _review_tracking(report):
    """Show every observed state and the selected weights without raw requests."""
    from .tracking import trajectory, probe_work

    track = trajectory(report)
    cost = probe_work(report)
    choice = report["windows"]["selector"]
    title = {
        "relational": "Relational capability",
        "receiver": "Receiver-verified equivalence",
        "global_validation_loss": "Absolute lowest development loss",
        "validation_loss": "Lowest development loss",
        "training_loss": "Lowest training loss",
        "accuracy": "Positive answer margins",
    }[choice]
    items = ["<h2>Relational capability tracking</h2>"]
    if not track:
        return items + ["<p>Training skipped. No checkpoints probed.</p>"]
    chosen = next(row for row in track if row["selected"])
    items.extend(
        [
            f"<article><strong>{title} · step {chosen['step']}</strong>"
            f"{len(track)} candidate states · {cost['examples']:,} example reads including the parent · "
            f"{cost['fit_positions']:,} additional forward positions · {cost['vocab_rows']:,} vocabulary projections.</article>",
            "<p>Each column follows the same requests. A positive margin means the expected token beat every alternative at every tested position under the expected prefix. The audit below checks actual generation.</p>",
            "<p>Green shows earlier positive answers still positive. Blue shows the weakest new skill’s share of complete families. A family requires both opposing requests in both wordings. An outline marks a nomination. A star marks the final candidate.</p>",
        ]
    )
    if "checks_per_step" in report["windows"]:
        from .equivalence import history

        rows = history(report)
        item = next(r for r in rows if r["selected"])
        items[-1] = items[-1].replace(
            "earlier positive answers still positive",
            "estimated retention of actual parent successes",
        )
        items.append(
            f"<article><strong>Receiver checks · {sum(r['checked'] for r in rows):,} answers · {sum(r['decode_positions'] for r in rows):,} decode positions</strong>At the selected step, {item['checked']} checked, {item['equivalent']} changed but valid, {item['old_lost']} earlier answers lost, {item['cleared_alerts']} old alerts cleared. Other rows use margin estimates. These checks cannot certify unseen requests.</article>"
        )
    if not chosen["old_tracked"]:
        items.append(
            "<p><b>No protected successes in the reference observations.</b> Old-skill retention cannot be estimated from these probes.</p>"
        )
    for ep in report["trace"]["rounds"]:
        rows = [r for r in track if r["epoch"] == ep["epoch"]]
        dev = ep["dev"]
        pick = next(r for r in rows if r["nominated"])
        items.append(
            f"<h3>Epoch {ep['epoch']} · step {ep['window']['step']} nominated</h3>"
            f"<p>Tracker estimated {pick['hits']}/{pick['total']} answers and {pick['old_lost']} earlier losses. "
            f"Generation verified {pick['generated_correct']}/{sum(d['n'] for d in dev.values())} answers and {pick['generated_old_lost']} earlier losses.</p>"
            '<div style="overflow:auto"><div style="display:flex;gap:4px;min-width:max-content;padding:6px">'
        )
        for row in rows:
            kept = row["old_tracked"] - row["old_lost"]
            total = row["old_tracked"]
            kept_label = f"{kept}/{total}" if total else "n/a"
            outline = "2px solid #15333d" if row["nominated"] else "1px solid #d4deda"
            star = " ★" if row["selected"] else ""
            items.append(
                f'<div style="text-align:center;font-size:13px;min-width:63px;padding:7px 4px;border:{outline};border-radius:8px">'
                f'<b>{row["step"]}{star}</b><div style="background:#d8f1e7;color:#124f40;padding:5px 1px">{kept_label}</div>'
                f'<div style="background:#dfebff;color:#173b6d;padding:5px 1px">{row["weakest_new"]:.0%}</div></div>'
            )
        items.append("</div></div>")
    items.append(
        '<details><summary>Compare all observations</summary><div style="overflow:auto"><table>'
        "<tr><th>Step</th><th>Estimated old losses</th><th>Estimated correct</th><th>Families</th><th>Old margin reserve</th><th>Dev loss</th><th>Training loss</th></tr>"
    )
    for row in track:
        items.append(
            f"<tr><td>{row['step']}</td><td>{row['old_lost']}</td><td>{row['hits']}/{row['total']}</td>"
            f"<td>{row['complete']}/{row['total']//4}</td><td>{row['reserve']:.1%}</td>"
            f"<td>{row['validation_loss']:.5f}</td><td>{row['training_loss']:.5f}</td></tr>"
        )
    items.append("</table></div></details>")
    return items


def _review_windows(report):
    from .windows import history

    rows = history(report)
    if not rows:
        return [
            "<h2>Checkpoint capture</h2><p>Training was skipped. There is no new checkpoint.</p>"
        ]
    chosen = next(r for r in rows if r["selected"])
    details = {
        "epoch": "Epoch boundary",
        "fallback": "No eligible interior state",
        "lowest_loss": "Lowest mean training loss",
        "development_probe": "Existing development probe",
        "paired_support": "Support for opposing answers",
    }
    verdict = "Qualified" if report["passed"] else "Blocked"
    items = [
        f"<h2>Adaptive consolidation windows</h2><article><strong>Step {chosen['step']} · {verdict}</strong>"
        f"Selected from {len(rows)} development checks and {rows[-1]['end']} optimizer steps. "
        "The selected checkpoint alone enters the independent adapter audit.</article>",
        "<p>Each row shows the state checked and where training resumed. Earlier losses here count development answers.</p>",
        "<div style='overflow:auto'><table><tr><th>Epoch</th><th>Check step</th><th>Resume at</th><th>Reason</th><th>Correct</th><th>Lost</th></tr>",
    ]
    for row in rows:
        mark = " ✓" if row["selected"] else ""
        items.append(
            f"<tr><td>{row['epoch']}{mark}</td><td>{row['step']}</td><td>{row['end']}</td>"
            f"<td>{details[row['reason']]}</td><td>{row['correct']}/{row['total']}</td><td>{row['lost']}</td></tr>"
        )
    items.append(
        "</table></div><details><summary>Inspect training signals</summary><p>"
        "Minimum correct-token probability under the expected prefix, over both directions in the next teaching batch. Each step sees different examples. The dashed line marks 50%. A dot marks a nomination. An epoch boundary has no following batch inside that epoch.</p>"
    )
    for e in report["trace"]["rounds"]:
        w = e["window"]
        data = w["readings"]
        if not data:
            continue
        end = rows[e["epoch"] - 1]["end"]
        start = end - len(data)

        def x(i):
            return 22 + 536 * i / len(data)

        items.append(
            f'<p>Epoch {e["epoch"]} · steps {start}–{end} · teal for previous skills · orange for new</p>'
        )
        items.append(
            '<svg viewBox="0 0 580 138" role="img" aria-label="Minimum support across teaching tokens by optimizer step"><path d="M22 69H558" stroke="#667677" stroke-dasharray="4 4"/>'
        )
        for name, color in (("old", "#087968"), ("new", "#bc4e1b")):
            points = " ".join(
                f"{x(i):.1f},{124-110*v[name]:.1f}" for i, v in enumerate(data)
            )
            items.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.8"/>'
            )
        items.append(
            f'<circle cx="{x(w["step"]-start):.1f}" cy="69" r="5" fill="#182037"/></svg>'
        )
    items.append("</details>")
    return items


def write(report, path):
    verdict = (
        "Qualified for this panel" if report["passed"] else "Previous adapter retained"
    )
    items = [
        PAGE,
        f"<header><b>ORIGAMI / ONE ADAPTER</b><h1>{verdict}</h1>All tasks use the same weights. The named skills remain available separately.</header>",
    ]
    tasks = report["scores"]
    cards = [
        (sum(s["gained"] for s in tasks.values()), "New correct answers"),
        (sum(s["lost"] for s in tasks.values()), "Earlier answers lost"),
        (sum(report["replayed"].values()), "Verified pairs replayed"),
        (report["total_work"]["updates"], "Optimizer steps"),
    ]
    items.append(
        "<section>"
        + "".join(
            f"<article><strong>{v}</strong>{label}</article>" for v, label in cards
        )
        + "</section>"
    )
    if "windows" in report:
        if "selector" in report["windows"]:
            items.extend(_review_tracking(report))
        else:
            items.extend(_review_windows(report))
    if "homeostasis" in report:
        items.extend(_review_cycle(report))
    if report["reasons"] and report["epochs"]:
        items.append(
            "<h2>Why the update stopped</h2><ul>"
            + "".join(f"<li>{escape(r)}</li>" for r in report["reasons"])
            + "</ul>"
        )
    if not report["epochs"]:
        items.append("<h2>Existing adapter without memory</h2>")
    else:
        items.append(
            "<h2>What changed on the audit?</h2><p>Every number below measures the proposed weights, even after a rejection. A complete pair requires both opposing answers.</p>"
        )
    for title, panel in [
        ("Previous shared weights", tasks),
        ("Named skills", report["routes"]),
        ("Protected answers against base", report["guards"]),
        ("Protected answers against prior", report["prior_guards"]),
    ]:
        items.append(
            f"<h3>{title}</h3><div style='overflow:auto'><table><tr><th>Task</th><th>Before</th><th>After</th><th>Gained</th><th>Lost</th><th>Pairs after</th></tr>"
        )
        for name, s in sorted(panel.items()):
            pairs = f"{s['pairs_after']}/{s['n']//2}" if name in tasks else "—"
            items.append(
                f"<tr><td>{escape(name)}</td><td>{s['before']}/{s['n']}</td><td>{s['after']}/{s['n']}</td><td>{s['gained']}</td><td>{s['lost']}</td><td>{pairs}</td></tr>"
            )
        items.append("</table></div>")
    extra = report.get("transfer")
    if extra:
        items.append(
            "<h2>Did it transfer?</h2><p>A family needs both answers under both presentations. Lost answers count prior successes from either the shared adapter or a named skill, once per prompt.</p>"
        )
        for k, v in sorted(extra["scores"].items()):
            items.append(
                f"<article>{escape(k)} · {v['before']} → {v['after']} of {v['total']} families · {v['lost']} earlier answers lost</article>"
            )
    if not report["epochs"]:
        items.append(
            f"<p>All adapter scores above refer to the unchanged parent. Verification took {report['elapsed']:.1f} seconds. No optimizer steps or new weights.</p></main></html>"
        )
        return write_once(path, "".join(items).encode())
    items.append(
        "<h2>How the checkpoint was chosen</h2><p>Development scores prioritize fewer lost answers, then performance on the weakest skill and finally the average across skills. The audit never selects another checkpoint.</p>"
    )
    for name, trace in {
        report["selected_start"]: report["trace"],
        **report["alternatives"],
    }.items():
        items.append(f"<article><b>{escape(name)}</b> · epoch {trace['selected']}")
        if name == report["selected_start"]:
            items.append(" · selected for audit")
        for row in trace["rounds"]:
            answers = sum(s["after"] for s in row["dev"].values())
            n = sum(s["n"] for s in row["dev"].values())
            lost = sum(s["lost"] for s in row["dev"].values())
            items.append(
                f"<p>Epoch {row['epoch']} · {answers}/{n} correct · {lost} lost</p>"
            )
        items.append("</article>")
    items.append(
        f"<p>{escape(report['policy'])} · {report['elapsed']:.1f} seconds including optional probes. A pass covers only the examples checked.</p></main></html>"
    )
    return write_once(path, "".join(items).encode())
