"""Offline, no-script inspection of local learning decisions."""

from collections import Counter
from html import escape

from ..artifacts import write_once
from ..job import _key
from . import ledger, reporting
from .mastery import VIEWS

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>ORIGAMI · Learning report</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#172d39;background:#f7f6ee;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:980px;margin:auto;padding:4vw 18px 80px}header{background:#15333d;color:#fff;padding:clamp(20px,4vw,44px);border-radius:18px}
h1{font-size:clamp(32px,5vw,55px);line-height:1.1;letter-spacing:-.05em;margin:.4em 0}
h2{font-size:24px;letter-spacing:-.03em;margin:1.5em 0 .25em}header b{color:#a1f7d8;letter-spacing:.1em;font-size:13px}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(154px,1fr));gap:12px;margin:14px 0}
article,details{background:#fffefa;border:1px solid #d0d6d2;border-radius:12px;padding:16px}
article strong{display:block;font-size:28px}details{margin:9px 0}summary{cursor:pointer;font-weight:700;overflow-wrap:anywhere}
small{font-size:13px;display:block;font-weight:500;color:#48616d}span{float:right;font-size:13px;padding:3px 8px;background:#ffeadb;color:#883e1d;border-radius:8px}
.good{background:#d5f8ea;color:#105c53}p{max-width:76ch}code{overflow-wrap:anywhere}
table{width:100%;font-size:14px;border-collapse:collapse}
td,th{text-align:right;padding:7px;border-bottom:1px solid #dce4e1}td:first-child,th:first-child{text-align:left}
</style><main>"""

HEADER = PAGE + """<header><b>◩ &nbsp; ORIGAMI / EVOLVE 10</b><h1>What did we keep?</h1>
A route opens only after a measured gain and a successful qualification check.</header>"""


def write(root, path, *, required=None, course=None):
    state, entries = ledger.load(root)
    active = state["active"]
    items = list(entries.values())
    work = sum(row["work"]["updates"] for row in items)
    admitted = sum(len(row["acquisition"]["admitted"]) // 2 for row in items)
    counts = [
        (len(active), "Active skills"),
        (len(items), "Attempts"),
        (admitted, "Verified probe pairs"),
        (work, "Optimizer steps"),
    ]
    cards = "".join(
        f"<article><strong>{n:,}</strong>{label}</article>" for n, label in counts
    )
    text = [HEADER, f"<section>{cards}</section><h2>Decisions by lesson</h2>"]
    text.append(
        "<p>Expand a decision to see which intervention worked in the lab, what happened on held-out requests and whether the change interfered when forced onto protected prompts.</p>"
    )
    if required is not None:
        ready = reporting.coverage(active, entries, required)
        routes = ", ".join(
            f"{escape(k)} · {v['status']}" for k, v in ready["fields"].items()
        )
        text.insert(
            2,
            f"<article><b>Application coverage {ready['available']}/{ready['required']}</b> {routes}</article>",
        )
    if course is not None:
        binding = _key([course.fingerprint, course.versions])
        grid = []
        for revision, event in entries.items():
            if event["run"] != binding:
                continue
            for group, panel in reporting.protection(
                event, course.spec["protected"]
            ).items():
                grid.append(
                    f"<tr><td>{escape(event['skill'])} / {escape(group)}</td><td>{panel['baseline']} of {panel['total']}</td><td>{panel['lost']}</td><td>{'Active' if active.get(event['skill'])==revision else 'Inactive'}</td></tr>"
                )
        text.append(
            '<h2>What if the skill fires on the wrong request?</h2><p>These are deliberate interference tests. Ordinary protected requests use the frozen route. A baseline of zero leaves no correct answer to protect.</p><article style="overflow:auto"><table><thead><tr><th>Skill / old task</th><th>Base correct</th><th>Lost if forced</th><th>Route</th></tr></thead><tbody>'
            + "".join(grid)
            + "</tbody></table></article>"
        )
    for i, (key, event) in enumerate(entries.items(), 1):
        name = escape(event["skill"])
        live = active.get(event["skill"]) == key
        tag = "Active" if live else "Inactive" if event["approved"] else "Blocked"
        cls = "good" if live else ""
        b, c = event["baseline"], event["candidate"]
        label = escape(event["method"])
        typed = Counter(t["credit"] for t in event["acquisition"]["trials"])
        result = (
            ", ".join(f"{escape(k)} {v}" for k, v in sorted(typed.items()))
            or "No diagnostic probes"
        )
        reasons = ", ".join(map(escape, event["reasons"])) or "Passed qualification"
        parent = escape((event["parent"] or "fresh")[:12])
        text.append(
            f"""<details><summary><span class="{cls}">{tag}</span>{i:02d} · {name}
        <small>{label} · {b['correct']} → {c['correct']} correct of {c['n']} · {c['both']} complete pairs of {c['n']//2}</small></summary>
        <p><strong>{reasons}</strong></p><p>{result}. Spent {event['acquisition']['spent']} review units.
        {event['forced_loss']} previously correct protected answers failed under forced use.
        Training parent <code>{parent}</code>.</p>
        <table><thead><tr><th>Round</th><th>Practice pairs</th><th>Dev correct</th><th>Kept</th></tr></thead><tbody>"""
        )
        info = reporting.details(event, state["binding"]["settings"])
        learn, delta = info["learning"], info["transitions"]
        outcome = {None: "Unscored", True: "Pass", False: "Blocked"}
        costs = reporting.costs({key: event})["attempts"][0]
        parents = info["gates"].get("dependencies", {}).get("missing", [])
        checks = []
        for gate, d in info["gates"].items():
            val = "unknown" if d["actual"] is None else str(d["actual"])
            count = val if d["total"] is None else f"{val}/{d['total']}"
            limit = (
                "off" if d["limit"] is None else escape(f"{d['operator']} {d['limit']}")
            )
            checks.append(
                f"<tr><td>{escape(gate)}</td><td>{escape(count)}</td><td>{limit}</td><td>{outcome[d['passed']]}</td></tr>"
            )
        text.insert(
            -1,
            f"""<p>Development · {learn['start']} {learn['initial_dev']} → native {learn['native_dev']} · receiver {learn['receiver_dev']} of {learn['total']}.
        Spent {event['work']['updates']} updates. Kept {len(learn['retained_rounds'])} native rounds.</p>
        <p>Qualification · fixed {delta['fixed']} · lost {delta['lost']} · wrong {delta['wrong']} ({delta['new_wrong']} new) · withheld {delta['withheld']}.
        Inspect pairs {escape(str(delta['problem_pairs']))}. Missing prerequisites {escape(str(parents))}.</p>
        <p>Practice · {costs['practice_attempts']} initial attempts · {costs['retries']} retries · {costs['unretained_updates']} updates in discarded rounds · {costs['lesson_seconds']:.2f} seconds including replay.</p>
        <table><thead><tr><th>Check</th><th>Measured</th><th>Required</th><th>Decision</th></tr></thead><tbody>{''.join(checks)}</tbody></table>""",
        )
        profile = event.get("mastery")
        if profile:
            counts = profile["counts"]
            n = len(profile["families"])
            view = event.get("emphasis")
            focus = "uniform" if view is None else VIEWS[view]
            label = ", ".join(
                f"{name} {counts[name]}/{n}"
                for name in ("wording", "reversal", "irrelevant", "composition")
            )
            text.insert(
                -1,
                f'<article><strong>{escape(name)} · {counts["complete"]}/{n} complete</strong> {label}. Required {profile["required"]}. Rehearsal emphasis {focus}. Previous skills replayed {len(event["replay"])}.</article>',
            )
        for step in event["training"]["rounds"]:
            status = "Yes" if step["promoted"] else "No"
            text.append(
                f"<tr><td>{step['round']}</td><td>{step['archive_pairs']}</td><td>{step['proposed']['correct']}</td><td>{status}</td></tr>"
            )
        text.append(f"""</tbody></table><p>Revision <code>{key}</code></p></details>""")
    text.append(
        "<p>Round decisions refer to the native adapter. The final candidate may be a separate receiver. This offline snapshot counts blocked attempts too. Qualification measures this course only.</p></main></html>"
    )
    return write_once(path, "".join(text).encode())
