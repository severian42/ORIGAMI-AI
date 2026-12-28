"""Turn a completed private study into an offline, aggregate-only comparison."""

from html import escape
from pathlib import Path
import argparse
from panels import load
from origami.unified.review import write

NAMES = {
    "balanced": "Equal replay",
    "relational": "Relational replay",
    "anchor": "Replay + anchor",
    "engram": "Replay + Engram",
    "predict": "Replay + forecast",
    "full": "Strict controller",
    "no_memory": "Strict without Engram",
    "recovery": "Epoch recovery †",
}
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ORIGAMI · Homeostasis</title><style>
*{box-sizing:border-box}
body{margin:0;padding:clamp(14px,4vw,64px);background:#f5f4ee;color:#112725;font:16px/1.55 system-ui,sans-serif}
main{max-width:1060px;margin:auto}header{background:#142b29;color:#f9f9ed;padding:clamp(18px,4vw,50px);border-radius:22px}
h1{font-size:clamp(30px,5vw,62px);line-height:1.03;margin:.55em 0;letter-spacing:-.05em}
h2{margin-top:2em;letter-spacing:-.035em;line-height:1.15}p{max-width:72ch}header b{color:#aceda1}
code,header b,small{font:600 12px/1.4 ui-monospace,monospace;letter-spacing:.04em}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:12px;margin:15px 0}
article,details,.scroll{background:#fffefa;border:1px solid #ced5cf;border-radius:14px}
article,details{padding:16px}article strong{display:block;font-size:26px}details{margin:8px 0}
summary{font-weight:700;cursor:pointer}a{color:#146557;text-underline-offset:3px}
.scroll{overflow:auto}table{border-collapse:collapse;min-width:100%;font-size:14px;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:12px 14px;white-space:nowrap}th:first-child,td:first-child{text-align:left}
thead{background:#dde8df}td{border-top:1px solid #dae0db}
.yes{color:#0c673e;font-weight:650}.no{color:#a1402a;font-weight:650}
.badge{display:inline-block;background:#e7f4d9;padding:3px 9px;border-radius:8px}
.steps{display:flex;gap:5px;align-items:stretch;max-width:570px}
.steps b{flex:1;min-width:17px;text-align:center;padding:6px 0;background:#c7e8d5;border-radius:5px}
.steps .rollback{background:#facbc2}.steps .repair{background:#fee9b0}
@media print{details{break-inside:avoid}header{color:#142b29}.scroll{overflow:visible}td,th{padding:6px}}
</style><main><header><b>ORIGAMI / EVOLVE 10.2 &nbsp; ◢ &nbsp; QWEN3-4B</b>
<h1>One new skill.<br>Six worth keeping.</h1>
<p>Teach a local assistant to read and change reminders. Check whether it still handles shopping lists, calendars, to-do lists, Python, shipment records and SVG. Then switch off the fast memory.</p></header>"""


def table(head, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{escape(x)}</th>" for x in head)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows
        )
        + "</tbody></table></div>"
    )


def cells(label, x):
    return [
        label,
        x["correct"],
        x["families"],
        x["reminder"],
        x["old_lost"],
        x["gained"],
    ]


def status(ok):
    return '<span class="yes">Pass</span>' if ok else '<span class="no">Blocked</span>'


def render(root, out):
    out.mkdir(mode=0o700, exist_ok=False)
    study = load(root / "summary.json")
    b = study["branches"]
    base = study["parent"]
    auto = load(root / "auto/record.json")
    if auto["result"]["total_work"]["updates"] or not auto["memory"]:
        raise ValueError("Unexpected automatic run")
    fast = b["full"]["fast"]
    cards = [
        ("Parent", base),
        ("Automatic · fast memory", fast),
        ("Strict · retained", b["full"]["retained"]),
        ("Recovery · retained", b["recovery"]["retained"]),
    ]
    page = [PAGE, '<div class="grid">']
    for name, stats in cards:
        page.append(
            f'<article><small>{name}</small><strong>{stats["families"]} / 56</strong>Complete families<br>{stats["old_lost"]} earlier answers lost</article>'
        )
    page.append(
        "</div><h2>What can I keep?</h2><p>Each family needs both opposing answers under both wordings. The panels contain 224 answers, including 192 on earlier skills. A blocked adapter leaves its parent in place.</p>"
    )
    head = [
        "Serving path",
        "Correct / 224",
        "Families / 56",
        "Reminder / 8",
        "Old lost",
        "All gained",
    ]
    rows = [
        cells("Parent", base) + ["—"],
        cells("Parent + memory", fast) + [status(b["full"]["memory_passed"])],
    ]
    for k, label in NAMES.items():
        v = b[k]
        rows.append(cells(label, v["retained"]) + [status(v["passed"])])
    page.append(table(head + ["Internal gates"], rows))
    page.append(
        f'<p>The automatic path chose memory with zero optimizer steps in {auto["seconds"]:.1f} seconds including qualification and outside generation. All other result rows below the memory row use one adapter without memory. A green gate refers to the internal checks only.</p>'
    )
    page.append(
        "<h2>Where did errors move?</h2><p>Open a path to inspect the proposed adapter, including rejected attempts. Net accuracy can hide a lost old answer. Recovery is a single exploratory follow-up to the strict rollback failure.</p>"
    )
    for k, label in NAMES.items():
        row = load(root / k / "record.json")
        r = row["result"]
        write(r, out / (k + ".html"))
        v = b[k]
        proposed = v["proposal"]
        page.append(
            f'<details><summary>{label} · {proposed["correct"]}/224 proposed · {proposed["old_lost"]} earlier answers lost</summary>'
        )
        page.append(
            "<p>" + escape(", ".join(v["reasons"]) or "Adapter qualified") + "</p>"
        )
        page.append(
            table(
                [
                    "Skill",
                    "Parent",
                    "Proposed",
                    "Families",
                    "Gained",
                    "Lost",
                    "New wording",
                ],
                [
                    [
                        escape(task),
                        base["skills"][task]["correct"],
                        s["correct"],
                        s["families"],
                        s["gained"],
                        s["lost"],
                        str(s["unseen"]) + "/16",
                    ]
                    for task, s in proposed["skills"].items()
                ],
            )
        )
        if "combined" in v:
            page.append(
                table(
                    head,
                    [
                        cells("Parent + memory", v["fast"]),
                        cells("Proposal alone", v["proposal"]),
                        cells("Proposal + memory", v["combined"]),
                    ],
                )
            )
            page.append(
                "<p>Proposal plus memory is diagnostic only. No combined export was authorized.</p>"
            )
        if r.get("homeostasis", {}).get("segments"):
            page.append("<h3>Training segments</h3><div class='steps'>")
            for s in r["homeostasis"]["segments"]:
                action = s["choice"]
                color = (
                    "rollback"
                    if action == "revert"
                    else "repair" if action.startswith("restore.") else ""
                )
                page.append(
                    f'<b title="{escape(action)}" class="{color}">{s["step"]}</b>'
                )
            page.append(
                "</div><p>Step numbers mark each decision. Green continued, amber restored one block, coral rolled back.</p>"
            )
        page.append(
            f'<a href="{k}.html">Inspect internal tests and controller decisions</a></details>'
        )
    page.append(
        "<h2>What did it cost?</h2><p>Each training path attempted 36 optimizer steps. Probe and repair work differs. Times include setup, internal verification and outside answers. Cold rechecks are separate.</p>"
    )
    page.append(
        table(
            [
                "Method",
                "Seconds",
                "Fit positions",
                "Decode positions",
                "Alarms",
                "Block trials",
                "Sign TP / FP / FN",
            ],
            [
                [
                    label,
                    round(b[k]["seconds"], 1),
                    b[k]["work"]["fit_positions"],
                    b[k]["work"]["decode_positions"],
                    b[k]["diagnostic"]["alarms"],
                    b[k]["diagnostic"]["repairs_tried"],
                    " / ".join(
                        str(b[k]["diagnostic"]["forecast"].get(x, "–"))
                        for x in ["tp", "fp", "fn"]
                    ),
                ]
                for k, label in NAMES.items()
            ],
        )
    )
    page.append(
        f'<p>Forecast counts concern repeated development margins before repair. {len(study["reloads"])} cold sessions repeated their answers in {study["cold_seconds"]:.1f} seconds.</p>'
    )
    page.append(
        "<h2>Scope</h2><p>One local model, one course order and one seed. The outside set combines fresh CLINC150 training utterances and generated transformations. No public leaderboard score or general guarantee against forgetting. † Recovery was specified after observing training stalls, before outside scoring.</p></main></html>"
    )
    with (out / "index.html").open("x") as f:
        f.write("".join(page))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    render(**vars(cli.parse_args()))
