"""Pair-specific diagnosis and private workbench for coding sessions."""

from html import escape
from pathlib import Path

from .experience_book import name, summary
from .investigator import _pack


def diagnose(expected, rival, observed):
    """Compare outputs on identical named cases. No intervention or execution."""
    if type(expected) is not dict or not expected or len(expected) > 4096:
        raise ValueError("Supply one to 4096 paired cases")
    if any(
        type(x) is not dict or x.keys() != expected.keys() for x in (rival, observed)
    ):
        raise ValueError("Pair the same inputs in all three measurements")
    common = []
    different = []
    misses = []
    opposite = True
    for key, y in expected.items():
        name(key)
        truth, other, got = _pack(y), _pack(rival[key]), _pack(observed[key])
        (common if truth == other else different).append(key)
        if truth != got:
            misses.append(key)
        opposite &= got == other
    if set(misses).intersection(common):
        diagnosis = "common_failure"
    elif not different:
        diagnosis = "need_contrast"
    elif not misses:
        diagnosis = "preserve"
    elif opposite:
        diagnosis = "matches_rival"
    else:
        diagnosis = "boundary_failure"
    return dict(
        diagnosis=diagnosis, shared=common, distinguishing=different, errors=misses
    )


def render(path, rows):
    """No script, source code, model replies, SQL or active links in this file."""
    totals = summary(rows)
    head = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>ORIGAMI · Verified task experience</title>
<style>body{background:#f4f5ef;margin:4vw auto;max-width:980px;color:#16333a;width:92%;font:16px/1.5 system-ui;overflow-wrap:anywhere}
header{background:#143a3b;color:#fff;padding:24px;border-radius:15px}small{color:#7de9cd;letter-spacing:.14em}
h1{line-height:1.1;margin:12px 0}details{padding:16px;margin:.6em 0;background:white;border-radius:12px}
summary{cursor:pointer}strong{color:#006048}span{float:right;color:#7d341e}
@media(max-width:620px){span{display:block;float:none}}</style>
<header><small>ORIGAMI / EVOLVE</small><h1>Verified task experience</h1>"""
    cost = totals["totals"]
    text = [
        head,
        f'{totals["active"]} active · {totals["verified"]} admitted / {totals["attempts"]-totals["audits"]} practice attempts · {totals["audit_passed"]} passed / {totals["audits"]-totals["blind_attempts"]} audit cases · {totals["proposed"]} proposed / {totals["blind_attempts"]} blind attempts · {cost["tokens"]} charged tokens · {cost["reads"]} reference reads</header>',
        "<p>Admission reflects the supplied verifier. Recheck on separate cases before deployment. Costs include failed attempts with reported usage.</p>",
    ]
    text.append(
        f'<p>{cost["fresh_calls"]} fresh drafts · {cost["generated_tokens"]} generated tokens · {cost["cache_hits"]} cached drafts · {cost["cached_tokens"]} replayed tokens · {cost["unreported_calls"]} unreported calls · {cost["prediction_batches"]} prediction batches · {cost["units"]} observation units · {cost["legacy_attempts"]} older attempts without a breakdown</p>'
    )
    physical = cost["model_calls"]
    count = str(physical) if physical is not None else "unknown"
    text.append(
        f'<p>{cost["calls"]} draft requests · {cost["candidates"]} usable candidates · physical model calls {count} · {cost["reported_model_calls"]} reported · {cost["host_reads"]} declared host reads ({cost["host_units"]} units, included above) · {cost["unmetered_attempts"]} older attempts without candidate counts</p>'
    )
    if totals["diagnoses"]:
        text.append(
            "<p>Outcomes · "
            + " · ".join(
                f"{escape(reason)} ({count})"
                for reason, count in totals["diagnoses"].items()
            )
            + "</p>"
        )
    for event in rows[1:]:
        label = event["kind"]
        if label == "attempt":
            c = event["cost"]
            title = f'{event["key"]} · {event["status"]}'
            stats = f'{c["tokens"]} tokens · {c["predictions"]} predictions · {c["checks"]} reviews'
            routes = ", ".join(p["route"] for p in event["proposals"])
            detail = f'{event["diagnosis"]} · {routes} · evidence {event["evidence"]}'
            if event["parents"]:
                detail += " · depends on " + ", ".join(event["parents"])
            for q in event.get("observations") or (
                [event["observation"]] if event["observation"] else []
            ):
                detail += f' · {q["key"]} · {q.get("cost",c["units"])} units · history {q["from_history"]}'
            if event.get("expansion"):
                detail += " · candidate review " + escape(event["expansion"]["trigger"])
            if event.get("next_question"):
                nxt = event["next_question"]
                detail += f' · next {nxt["key"]} ({nxt["cost"]} units)'
            if event.get("survivors") and len(event["survivors"]) > 1:
                detail += " · unresolved " + ", ".join(event["survivors"])
        elif label == "proposals":
            title = "Sealed predictions"
            stats = f'{event["size"]} audit attempts'
            detail = (
                "Use the private export and independent references to grade this batch."
            )
        elif label == "retire":
            title = "Withdrawn"
            stats = event["reason"]
            detail = ", ".join(event["retired"])
        else:
            title = event["action"]
            stats = f'{len(event["gained"])} gains · {len(event["lost"])} losses'
            detail = f'Net savings {event["net_saving"]} · {event["evidence"]}'
        text.append(
            f"<details><summary><span>{escape(stats)}</span><strong>{escape(title)}</strong></summary>{escape(detail)}</details>"
        )
    text.append("<p>Journal head · " + escape(totals["head"]) + "</p></html>")
    with Path(path).open("x", encoding="utf-8") as output:
        output.write("".join(text))
    return totals["head"]
