"""Render a private paired audit into one offline HTML file without prompt or document text."""

from pathlib import Path
import json
from .assessment import paired


def dashboard(reference, candidate, path):
    result = paired(reference, candidate)

    def summary(rep):
        return dict(
            name=rep.policy.name, overall=rep.overall, work=rep.work, skills=rep.skills
        )

    rows = []
    for a, b in zip(reference.items, candidate.items):
        rows.append(
            dict(
                id=a["id"],
                skill=a["skill"],
                group=a["group"],
                before=a["correct"],
                after=b["correct"],
                delta=b["nll"] - a["nll"],
                evidence=b.get("evidence", []),
                stable=b["stable"] if candidate.policy.views > 1 else None,
                drift=b["drift"] if candidate.policy.views > 1 else None,
            )
        )
    payload = dict(
        reference=summary(reference),
        candidate=summary(candidate),
        results=result,
        rows=rows,
    )
    text = (
        json.dumps(payload, ensure_ascii=True, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    with Path(path).open("x", encoding="utf8") as f:
        f.write(PAGE.replace("/*PAYLOAD*/", text))
    return Path(path)


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>ORIGAMI • Paired audit</title>
<style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui;margin:0 auto;max-width:1080px;padding:36px 5vw;background:#f6f5ef;color:#17383a}
header{display:flex;justify-content:space-between;border-bottom:1px solid #bccfc7;letter-spacing:.12em;font-weight:bold;font-size:12px;padding-bottom:15px}
h1{font:normal clamp(32px,6vw,60px)/1.05 Georgia;margin-bottom:18px;letter-spacing:-.045em}h2{font:normal 27px Georgia;margin-top:32px}
.small,p{font-size:14px;max-width:80ch}section{overflow-x:auto;border:1px solid #ccd8cf;border-radius:9px;background:white;margin:12px 0}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:9px 12px;text-align:right;border-bottom:1px solid #e4e8e5;font-size:14px}td:first-child,th:first-child{text-align:left}th{background:#e4ebe4}
.gain{color:#046544;background:#edfaf4}.loss{color:#95340d;background:#fff1e8}
select{padding:7px;border:1px solid #92a9a1;font:inherit;border-radius:6px;background:white;color:inherit;margin-right:14px}
#cases{max-height:510px}#cases th{position:sticky;top:0}#label{padding:17px 20px;background:#183f40;color:#fbfbef;border-radius:8px}
</style>
<header><span>ORIGAMI / 0.3</span> PAIRED AUDIT</header>
<h1>Which answers changed?</h1><div id="label"></div>
<h2>Capability and cost</h2><section id="overall"></section><p id="uncertainty"></p>
<h2>Ability to preserve and change answers</h2>
<section id="details"></section>
<p>Group success requires every variant to pass. Preserved means the prediction stayed the same when its target stayed the same. Responsive means it switched when the target changed. Both checks compare against the first row in each group with identical ordered answer choices. A switch alone need not be correct.</p>
<h2>Individual effects</h2>
<label>Skill <select id="skill"><option value="">All</option></select></label>
<label>Outcome <select id="outcome"><option value="">All</option><option>Rescued</option><option>Damaged</option><option>Kept correct</option><option>Still wrong</option></select></label>
<p id="count"></p><section id="cases"></section>
<p>Negative change in loss is better. Evidence IDs start at zero. Stability and hidden state drift compare rotated choice views where available. A dash indicates a missing comparison. This local report contains case identifiers.</p>
<script>
const x=/*PAYLOAD*/,el=id=>document.getElementById(id),pct=v=>v==null?'—':(100*v).toFixed(1)+'%',f=v=>v==null?'—':v.toFixed(3)
function table(id,head,records){
 const t=document.createElement('table')
 function row(a,header=false){const tr=document.createElement('tr');for(const v of a){const c=document.createElement(header?'th':'td');c.textContent=String(v);tr.append(c)}
 if(a[1]=='Rescued')tr.className='gain';if(a[1]=='Damaged')tr.className='loss';t.append(tr)}
 row(head,true);for(const r of records)row(r);el(id).replaceChildren(t)
}
el('label').textContent=x.reference.name+' → '+x.candidate.name+'   ·   '+x.results.rescues.length+' rescued, '+x.results.damage.length+' damaged'
table('overall',['Policy','Accuracy','Group success','Loss','Positions','Seconds'],[x.reference,x.candidate].map(v=>[v.name,pct(v.overall.accuracy),pct(v.overall.complete),f(v.overall.nll),v.work.padded,f(v.work.total)]))
el('uncertainty').textContent='Change in group success '+(100*x.results.complete_gain).toFixed(1)+' percentage points. Paired 95% interval from '+x.results.ci95.map(v=>(v*100).toFixed(1)).join(' to ')+' across '+x.results.groups+' groups. Times exclude model loading and calibration.'
const skills=Object.keys(x.reference.skills)
table('details',['Task','Cases','Before','After','Group success','Preserved','Responsive'],skills.map(k=>{const a=x.reference.skills[k],b=x.candidate.skills[k];return [k,b.rows,pct(a.accuracy),pct(b.accuracy),pct(b.complete),pct(b.preserved),pct(b.responsive)]}))
for(const s of skills){const t=document.createElement('option');t.value=t.textContent=s;el('skill').append(t)}
function draw(){const rows=[];for(const r of x.rows){const change=r.before?(r.after?'Kept correct':'Damaged'):(r.after?'Rescued':'Still wrong')
 if(el('skill').value&&r.skill!==el('skill').value||el('outcome').value&&change!==el('outcome').value)continue
 rows.push([r.id,change,r.skill,r.group,f(r.delta),r.stable==null?'—':r.stable?'Yes':'No',f(r.drift),r.evidence.join(', ')||'—'])}
 table('cases',['Case','Outcome','Skill','Group','Loss change','Stable','Drift','Evidence'],rows)
 el('count').textContent=rows.length+' of '+x.rows.length+' examples'
}
for(const id of ['skill','outcome'])el(id).addEventListener('change',draw)
draw()
</script></html>"""
