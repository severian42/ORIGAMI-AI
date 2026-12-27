"""Build a self-contained local event explorer from a recounted study. No model or network access."""

from pathlib import Path
import json, sys
from origami.evolve.nexus import _read, digest

PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-nexus13'">
<title>NEXUS 1.3 · Follow the parcel</title>
<style>
:root{color-scheme:light;--paper:#f7f5ed;--ink:#172925;--green:#086448;--red:#a33924;--line:#ced4ca}
*{box-sizing:border-box}body{margin:auto;padding:30px 5% 70px;max-width:1400px;color:var(--ink);background:var(--paper);font:16px/1.5 system-ui,sans-serif}
header,nav,.tiles,.chooser{display:flex;gap:18px;flex-wrap:wrap;align-items:center}
header{justify-content:space-between;border-bottom:1px solid var(--ink);padding:10px 0 18px;font:700 13px monospace;letter-spacing:.1em}
h1{font:normal clamp(40px,6.4vw,88px)/1 Georgia,serif;letter-spacing:-.045em;margin:34px 0 12px}
h2{font:normal 30px Georgia,serif;margin:24px 0 8px}p{max-width:80ch;margin:8px 0 18px}
nav{justify-content:flex-start;padding:16px 0}select,button{font:600 15px system-ui;border:1px solid #97ada3;background:#fffefb;color:var(--ink);padding:8px;border-radius:6px;cursor:pointer}
label,small{font:600 12px/1.6 system-ui;color:#42554c}label select{display:block;max-width:90vw}
.tiles{align-items:stretch;gap:10px}.tiles>div{background:#fffefa;min-width:160px;border:1px solid var(--line);border-radius:12px;padding:14px 20px;flex:1}
b{font:normal 31px/1.4 Georgia,serif;display:block}#grid{display:grid;gap:4px;grid-template-columns:repeat(14,minmax(0,1fr));margin:15px 3px 18px}
#grid button{padding:8px 2px;font:600 14px monospace}#grid .active{outline:2px solid var(--ink);outline-offset:1px}
.gain{color:#075e49;background:#c9eddb}.loss{color:#912a15;background:#ffddc7}
.wrap{overflow-x:auto;border-radius:10px;border:1px solid var(--line)}
table{width:100%;border-collapse:collapse;background:#fffefa}td,th{padding:10px 11px;text-align:right;font:14px ui-monospace,monospace;border-bottom:1px solid var(--line)}
td:first-child,th:first-child{font:15px/1.35 system-ui;text-align:left;min-width:260px;white-space:pre-line}
th{background:#203e35;color:white;font-weight:bold}tr:nth-child(5) td{border-top:2px solid #243e34}
.chooser{justify-content:space-between}footer{border-top:1px solid var(--line);margin-top:24px;padding-top:12px}
@media(max-width:700px){#grid{grid-template-columns:repeat(7,minmax(0,1fr))}body{padding:14px 4% 42px}header{font-size:11px}.tiles>div{min-width:130px}}
</style>
<header><span>◩ &nbsp; ORIGAMI &nbsp; / &nbsp; NEXUS 1.3</span><span>LOCAL EXPERIMENT &nbsp; • &nbsp; 56 EVENTS</span></header>
<h1>Follow the parcel.</h1>
<p>Two people trade roles. The same delivery gets told in two ways. Can a model answer both questions correctly every time? Compare two saved runs, then change the internal signal and watch how the next token moves.</p>
<nav><label>MODEL & SEED<select id="family"></select></label><label>INSPECT<select id="mode"></select></label><label>COMPARE WITH<select id="ref"></select></label></nav>
<section id="tiles" class="tiles"></section>
<h2>Every delivery</h2>
<p>Each tile shows the number of correct answers out of eight in the inspected run. Green marks gains in the count, orange marks losses. Select a delivery to inspect every answer.</p>
<div id="grid"></div>
<div class="chooser"><h2 id="caption"></h2><label>INTERNAL EDIT<select id="edit"></select></label></div>
<p id="desc"></p>
<div class="wrap"><table><thead><tr><th>What the model saw</th><th>Target</th><th>Compare</th><th>Inspect</th><th>Hidden</th><th>Native</th><th>Edited</th><th>Top token after edit</th></tr></thead><tbody id="answers"></tbody></table></div>
<p id="motion"></p>
<footer><p>Compare and Inspect show independently generated first lines. A dash means no completed line. Hidden measures the intermediate projection. Native and Edited show the final logit gap between the correct and opposite name. Positive favors the target. The top token can be outside both names.</p>
<p>All edits use four related prompts. They are diagnostic and never help ordinary generation. The two layouts share an event. The 56 events use 28 pairs of letters. The guard panel measures 144 specific prior answers.</p></footer>
<script nonce="nexus13">
const data=__PAYLOAD__,get=id=>document.getElementById(id)
const modes={binding:'Binding',ce:'Conventional CE',point:'Pointwise hidden',mean:'Pooled signal',output:'Output only',wrong:'Wrong axis',base:'Frozen model'}
const edits={reverse:'Reverse the interaction',erase:'Erase the interaction',rotate:'Equal-length rotation',transplant:'Transfer from the other layout',restore:'Restore original states'}
function options(id,items){for(const [key,label] of Object.entries(items))get(id).add(new Option(label,key))}
options('family',{'qwen-313':'Qwen3 · 313','qwen-1979':'Qwen3 · 1979','smol-313':'SmolLM3 · 313','smol-1979':'SmolLM3 · 1979'})
options('mode',modes)
options('ref',modes)
get('ref').value='ce'
options('edit',edits)
let selected=0
const element=(tag,txt,style='')=>{const node=document.createElement(tag);node.textContent=txt;node.className=style;return node}
const tone=(a,b)=>a>b?'gain':a<b?'loss':''
const run=id=>data.runs[(get(id).value==='base'?get('family').value.split('-')[0]:get('family').value)+'-'+get(id).value]
function draw(){
const a=run('mode'),b=run('ref'),tiles=get('tiles'),grid=get('grid'),body=get('answers'),method=get('edit').value
tiles.replaceChildren();grid.replaceChildren();body.replaceChildren()
for(const [title,key,n] of [['COMPLETE EVENTS','complete',56],['EXACT ROWS','rows',448],['CORRECT SWAPS','reversals',224],['PRIOR LOSSES','lost',144]]){
 const card=element('div','');card.append(element('small',title),element('b',a[key]+' / '+n),element('small','Comparison   '+b[key]));tiles.append(card)
}
const total=(x,i)=>x.hits.slice(i*8,i*8+8).filter(Boolean).length
data.events.forEach((ev,i)=>{
 const count=total(a,i),button=element('button',String(count),tone(count,total(b,i))+(selected===i?' active':''))
 button.title='Event '+(i+1)+' · '+count+' vs '+total(b,i)
 button.onclick=()=>{selected=i;draw()};grid.append(button)
})
const ev=data.events[selected],d=a.details[selected],edit=d.runs[method],native=d.runs.native
get('caption').textContent='Delivery '+(selected+1)+' of 56'
get('desc').textContent='Frame '+(ev.style+1)+' • '+total(a,selected)+' correct versus '+total(b,selected)+'. Rows 5–8 describe the same transfer with the names mentioned in the opposite order.'
ev.rows.forEach((r,j)=>{
 const row=element('tr',''),k=8*selected+j
 const top=edit.top[j]===d.labels[j]?r.answer:edit.top[j]===d.labels[j^1]?ev.rows[j^1].answer:'Other #'+edit.top[j]
 const cell=(value,style)=>element('td',String(value),style)
 row.append(cell(r.prompt),cell(r.answer),cell(b.answers[k]??'—',b.hits[k]?'gain':'loss'),cell(a.answers[k]??'—',a.hits[k]?'gain':'loss'),cell(d.lens[j].toFixed(2)),cell(native.margin[j].toFixed(2)),cell(edit.margin[j].toFixed(2)),cell(top,top===r.answer?'gain':'loss'));body.append(row)
})
get('motion').textContent=edits[method]+' changed '+native.top.filter((x,j)=>edit.top[j]!==x).length+' of 8 top tokens. The original top token was correct on '+native.correct.filter(Boolean).length+' rows.'
}
for(const id of ['family','mode','ref','edit'])get(id).onchange=draw
draw()
</script></html>"""


def export(root):
    s = _read(root / "results.json")
    out = {"runs": {}}
    for name, metrics in s["results"].items():
        base = root / "audit" / name.split("-")[0]
        panel = _read(base / "panel.json")["panel"]
        r = _read(base / (name + ".json"))
        if digest(panel) != s["panel"] or r["seal"] != s["seal"]:
            raise ValueError("Mismatched records")
        out["events"] = panel["fresh"]
        out["runs"][name] = dict(
            **{k: metrics[k] for k in ("complete", "rows", "reversals")},
            lost=metrics["previous"]["losses"],
            hits=r["fresh"]["hits"],
            answers=r["fresh"]["answers"],
            details=r["details"],
        )
    payload = json.dumps(out, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    (root / "Binding.html").write_text(
        PAGE.replace("__PAYLOAD__", payload), encoding="utf-8"
    )


if __name__ == "__main__":
    export(Path(sys.argv[1]))
