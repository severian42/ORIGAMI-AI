"""Export a local comparison of synthetic trials. Keep the dashboard private."""

from pathlib import Path
import json, sys
from origami.evolve.nexus import _read, digest

PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-order14'">
<title>ORIGAMI · The order test</title>
<style>
:root{color-scheme:light;--ink:#132a2c;--dim:#445d60;--paper:#f6f5ed;--line:#c9d3cc;--blue:#194c73}
*{box-sizing:border-box}body{background:var(--paper);color:var(--ink);font:16px/1.5 system-ui,sans-serif;padding:24px 4vw 60px;margin:auto;max-width:1280px}
header,nav,.pair,.tiles,.bar{display:flex;flex-wrap:wrap;gap:12px;align-items:center}
header{justify-content:space-between;letter-spacing:.1em;font:700 13px monospace;border-bottom:1px solid var(--ink);padding:10px 0 18px}
h1{font:normal clamp(42px,6.4vw,85px)/1.08 Georgia,serif;letter-spacing:-.045em;margin:34px 0 12px}
h2{font:normal 29px Georgia,serif;margin:20px 0 7px}
p{max-width:81ch;margin:7px 0 18px}
select,button{color:var(--ink);font:600 15px system-ui;background:#fffeff;border:1px solid #95a5a5;border-radius:7px;padding:8px;cursor:pointer}
label,small{font:600 13px system-ui;color:var(--dim)}label select{display:block;margin-top:6px;max-width:90vw}
.tiles{margin:18px 0}.tiles>div,.pair>div{flex:1;background:#fffefa;border:1px solid var(--line);border-radius:12px;padding:14px 18px;min-width:170px}
.tiles b{display:block;font:normal 30px/1.42 Georgia,serif}
.pair{margin:16px 0}.pair>div{white-space:pre-line;min-width:250px;font:600 16px/1.7 ui-monospace,monospace;background:#e7edec}
#grid{display:grid;grid-template-columns:repeat(14,1fr);gap:5px;margin:15px 3px}#grid button{font:600 14px monospace;padding:10px 0}
#grid .active{outline:2px solid var(--ink);outline-offset:1px}
.good{color:#14563b;background:#cdf0d9}.bad{color:#922e1d;background:#ffdfce}
.wrap{border:1px solid var(--line);border-radius:10px;overflow:auto}table{border-collapse:collapse;background:white;width:100%}
td,th{padding:10px;font:14px ui-monospace,monospace;text-align:center;border-bottom:1px solid var(--line)}th{background:var(--ink);color:white}td:first-child{text-align:left;font:15px system-ui;min-width:210px}
.bar{justify-content:space-between;margin-top:26px}footer{border-top:1px solid var(--line);margin-top:28px;padding-top:12px;color:var(--dim)}
@media(max-width:720px){#grid{grid-template-columns:repeat(7,1fr)}.tiles>div{min-width:135px}.pair{display:block}.pair>div{font-size:14px;margin:8px 0}}
</style>
<header><span>◩ &nbsp; ORIGAMI / NEXUS 1.4</span><span>LOCAL AUDIT · 28 CASES</span></header>
<h1>Does order matter?</h1>
<p>Reverse two statements without changing a word. A role answer should stay the same. An answer about the first or last name should switch. Each answer below comes from its own prompt.</p>
<nav><label>MODEL AND SEED<select id="family"></select></label><label>INSPECT<select id="method"></select></label><label>COMPARE<select id="ref"></select></label></nav>
<div class="tiles" id="scores"></div>
<h2>Where the answers moved</h2>
<p>Select a case. Each number counts unwanted role flips out of four swaps. Green means fewer flips with no extra invalid answers or loss of correct role answers. Orange flags more flips, more invalid answers or fewer correct role answers. Select a square to inspect all responses.</p>
<div id="grid"></div>
<div class="bar"><h2 id="title"></h2><label>PARTICIPANT ASSIGNMENT<select id="assignment"></select></label></div>
<div class="pair" id="facts"></div>
<div class="wrap"><table><thead><tr><th>Question</th><th>Expected<br>I → II</th><th>Comparison<br>I → II</th><th>Inspected<br>I → II</th><th>Expected change</th></tr></thead><tbody id="answers"></tbody></table></div>
<div class="bar"><h2>Inside the last three blocks</h2><label>TEST INTERVENTION<select id="action"></select></label></div>
<p>Compare the top token before and after an edit to the last prompt state. The margin is the score of the original target minus its competitor. These diagnostic edits use related prompts and never assist normal generation.</p>
<div class="wrap"><table><thead><tr><th>Prompt</th><th>Target</th><th>Native</th><th>Edited</th><th>Native margin</th><th>Edited margin</th></tr></thead><tbody id="moves"></tbody></table></div>
<footer>Each seed sees the same cases. A dash means the response did not finish. Other tokens are shown by number. A correct first token may still be followed by extra text. A response pattern alone cannot identify a model's internal strategy.</footer>
<script nonce="order14">
const data=__DATA__,get=id=>document.getElementById(id),modes={selective:'Selective',ce:'Conventional CE',point:'Pointwise hidden',output:'Output only',fixed:'Fixed weighting',blind:'Blind equalizer',base:'Frozen model'}
function options(id,items){for(const [key,label] of Object.entries(items))get(id).add(new Option(label,key))}
options('family',{'qwen-829':'Qwen3 · 829','qwen-1553':'Qwen3 · 1553','smol-829':'SmolLM3 · 829','smol-1553':'SmolLM3 · 1553'})
options('assignment',{'original':'Original','exchanged':'Names exchanged'})
options('method',modes);options('ref',modes);get('ref').value='ce'
options('action',{reverse:'Exchange order states',rotate:'Exchange control',erase:'Remove position component',position_control:'Removal control',role:'Reverse role interaction',ordinal:'Reverse ordinal interaction',restore:'Restore'})
let chosen=0
const el=(tag,txt,style='')=>{const x=document.createElement(tag);x.textContent=txt;x.className=style;return x}
const run=id=>data.runs[(get(id).value==='base'?get('family').value.split('-')[0]:get('family').value)+'-'+get(id).value]
const cell=(row,txt,cls='')=>row.append(el('td',txt,cls))
function draw(){
 const a=run('method'),b=run('ref'),g=data.events[chosen],j=get('assignment').value==='original'?0:2,grid=get('grid'),scores=get('scores'),answers=get('answers'),moves=get('moves')
 for(const x of [scores,grid,answers,moves,get('facts')])x.replaceChildren()
 for(const [label,key,n] of [['ROLE FLIPS','flips',112],['ALL 8 ROLES','complete',28],['ORDER ANSWERS','order',224],['ALL 16','joint',28],['INVALID ROLES','invalid',224]]){
 const t=el('div','');t.append(el('small',label),el('b',a.profile[key]+' / '+n),el('small','Comparison  '+b.profile[key]));scores.append(t)}
 data.events.forEach((e,i)=>{
 const u=a.profile.by_event,w=b.profile.by_event,v=u.flips[i],r=w.flips[i]
 const worse=v>r||u.invalid[i]>w.invalid[i]||u.role[i]<w.role[i]
 const t=el('button',String(v),(worse?'bad':v<r?'good':'')+(i===chosen?' active':''))
 t.onclick=()=>{chosen=i;draw()};t.title='Case '+(i+1)+' • '+v+' vs '+r+' flips • '+u.role[i]+' vs '+w.role[i]+' correct • '+u.invalid[i]+' vs '+w.invalid[i]+' invalid';t.setAttribute('aria-label',t.title);t.setAttribute('aria-pressed',String(i===chosen));grid.append(t)})
 get('title').textContent='Case '+(chosen+1)+' of 28'
 for(const [k,tag] of [[j,'I'],[j+4,'II']])get('facts').append(el('div',tag+'\n'+g.role[k].prompt.split('\n').slice(0,2).join('\n')))
 for(const [task,t] of [['role',0],['order',1]])for(const i of [j,j+1]){
 const question=g[task][i].prompt.split('\n')[2],row=el('tr','')
 cell(row,question);cell(row,g[task][i].answer+' → '+g[task][i+4].answer)
 for(const system of [b,a]){
 const vs=[i,i+4].map(k=>system[task+'_answers'][8*chosen+k]??'—')
 cell(row,vs.join(' → '),vs.every((v,u)=>v===g[task][i+4*u].answer)?'good':'bad')}
 cell(row,t?'Switch':'Keep');answers.append(row)
 const info=a.details[chosen*2+t],native=info.runs.native,edited=info.runs[get('action').value]
 for(const idx of [i,i+4]){
 const tr=el('tr',''),target=g[task][idx].answer
 const name=token=>token===info.labels[idx]?target:token===info.labels[idx^1]?g[task][idx^1].answer:'#'+token
 cell(tr,(idx<4?'I':'II')+' · '+question.split(' Reply')[0]);cell(tr,target)
 for(const z of [native,edited])cell(tr,name(z.top[idx]),z.correct[idx]?'good':'bad')
 for(const z of [native,edited])cell(tr,z.margin[idx].toFixed(2));moves.append(tr)}
 }
}
for(const id of ['family','method','ref','assignment','action'])get(id).onchange=draw
draw()
</script></html>"""


def export(root):
    s = _read(root / "results.json")
    data = dict(runs={})
    for name in s["runs"]:
        p = root / "audit" / name.split("-")[0]
        inputs = _read(p / "panel.json")["inputs"]
        z = _read(p / (name + ".json"))
        if z["history"] != s["history"] or digest(inputs) != s["inputs"]:
            raise ValueError("Audit mismatch")
        data["events"] = inputs["primary"]
        data["runs"][name] = dict(details=z["details"], **z["predictions"]["primary"])
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    (root / "Order.html").write_text(PAGE.replace("__DATA__", payload), encoding="utf8")


if __name__ == "__main__":
    export(Path(sys.argv[1]))
