"""Local, offline comparison of actual synthetic responses. No external dataset excerpts."""

import json, sys
from pathlib import Path
from origami.evolve.nexus import _read, digest

PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-inspect15'">
<title>ORIGAMI · Where did the answer move?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5ee;color:#172731;font:16px/1.45 system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:4vw 3vw}header{border-top:5px solid #152731;padding-top:1rem;letter-spacing:.14em;font-size:.8rem;font-weight:bold}h1{font-size:clamp(2rem,4.6vw,4rem);line-height:1.04;letter-spacing:-.05em;margin:1.2rem 0}p{max-width:78ch}nav,.row{display:flex;gap:1rem;flex-wrap:wrap;align-items:end}nav{margin:2em 0}label{font-size:.83rem;font-weight:600}select,button{display:block;font:inherit;background:#fff;color:#172731;padding:.68em;border:1px solid #82949b;border-radius:7px;cursor:pointer;margin-top:.32em}button{background:#183b45;color:white;border:0}article{background:#fff;border:1px solid #ced6d1;padding:1.1rem;border-radius:12px;flex:1;min-width:min(100%,310px)}h2{margin:.1em 0;font-size:1.1rem}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:1rem/1.55 ui-monospace,monospace;min-height:9rem}small{color:#53666c}strong{font-size:1.5rem}.ok{color:#10654b}.bad{color:#af321f}#summary{background:#142f3a;color:#f5fffa;border-radius:10px;padding:18px;display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:1rem}#summary small{color:#c4d2d4;display:block}#index{align-self:center}#pair{align-items:stretch}.row{margin:1.1em 0}.track{height:5px;background:#56707a;margin-top:.4rem}.fill{height:5px;background:#86ecd1}#legend{font-size:.92rem;min-height:2.6em}footer{border-top:1px solid #adbdbb;padding-top:1rem;color:#475960}dt{font-size:.85em;color:#516169}dd{margin:0 0 .7em}select{max-width:90vw}
</style>
<main>
<header>ORIGAMI &nbsp; / &nbsp; NEXUS 1.5 &nbsp; + &nbsp; RESPONSE AUDIT</header>
<h1>Where did the answer move?</h1>
<p>Same facts, opposite order. The sender stays the same. The first name changes. Each side was answered separately. The model never saw its partner during correction.</p>
<nav>
<label>Checkpoint<select id="model"></select></label>
<label>Correction<select id="method"></select></label>
<label>Question<select id="task"></select></label>
<label>Pair filter<select id="filter"></select></label>
</nav>
<div id="summary"></div>
<p id="legend"></p>
<div class="row"><button id="prev">← Previous</button><button id="next">Next →</button><span id="index" aria-live="polite"></span></div>
<section class="row" id="pair"></section>
<footer>Every number belongs to one checkpoint. The summary covers the selected question type before pair filtering. Losses count formerly correct individual answers. A switch counts two different valid codes, even on order questions where a switch is appropriate. Margins refer to the first versus second line. They are not probabilities. These are local synthetic cases, with no external benchmark text.</footer>
</main>
<script nonce="inspect15">
'use strict';
const data=__DATA__, $=id=>document.getElementById(id);
const el=(tag,x='',cl='')=>{const e=document.createElement(tag);e.textContent=x;e.className=cl;return e};
const opt=(k,x)=>Object.entries(x).forEach(([key,name])=>$(k).add(new Option(name,key)));
opt('model',Object.fromEntries(Object.keys(data.runs).map(k=>[k,k.replace('qwen','Qwen3').replace('smol','SmolLM3').replace('-stock',' · stock').replace('-ce',' · CE')])));
opt('method',{paired:'One continuation',guarded:'Checked retry',validity:'Malformed only',ridge:'Ordinary ridge',ridge_guarded:'Ridge retry',score:'Logit push',rotate:'Rotated edit',unconditional:'Always push',direct:'Select code directly',invalid_forced:'Restrict invalid only',forced:'Restrict to two codes'});
opt('task',{role:'Role',order:'Position'});
opt('filter',{all:'All pairs',fixed:'Repair with no loss',broken:'Lost a correct answer',split:'Switch → both right',change:'Any change',unresolved:'Still wrong on ≥1'});
let offset=0;
const show=v=>v===null?'[no end]':v===''?'[empty]':v;
function draw(){
const r=data.runs[$('model').value],k=$('method').value,a=r[k],n=r.native,role=$('task').value==='role';
let counts=[0,0,0,0,0,0],list=[];
for(let i=role?0:8;i<data.rows.length;i+=16)for(let t=i;t<i+4;t++){
 const js=[t,t+4], good=(v,j)=>v[j][0]===data.rows[j].answer;
 const switcher=v=>v[t][0]!==v[t+4][0]&&js.every(j=>[data.rows[t].answer,data.rows[t^1].answer].includes(v[j][0]));
 const plus=js.some(j=>good(a,j)&&!good(n,j)),minus=js.some(j=>!good(a,j)&&good(n,j));
 js.forEach(j=>{counts[0]+=good(n,j);counts[1]+=good(a,j);counts[2]+=good(a,j)&&!good(n,j);counts[3]+=good(n,j)&&!good(a,j)});
 counts[4]+=switcher(n);counts[5]+=switcher(a);
 const selected={all:true,fixed:plus&&!minus,broken:minus,split:switcher(n)&&js.every(j=>good(a,j)),change:js.some(j=>a[j][0]!==n[j][0]),unresolved:js.some(j=>!good(a,j))};
 if(selected[$('filter').value])list.push(t)
}
const sum=$('summary');sum.replaceChildren();
['Original / 384','Selected / 384','Fixed answers','Lost answers','Switches before / 192','Switches after / 192'].forEach((x,i)=>{
 const p=el('div'),b=el('div','','track'),f=el('div','','fill');f.style.width=(100*counts[i]/(i<4?384:192))+'%';
 b.append(f);p.append(el('small',x),el('strong',counts[i]),b);sum.append(p)
});
$('legend').textContent=(role?'Look for fewer switches and more correct answers. ':'Order is useful here. The correct answer must change. ')+
 (k==='direct'||k==='forced'||k==='invalid_forced'?'This comparator selects a code outside the decoder.':k==='score'?'This baseline changes final scores.':'The trace shows requested action, dose and accepted displacement.');
const section=$('pair');section.replaceChildren();
if(!list.length){$('index').textContent='No pairs match this filter.';return}
offset=(offset+list.length)%list.length;let t=list[offset];
$('index').textContent='Pair '+(offset+1)+' of '+list.length+' · case '+(1+Math.floor(t/16));
for(const j of [t,t+4]){
 const d=data.rows[j],b=el('article'),ans=a[j],ok=x=>x===d.answer?'ok':'bad';
 b.append(el('h2',j===t?'Original layout':'Reversed layout'),el('pre',d.prompt),el('small','Original  →  Selected  ·  Expected '+d.answer));
 const line=el('div');line.append(el('strong',show(n[j][0]),ok(n[j][0])),el('strong','  →  '),el('strong',show(ans[0]),ok(ans[0])));b.append(line);
 if(ans.length>1)b.append(el('p',ans[1]+' · margin '+ans[2].toFixed(3)+' · dose '+ans[3]),el('small','Applied residual change '+(ans[4]*100).toFixed(2)+'%'));
 section.append(b)
}}
for(const k of ['model','method','task','filter'])$(k).onchange=()=>{offset=0;draw()};
$('next').onclick=()=>{offset++;draw()};$('prev').onclick=()=>{offset--;draw()};draw();
</script></html>"""


def build(root, path):
    panel = _read(root / "inputs.json")
    rows = panel["main"]
    if len(rows) != 768:
        raise ValueError("Expected 48 complete tables")
    out = {"rows": rows, "runs": {}}
    for f in ["results.json", "stock.json"]:
        if not (root / f).exists():
            if f == "results.json":
                raise FileNotFoundError(f)
            continue
        s = _read(root / f)
        if s["inputs"] != digest(panel):
            raise ValueError("Panel mismatch")
        for job, t in s["runs"].items():
            raw = _read(root / "audit" / job / "main.json")
            if raw["inputs"] != s["inputs"]:
                raise ValueError("Layout mismatch")
            dest = out["runs"][job] = {}
            for (
                m
            ) in "native paired guarded validity ridge ridge_guarded score rotate unconditional direct invalid_forced forced".split():
                dest[m] = []
                for a, r in zip(
                    t["main"][m]["answers"], raw["predictions"], strict=True
                ):
                    v = [a]
                    if m in r["actions"]:
                        z = r["actions"][m]
                        accepted = r["bank"][z["branch"]]
                        if a != accepted["text"]:
                            raise ValueError("Answer mismatch")
                        v += [
                            z["action"],
                            z["request"][1],
                            z["request"][0],
                            accepted["relative"],
                        ]
                    dest[m].append(v)
    with path.open("x", encoding="utf-8") as f:
        f.write(
            PAGE.replace(
                "__DATA__",
                json.dumps(out, separators=(",", ":")).replace("<", r"\u003c"),
            )
        )


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
