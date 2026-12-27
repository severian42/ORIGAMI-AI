"""Create a self-contained visual audit from measured synthetic prompts only."""

from pathlib import Path
import sys, json
from origami.evolve.nexus import _read, digest
from origami.evolve.intrinsic_verify import _views, _trace

PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline';script-src 'nonce-nexus16'">
<title>NEXUS 1.6 · Evidence before intervention</title>
<style>
:root{font:16px/1.5 system-ui,sans-serif;color:#162b36;background:#f4f2e9;--ink:#152e3b;--mint:#057963;--rust:#be422c}
body{margin:0}main{margin:0 auto;max-width:1060px;padding:4%}header{border-top:5px solid var(--ink);padding-top:12px;letter-spacing:.15em;font-size:.8rem;font-weight:bold}
h1{font-size:clamp(2rem,5vw,3.8rem);line-height:1;letter-spacing:-.05em;margin:.6em 0 .3em}p{max-width:75ch}
.row{display:flex;gap:1em;flex-wrap:wrap;align-items:center;margin:1.2em 0}label{font-size:.78rem;font-weight:bold}select,button{display:block;margin-top:4px;border:1px solid #a0b2aa;border-radius:7px;padding:.65em;font-size:1rem;background:white;color:var(--ink)}
button{background:#15333d;color:white;cursor:pointer}#stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:1em;background:var(--ink);color:#cbe9dc;border-radius:14px;padding:1.25em}
strong{display:block;font-size:1.7rem}article{flex:1;background:white;min-width:min(100%,328px);border-radius:12px;padding:1.2em;border:1px solid #d6d9d3;box-sizing:border-box}h2{margin:0;font-size:1.12rem}pre{white-space:pre-wrap;font-size:.94rem;line-height:1.55;min-height:8em}#details{align-items:stretch}
.small,small{font-size:.85rem;color:#485b65}.positive{color:var(--mint)}.negative{color:var(--rust)}
.track{background:#f4f4f1;height:12px;position:relative}.bar{height:100%;position:absolute}.value{display:flex;justify-content:space-between;margin:.6em 0 .25em;font-size:.89rem}
#trace{font-size:.94em}footer{border-top:1px solid #aab6b1;padding:1em 0}
</style><main><header>ORIGAMI &nbsp; / &nbsp; NEXUS 1.6 &nbsp; / &nbsp; RESPONSE INSPECTOR</header>
<h1>Should the model change its mind?</h1>
<p>Start with the model’s original answer. Check what happens to the evidence when the labels, display order and question change. Every example below comes from the recorded run.</p>
<section id="stats"></section><div class="row">
<label>Receiver<select id="model"></select></label><label>Decision rule<select id="method"></select></label><label>Examples<select id="panel"></select></label><label>Show<select id="filter"></select></label></div>
<div class="row"><button id="prev">← Previous</button><button id="next">Next →</button><span id="index" aria-live="polite"></span></div>
<div class="row" id="details"></div>
<p class="small">Summary counts cover the selected panel before filtering. Only originally valid outputs can change. “Both qualify” is a preservation control, so an edit is a warning and there is no unique gold label. The position guard uses an explicit vocabulary. WinoGrande text stays out of this viewer.</p>
<footer>For the intrinsic rule, a positive contrast supports the first record. A negative one supports the second. Scale differs between measurements. The regression and pooling controls use different decision rules. A successful edit shows that the decoder followed the request. The gold label is checked separately.</footer></main>
<script nonce="nexus16">
'use strict';
const dataset=__DATA__, $=s=>document.getElementById(s);
function el(tag,t='',c=''){const e=document.createElement(tag);e.className=c;e.textContent=t;return e}
function opts(id,t){Object.entries(t).forEach(([v,n])=>$(id).add(new Option(n,v)))}
opts('model',{qwen:'Qwen3-1.7B',smol:'SmolLM3-3B'});
opts('method',{intrinsic:'Intrinsic verifier',ridge:'Ridge on measurements',pooled:'Thresholded pooling',no_support:'No likelihood check',no_reread:'No shorter reread',direct:'Direct substitution',rotate:'Rotated edit',legacy:'NEXUS 1.5',ungated:'Always pool'});
opts('panel',{role:'All roles',simple:'Plain statements',new:'New wording',decoy:'Distracting role',ambiguous:'Both qualify',position:'Line order'});
opts('filter',{fixed:'Repairs',lost:'Lost answers',proposed:'Flagged',stable:'Preserved',invalid:'Invalid native output',all:'All observations'});
function fmt(x){return x===null?'[unterminated]':x===''?'[empty]':x}
let cursor=0;
function render(){
const k=$('method').value,p=$('panel').value,f=$('filter').value,rows=dataset[$('model').value];
const list=[],counts=[0,0,0,0,0,0];
for(const r of rows){
if(!(p==='role'?['simple','new','decoy'].includes(r.task):p===r.task))continue;
const [vote,result]=r.methods[k], correct=r.gold!==null&&r.gold===r.old, changed=r.valid&&r.old!==result,issue=r.valid&&vote!==null&&vote!==r.old;
const repair=changed&&r.gold===result,loss=changed&&correct;
counts[0]++;counts[1]+=r.valid;counts[2]+=issue;counts[3]+=repair;counts[4]+=loss;counts[5]+=changed;
if({all:true,fixed:repair,lost:loss,proposed:issue,stable:!changed&&r.valid,invalid:!r.valid}[f])list.push(r)
}
const stats=$('stats');stats.replaceChildren();
['Prompts','Valid originals','Flagged','Repaired','Lost','Changed'].forEach((n,i)=>{const item=el('div',n);item.append(el('strong',counts[i]));stats.append(item)});
const box=$('details');box.replaceChildren();
if(!list.length){$('index').textContent='No matching cases. Try another filter.';return}
cursor=(cursor+list.length)%list.length;const r=list[cursor];
$('index').textContent=(cursor+1)+' of '+list.length+' · row '+r.i+' · '+r.task;
const [vote,answer,why]=r.methods[k],a=el('article'),b=el('article');
a.append(el('h2','One input'),el('pre',r.prompt),el('small','Original → Final · Expected '+(r.gold??'either')));
a.append(el('strong',fmt(r.old)+' → '+fmt(answer),r.gold===null?'':answer===r.gold?'positive':'negative'));
a.append(el('p','Decision: '+why.replaceAll('_',' ')+'.'),el('p','Requested code: '+(vote??'none')+'.'));
if(vote&&vote!==r.old&&k!=='direct')a.append(el('small','Candidate decoded: '+fmt(k==='rotate'?r.rot:r.edit)+' · residual displacement '+(100*(k==='rotate'?r.rnorm:r.norm)).toFixed(2)+'%'));
b.append(el('h2','Evidence for first vs. second record'),el('p','← '+r.pair[1]+'  ·  zero  ·  '+r.pair[0]+' →','small'));
const vals=[...r.relation.map(u=>u[3]),r.forward,r.reverse];
const max=Math.max(1,...vals.map(Math.abs));
['Codes · question contrast','Names · question contrast','Fact predicts question','Question predicts fact'].forEach((n,i)=>{
const v=vals[i],line=el('div','','value');line.append(el('span',n),el('b',(v>0?'+':'')+v.toFixed(3)));
const track=el('div','','track'),bar=el('div','','bar'),w=Math.abs(v)/max*50;
bar.style.left=(v<0?50-w:50)+'%';bar.style.width=w+'%';bar.style.background=v<0?'#8b5acc':'#057963';track.append(bar);b.append(line,track)});
b.append(el('p','Remaining blocks: 6 → 3 → 1 → 0','small'));
r.relation.forEach((u,i)=>b.append(el('div',(i?'Names  ':'Codes  ')+u.map(v=>v.toFixed(2)).join(' → '),'small')));
b.append(el('p','Intrinsic margin '+r.score.toFixed(3)+' · threshold '+r.limit.toFixed(3)+(r.core===null?'':' · shorter reading '+r.core.toFixed(3)),'small'));
box.append(a,b)
}
for(const id of ['method','panel','filter','model'])$(id).onchange=()=>{cursor=0;render()};
$('next').onclick=()=>{cursor++;render()};$('prev').onclick=()=>{cursor--;render()};render();
</script></html>"""


def build(root, output):
    data = {}
    panel = _read(root / "challenge.json")["rows"]
    for m in ("qwen", "smol"):
        raw = _read(root / f"{m}-evaluation.json")
        results = _read(root / f"{m}-results.json")
        cfg = _read(root / f"{m}-policy.json")
        if raw["inputs"] != digest(panel) or results["policy"] != digest(cfg):
            raise ValueError("Mixed results")
        out = []
        for i, (u, r, v) in enumerate(
            zip(panel, raw["rows"], results["predictions"], strict=True)
        ):
            if u["task"] == "external":
                continue
            plan = _views(u["prompt"])
            trace = _trace(plan, r)
            item = {}
            for method in (
                "intrinsic",
                "ridge",
                "pooled",
                "no_support",
                "no_reread",
                "direct",
                "rotate",
                "legacy",
                "ungated",
            ):
                item[method] = (
                    [v["proposal"][method], v["answer"][method], v["status"][method]]
                    if v["valid"]
                    else [None, v["native"], "uncorrected_format"]
                )
            out.append(
                dict(
                    i=i,
                    prompt=u["prompt"],
                    task=u["task"],
                    gold=u["answer"],
                    old=v["native"],
                    pair=plan["pair"],
                    valid=v["valid"],
                    methods=item,
                    score=v["score"]["intrinsic"],
                    core=v["short"]["intrinsic"] if v["short"] else None,
                    limit=cfg["settings"]["intrinsic"]["threshold"],
                    relation=trace["relation"],
                    forward=trace["question_given_fact"],
                    reverse=trace["fact_given_question"],
                    edit=r["edited"]["text"],
                    rot=r["rotation"]["text"],
                    norm=r["edited"]["relative"],
                    rnorm=r["rotation"]["relative"],
                )
            )
        data[m] = out
    with output.open("x", encoding="utf-8") as f:
        f.write(
            PAGE.replace(
                "__DATA__",
                json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
                    "<", r"\u003c"
                ),
            )
        )


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
