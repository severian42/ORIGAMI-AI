"""Write an offline, private inspector for a scored transfer study."""

import json, sys
from pathlib import Path
from origami.evolve.nexus import _read, digest

HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-router17'">
<title>NEXUS 1.7 · Receiver audit</title>
<style>
:root{color-scheme:dark;--ink:#f5f4ef;--muted:#abbac8;--edge:#34424c;--mint:#8df0c1;--red:#ffac87}
*{box-sizing:border-box}body{background:#0f161c;color:var(--ink);font:16px/1.5 system-ui;margin:0 auto;padding:30px 4vw;max-width:1360px}
a{color:var(--mint)}header,.tools,.metrics{display:flex;flex-wrap:wrap;gap:10px;align-items:center}header{justify-content:space-between}
h1{font-size:clamp(25px,3.6vw,44px);line-height:1.12;margin:12px 0;letter-spacing:-.04em}
h2{font-size:19px;margin:0 0 14px}p{margin:6px 0 18px}small,label,.muted{font-size:14px;color:var(--muted)}
code,.num,b,.brand{font-family:ui-monospace,monospace;font-variant-numeric:tabular-nums}
.brand{color:var(--mint);font-size:14px;letter-spacing:.08em}
button,select{display:block;font:inherit;padding:10px;color:var(--ink);background:#19242e;border:1px solid var(--edge);border-radius:8px}
button{cursor:pointer}button:hover{border-color:var(--mint)}
label{flex-grow:1}select{width:100%}.metrics{margin:18px 0}.metrics div{border:1px solid var(--edge);padding:14px;border-radius:12px;flex:1;min-width:132px}
b{font-size:25px;display:block}.good{color:var(--mint)}.bad{color:var(--red)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:17px 0}
article{background:#16212a;padding:20px;border-radius:14px;min-width:0}pre{font:16px/1.55 system-ui;white-space:pre-wrap;overflow-wrap:anywhere}
#prompt{padding:15px;background:#0d171e;border-left:2px solid var(--mint);border-radius:5px}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:right;padding:6px 2px;border-bottom:1px solid var(--edge)}
th:first-child,td:first-child{text-align:left}th{color:var(--muted)}.bar{background:#394554;width:100%;height:4px}
.bar span{display:block;height:4px;background:var(--mint)}
#state{margin-left:auto}#detail{font-size:16px}footer{padding:18px 0;border-top:1px solid var(--edge)}
@media(max-width:780px){.grid{grid-template-columns:1fr}article{padding:14px}}
</style>
<header><span class="brand">◩ ORIGAMI / NEXUS 1.7</span><small>Local data · No network · Keep private</small></header>
<h1>When should the answer change?</h1>
<p class="muted">Fallback keeps valid codes and resolves invalid outputs by visible logits. The baseline always uses the same format rule. Four layouts share one question. Select a panel, then step through the original and the intervention.</p>
<div class="tools">
<label>Receiver<select id="model"></select></label><label>Learning data<select id="version"></select></label>
<label>Panel<select id="panel"></select></label><label>Show<select id="filter"></select></label>
</div>
<div class="metrics" id="summary"></div>
<div class="tools"><button id="prev">← Previous</button><button id="next">Next →</button><small id="state"></small></div>
<div class="grid">
<article><h2 id="case"></h2><pre id="prompt"></pre><p id="detail"></p>
<p id="intervention"></p><p class="muted" id="budget"></p><h2>Same input, other choices</h2><table id="rivals"></table></article>
<article><h2>Receiver evidence</h2><p id="rule"></p><table id="table"></table>
<p class="muted">The evidence sign chooses the first (+) or second (−) displayed record. Trust is the fitted estimate for that reading. ★ marks the strongest eligible challenger. Multiple readings can agree and still be wrong.</p></article>
</div>
<footer><small>Panel totals include every layout. No edit is credited for an invalid answer. A failed proposal returns the original. The guard cutoff controls observed risk on development data only. The ambiguous panel has no gold answers.</small></footer>
<script nonce="router17">
"use strict";
const data=__DATA__;
const el=x=>document.getElementById(x);
function add(k,items){for(const [v,n] of items)el(k).add(new Option(n,v))}
add("model",[["smol","SmolLM3-3B"],["qwen","Qwen3-1.7B"]]);
add("version",[["source","Source only"],["warm","With labeled onboarding"],["codes","Two-code fallback · exploratory"],["warm-codes","Onboarded + fallback · exploratory"]]);
add("panel",[["new","All three new tasks"],["copa","COPA · cause and effect"],["paws","PAWS · paraphrase"],["squad","SQuAD · evidence"],["wino","Winogrande · fresh items"],["position","Position control"],["ambiguous","Ambiguity control"]]);
add("filter",[["all","All decisions"],["flag","Challenged"],["fix","Repaired"],["harm","Damaged"],["miss","Missed valid errors"],["invalid","Invalid original"],["valid","Measured"]]);
function text(tag,s,cls){const x=document.createElement(tag);x.textContent=s;if(cls)x.className=cls;return x}
function line(target,arr,head=false,cls=""){const tr=text("tr","",cls);for(const s of arr)tr.append(text(head?"th":"td",s));el(target).append(tr);return tr}
let index=0;
function render(){
const model=el("model").value, which=el("version").value, panel=el("panel").value, filter=el("filter").value;
const pack=data[model][which], total=pack.totals[panel], scored=panel!=="ambiguous";
el("summary").replaceChildren();
for(const [label,n,cls] of [["Prompts",total.n],["Invalid baselines",total.invalid],["Challenged",total.flagged],["Repaired",scored?total.fixes:"—","good"],["Damaged",scored?total.harm:"—","bad"],["Right before → after",scored?total.before+" → "+total.after:"—"]]){
const c=text("div","");c.append(text("small",label),text("b",n,cls));el("summary").append(c)}
const list=pack.rows.filter(r=>(panel==="new"?["copa","paws","squad"].includes(r.task):r.task===panel)&&({all:true,flag:r.flag,fix:scored&&r.old!==r.gold&&r.a===r.gold,harm:scored&&r.old===r.gold&&r.a!==r.gold,miss:scored&&r.valid&&r.old!==r.gold&&r.a!==r.gold,invalid:!r.valid,valid:!!r.readings})[filter]);
for(const k of ["case","prompt","detail","intervention","budget","rule","table","rivals"])el(k).replaceChildren();
if(!list.length){el("state").textContent="No matching decisions";return}
index=(index+list.length)%list.length;
const r=list[index], print=x=>x??"∅";
el("state").textContent=(index+1)+" of "+list.length+" · row "+r.i;
el("case").textContent=r.task.toUpperCase()+" · "+r.case;
el("prompt").textContent=data.prompts[r.i];
el("detail").textContent="Raw "+print(r.raw)+" · Baseline "+print(r.old)+"    →    Returned "+print(r.a)+"    ·    Gold "+print(r.gold);
el("intervention").textContent=r.flag?"Requested "+r.target+" · Raw attempt "+print(r.edited)+" · "+(r.a===r.old?"Rejected":"Committed"):"Preserved · "+r.reason;
el("budget").textContent=r.probes+" probes / "+r.tokens+" tokens"+(r.flag?" · attempted displacement "+(r.delta*100).toFixed(2)+"% of residual norm":"");
line("rivals",["Rule","Returned"],true);
for(const [key,v] of Object.entries(r.others))line("rivals",[key==="single"?pack.single:key,print(v)],false,scored?(v===r.gold?"good":"bad"):"");
el("rule").textContent=r.readings?"Challenge score "+r.score.toFixed(3)+" · requires > "+pack.cut.toFixed(3):"No measurement used for this answer.";
if(r.readings){line("table",["Channel","Evidence","Choice","Trust"],true);
for(const [k,v] of Object.entries(r.readings)){
const tr=line("table",[(k===r.channel?"★ ":"")+k,v.evidence.toFixed(3),v.evidence===0?"—":r.pair[+(v.evidence<0)],v.trust==null?"—":(v.trust*100).toFixed(1)+"%"],false,k===r.channel?"good":"");
if(v.trust!=null){const bar=text("div","","bar"), fill=text("span","");fill.style.width=(100*v.trust)+"%";bar.append(fill);tr.lastChild.append(bar)}}}}
for(const k of ["model","version","panel","filter"])el(k).onchange=()=>{index=0;render()};
el("prev").onclick=()=>{index--;render()};el("next").onclick=()=>{index++;render()};render()
</script></html>"""


def export(root):
    raw = _read(root / "test.json")["rows"]
    data = dict(prompts=[u["prompt"] for u in raw])
    for model in ("smol", "qwen"):
        data[model] = {}
        bank = _read(root / f"{model}-test-bank.json")
        if bank["inputs"] != digest(data["prompts"]):
            raise ValueError("Mismatched records")
        for tag in ("source", "warm", "codes", "warm-codes"):
            key = model + ("-" + tag if tag != "source" else "")
            cfg = _read(
                root / (key + (".json" if tag.endswith("codes") else "-adaptive.json"))
            )
            study = _read(root / f"{key}-results.json")
            if (
                digest(cfg) != study["policy"]
                or digest(raw) != study["inputs"]
                or study["state"] != bank["state"]
            ):
                raise ValueError("Invalid record")
            rows = []
            for i, (r, z) in enumerate(
                zip(study["predictions"], bank["rows"], strict=True)
            ):
                rows.append(
                    dict(
                        i=i,
                        task=r["task"],
                        case=r["case"],
                        old=r["native"],
                        raw=z["native"]["text"],
                        a=r["output"]["adaptive"],
                        valid=r["valid"],
                        gold=r["gold"],
                        readings=r["readings"],
                        score=r["score"],
                        channel=r["channel"],
                        flag=r["flags"]["adaptive"],
                        reason=r["reason"],
                        probes=r["probes"],
                        tokens=r["probe_tokens"],
                        pair=r["pair"],
                        target=r["output"]["direct"],
                        edited=z["edited"]["text"],
                        delta=z["edited"]["relative"],
                        others={
                            k: r["output"][k]
                            for k in (
                                "preserve",
                                "single",
                                "intrinsic",
                                "vote",
                                "stack",
                                "rotation",
                                "direct",
                            )
                        },
                    )
                )
            data[model][tag] = dict(
                rows=rows,
                totals={
                    k: s["totals"]["adaptive"] for k, s in study["summary"].items()
                },
                single=study["single"],
                cut=cfg["threshold"],
            )
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    with (root / "Inspect.html").open("x", encoding="utf-8") as f:
        f.write(HTML.replace("__DATA__", payload))


if __name__ == "__main__":
    export(Path(sys.argv[1]))
