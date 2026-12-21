// Calibrate is intentionally separate from manual sweeps. No model operation on input.
let calDraft = structuredClone(DATA.sample);
let calResult = null, calCached = {};
$("calFill").onclick = () => {
  $("calJSON").value=JSON.stringify(calDraft,null,2);
  text("calImportStatus","");
};
// Read locally without laying out a large report in the editor.
$("calOpen").onclick=()=>$("calFile").click();
$("calFile").onchange=async e=>{
  const file=e.target.files[0];
  e.target.value="";
  if(!file) return;
  if(file.size>4194304) return text("calImportStatus","Use a JSON file up to 4 MiB.");
  try {
    const raw=await file.text();
    if(busy || !calLive() || tab!=="calibrate") return;
    importTask(raw);
  } catch {
    text("calImportStatus","Could not read this file.");
  }
};
$("calApply").onclick=()=>importTask($("calJSON").value);
function importTask(raw){
  try {
    const doc=JSON.parse(raw);
    const input=doc.input??doc;
    const ok=s=>typeof s==="string" && s.trim() && s.length<=512 && !s.includes("\r");
    const validList=(l,min,max,fn)=>Array.isArray(l)&&l.length>=min&&l.length<=max&&l.every(fn);
    const pair=r=>validList(r,2,2,ok);
    const labels=rows=>validList(rows,2,8,r=>pair(r)&&input.choices.includes(r[1]));
    if (!pair(input.choices) || input.choices.some(x=>x.includes("\n")) ||
        !validList(input.batch??[],0,64,r=>pair(r)&&input.choices.includes(r[1])) || !ok(input.template) || !ok(input.probe) ||
        !validList(input.pairs,1,6,pair) || !validList(input.protected,1,8,ok) ||
        !labels(input.checks) || !labels(input.confirm) ||
        !validList(input.strengths,1,4,Number.isFinite) || !Number.isFinite(input.max_js))
      throw Error();
    const draft=Object.fromEntries(Object.keys(DATA.sample).map(k=>[k,input[k]]));
    draft.batch??=[];
    draft.min_mass??=0;
    draft.min_margin??=0;
    if(!Number.isFinite(draft.min_mass)||!Number.isFinite(draft.min_margin)) throw Error();
    calDraft=draft;
    clearCal();drawSpec();
    const prior=doc.input && typeof doc.checkpointHint==="string" ? " Previous checkpoint · "+doc.checkpointHint.slice(0,160) : "";
    text("calImportStatus","Loaded. Verify your model and form before running."+prior);
    $("calJSON").value="";
  } catch {
    text("calImportStatus","Check the JSON structure. Use LF line breaks and single-line choices. Show current task for an example.");
  }
};
const calLive = () => $("calSource").value === "live";
const calSpec = () => calLive() ? calDraft : $("calSource").value === "keep" ? DATA.preserve.sample : DATA.sample;
const calModel = () => calLive() ? $("calModel").value : "qwen2.5";
const calData = () => calLive() ? calResult : $("calSource").value === "keep" ? DATA.preserve.result : DATA.calibration;
options("calSource", {pass:"Replay · Edit", keep:"Replay · Preserve", live:"Live · My model"}, DATA.custom && DATA.token ? "live" : "pass");
const aliases=Object.entries(DATA.models).map(([k,name])=>{
  const backend=DATA.aliases[k], ready=DATA.available[backend];
  return {k,label:name+" · "+backend+(ready?"":" · missing backend"),ready};
}).sort((a,b)=>Number(b.ready)-Number(a.ready));
options("calModel", {...Object.fromEntries(aliases.map(x=>[x.k,x.label])), ...(DATA.custom ? {custom:"Custom checkpoint"} : {})},
  DATA.custom ? "custom" : DATA.available.hf ? "qwen2.5" : aliases[0].k);
for (const opt of $("calModel").options) if(aliases.some(x=>x.k===opt.value&&!x.ready)) opt.disabled=true;
if (!DATA.available.hf && !DATA.available.mlx) text("found","Install the hf or apple extra for live inference and restart the Workbench.");
$("calSource").onchange = openCalibration;
$("calModel").onchange = clearCal;
$("findLocal").onclick = () => calRequest("discover");
$("calForm").onsubmit = e => {
  e.preventDefault();
  if (!DATA.token) return dialog(null, true);
  if (calLive() && $("calModel").selectedOptions[0]?.disabled) return text("calStatus","Choose an installed backend or see Quick guide.");
  if (calLive()) return calRequest("run");
  if (!calResult && JSON.stringify(calDraft)===JSON.stringify(DATA.sample)) calDraft=structuredClone(calSpec());
  $("calSource").value = "live";
  openCalibration();
};
function clearCal() {
  calResult = null;
  text("calStatus","");
  calReport();
}
function openCalibration() {
  text("subtitle","Try a change. Protect correct answers. Check it once on fresh cases.");
  $("calLive").hidden = !calLive();
  text("calHint",calLive() ? "Local weights only. Edit the cinema example or replace it with your own task." :
    "Recorded on Qwen2.5 · 0.5B. Compare both replays before trying your own model.");
  text("calRun",calLive() && DATA.token ? "Run calibration" : DATA.token ? "Try my model" : "Live setup");
  text("calStatus","");
  drawSpec();
  calReport();
}
function drawSpec() {
  const spec=calSpec(), own=calLive(), box=$("calInputs");
  box.replaceChildren();
  function group(title,desc,open) {
    const node=el("details");
    node.open=open;
    node.append(el("summary",title),el("p",desc,"calHelp"));
    box.append(node);
    return node;
  }
  function field(parent,key,title,rows=2) {
    const f=el(rows===1?"input":"textarea");
    if (rows>1) f.rows=rows;
    f.value=parent[key];
    f.required=true;
    f.maxLength=parent===spec.choices?40:512;
    f.readOnly=!own;
    f.setAttribute("aria-label",title);
    f.oninput=()=>{
      const old=parent[key];
      parent[key]=f.value;
      if (parent===spec.choices) {
        for (const sel of box.querySelectorAll("select")) {
          sel.options[key].text=JSON.stringify(f.value);
          if (sel.selectedIndex===key) sel.update();
        }
      }
      if (old!==f.value) clearCal();
    };
    return f;
  }
  const goal=group("01   Question & choices","Include {text} once. Each answer must add one token. Keep leading spaces.",true);
  goal.append(field(spec,"template","Question template",4));
  const choice=el("div",null,"calPair");
  choice.append(field(spec.choices,0,"First answer",1),field(spec.choices,1,"Second answer",1));
  goal.append(choice);
  for (const [key,title,desc,min,max] of [
    ["pairs","02   Teach the difference","Before and after. Change one fact per pair.",1,6],
    ["checks","03   Practice cases","Label both outcomes. Try both directions at three layers.",2,8],
    ["confirm","04   Fresh confirmation","Separate examples for one frozen setting. Replace these after tuning.",2,8],
    ["protected","05   Protect other behavior","Exact prompts only. Line breaks and spaces matter. Reject top-token changes or excessive drift.",1,8],
    ...(own?[["batch","06   Evaluate a batch","Optional. Add up to 64 fresh, labeled in-scope cases. These are scored only after selection. Compare the original, a forced cutoff and the guided decision.",0,64]]:[])
  ]) {
    const list=spec[key],g=group(title+" · "+list.length,desc,key==="checks");
    function edit(fn) {
      const opened=[...box.children].map(d=>d.open);
      fn(); clearCal(); drawSpec();
      [...box.children].forEach((d,i)=>d.open=opened[i]);
    }
    list.forEach((pair,i)=>{
      const line=el("div",null,"calPair");
      line.append(key==="protected"?field(list,i,"Protected prompt "+(i+1),3):field(pair,0,key+" "+(i+1)));
      if(key==="pairs") line.append(field(pair,1,"After "+(i+1)));
      if(key==="checks"||key==="confirm"||key==="batch") {
        const sel=el("select");
        sel.setAttribute("aria-label",key+" expected "+(i+1));
        spec.choices.forEach(s=>sel.add(new Option(JSON.stringify(s))));
        sel.selectedIndex=spec.choices.indexOf(pair[1]);
        sel.onchange=sel.update=()=>{pair[1]=spec.choices[sel.selectedIndex];clearCal();};
        line.append(sel);
      }
      if(own && list.length>min) {
        const remove=btn("×",()=>edit(()=>list.splice(i,1)));
        remove.setAttribute("aria-label","Remove "+key+" "+(i+1));
        line.append(remove);
      }
      g.append(line);
    });
    if (own && list.length<max) g.append(btn("+ Add row",()=>edit(()=>list.push(key==="protected"?"":["",key==="pairs"?"":spec.choices[0]]))));
  }
  const probe=group((own?"07":"06")+"   Try a new case","No label needed. Running opts this case and any batch into a confirmed edit.",true);
  probe.append(field(spec,"probe","New case"));
  const settings=group("Search settings · review limits","One to four strengths up to 0.8, separated by commas. Drift in bits from 0 to 1. Review limits apply to practice, confirmation, the batch and the new case. Zero disables each limit. Ties always go to review.",false);
  for(const [k,name] of [["strengths","Strengths"],["max_js","Drift limit"],["min_mass","Minimum combined probability (0–1)"],["min_margin","Minimum absolute logit gap"]]) {
    const label=el("label",name),f=el("input");
    f.required=true; f.readOnly=!own; f.value=String(spec[k]);
    f.oninput=()=>{
      const values=f.value.split(",").map(x=>x.trim()?Number(x):NaN);
      f.setCustomValidity(values.every(Number.isFinite)&&(k==="strengths"||values.length===1)?"":"Enter valid numeric settings.");
      spec[k]=k==="strengths"?values:values[0];
      clearCal();
    };
    label.append(f); settings.append(label);
  }
}
function calReport() {
  const d=calData(), box=$("calOutput");
  box.replaceChildren();
  $("save").hidden=!d;
  if (!d) {
    box.append(icon("badge"),el("h2","What earns an edit?"));
    for (const [title,desc] of [["Fix a mistake","Deliver an extra correct answer after review limits. Keep existing correct answers and avoid new errors."],["Leave the rest alone","Keep protected top tokens and stay inside the drift limit."],["Pass fresh cases","One selected setting gets one confirmation. Any failure keeps the original behavior."]]) {
      box.append(el("h3",title),el("p",desc,"calHelp"));
    }
    box.append(el("p","A pass covers your examples only. Use new confirmation data after each revision.","calHelp"));
    text("cost","Waiting for a local run");
    return;
  }
  const r=d.report, verdict=r.action==="intervene", q=d.decision;
  text("cost", (calLive()?"Live · ":"Replay · ")+d.work.prefills+" prefills · "+d.work.prompt_tokens+" input tokens");
  const reasons={no_served_gain:"No additional correct answer after review limits",lost_served_answer:"Lost a correct answer to review",new_served_error:"A review became an error",confirmed:"The selected edit passed both panels.",no_eligible_trial:"No practice setting passed. Confirmation stayed unused.",protected_drift:"Protected output changed",no_fix:"No improvement",lost_correct_answer:"Lost a correct answer",passed:"Passed"};
  const explain=s=>reasons[s] || "Confirmation failed · "+reasons[s.replace("confirmation_","")];
  box.append(el("span",d.checkpoint.backend+" · "+d.checkpoint.device+" · "+r.trials.length+" trials","label"),
    el("h2",verdict?"Confirmed edit · layer "+r.layer+" · "+r.strength:"Preserve the original","calVerdict"),
    el("p",explain(r.reason),"calHelp"));
  const stages=el("div",null,"calStages");
  for(const [label,value] of [["Practice",r.trials.filter(t=>t.reason==="passed").length+" passed"],["Confirmation",r.confirmation?verdict?"Passed":"Failed":"Skipped"],["Restoration",r.restored?"Exact":"Failed"]]){
    const stage=el("div"); stage.append(el("span",label),el("strong",value)); stages.append(stage);
  }
  box.append(stages);
  const diag=r.diagnostics;
  if (!calLive()) box.append(el("p","Recorded with both review limits at zero.","calHelp"));
  const counts=new Map();
  for(const t of r.trials) counts.set(t.reason,(counts.get(t.reason)||0)+1);
  box.append(el("p",Array.from(counts,([key,n])=>n+" "+explain(key).toLowerCase()).join(" · "),"calHelp"));
  const policy=(v,batch=false)=>{
    const node=el("div",null,"calPolicy");
    const data=[["Original",v.original],...(batch?[["Cutoff¹",v.threshold]]:[]),[batch?"Guided":"Trial",v.guided]];
    node.append(table(["Policy","Right","Wrong","Review"],data.map(([k,x])=>[k,x.correct,x.wrong,x.review])),
      el("p",v.gained+" gained · "+v.lost+" lost ("+v.lost_to_review+" to review) · "+v.new_errors+" new errors","calHelp"));
    if(v.lost || v.new_errors || v.guided.review>v.original.review)
      node.append(el("p","Check coverage and new errors before using this change.","calWarning"));
    return node;
  };
  if(d.batch){
    const b=d.batch;
    box.append(el("h3","Held-out batch · "+b.rows.length+" cases"),policy(b,true),
      el("p","¹ Cutoff forces a choice even on ties. Fitted on practice only. "+b.work.prefills+" batch reads, including both comparisons.","calHelp"));
    if(b.constant.guided)
      box.append(el("p","The guide returned "+JSON.stringify(b.rows[0].guided??"Review")+" for every batch case. Check both classes before relying on it.","calWarning"));
    const classes=el("details");
    classes.append(el("summary","Errors by expected answer"));
    for(const item of b.by_label){
      classes.append(el("p","Expected "+JSON.stringify(item.expected)+" · "+item.guided.total+" cases","calHelp"),
        table(["Policy","Right","Wrong","Review"],[["Original",item.original],["Cutoff",item.threshold],["Guided",item.guided]].map(([k,x])=>[k,x.correct,x.wrong,x.review])));
    }
    box.append(classes);
    const panel=el("details");
    panel.append(el("summary","Inspect batch decisions"));
    b.rows.forEach((v,i)=>{
      const line=el("details");
      line.append(el("summary",(i+1)+" · "+(v.original??"Review")+" → "+(v.guided??"Review")+" · expected "+v.expected),
        el("p",calSpec().batch[i][0],"calQuote"),
        el("p","Cutoff · "+v.threshold+" · "+v.decision.reason+" · "+v.decision.reads+" reads","calHelp"));
      panel.append(line);
    });
    box.append(panel);
  }
  if (diag.practice.constant) box.append(el("p","The unedited model gave the same choice on every practice case. Preserving it keeps this bias.","calWarning"));
  const first=r.trials[0].rows;
  const perClass=r.choices.map(c=>{
    const rows=first.filter(row=>row.expected===c);
    return JSON.stringify(c)+" "+rows.filter(row=>row.baseline.choice===c).length+"/"+rows.length;
  });
  box.append(el("p","Practice before editing · "+perClass.join(" · "),"calHelp"));
  if (q.action==="review") box.append(el("p","Review required · "+(q.reason==="low_mass"?"Both choices together have too little probability.":"The two scores are too close.")+" No answer returned.","calWarning"));
  box.append(el("h3","New case"),el("p",calSpec().probe,"calQuote"));
  const scores=q.scores;
  box.append(el("p","Choice · "+JSON.stringify(q.answer??"Review")+"   /   Unrestricted top token · "+JSON.stringify(scores.top),"calHelp"));
  box.append(table(["Token","Before","Scored","Within pair"],scores.candidates.map((c,i)=>[
    JSON.stringify(c.token),pct(q.baseline.candidates[i].probability),pct(c.probability),pct(c.conditional)])));
  box.append(el("p","Logit gap · "+q.baseline.margin.toFixed(3)+" → "+scores.margin.toFixed(3)+". Before and scored use the full vocabulary. Within pair ignores every other token.","calHelp"));
  const trial=el("select");
  trial.setAttribute("aria-label","Inspect a trial");
  r.trials.forEach(t => {
    let reason = explain(t.reason);
    if (t.reason === "protected_drift") {
      reason = t.protected.some(g => g.flipped) ? "Protected token changed" : "Drift limit exceeded";
    }
    const signed = (t.strength > 0 ? "+" : "") + t.strength;
    trial.add(new Option("L" + t.layer + " · " + signed + " · " + reason));
  });
  trial.selectedIndex=r.selected??r.trials.findIndex(t=>t.serving?.lost || t.reason==="no_served_gain");
  if(trial.selectedIndex<0) trial.selectedIndex=r.trials.reduce((best,t,i)=>t.fixed>r.trials[best].fixed?i:best,0);
  const panel=el("div");
  function details(t,items) {
    const node=el("div");
    const ties=t.rows.filter(row=>row.fixed && row.baseline.choice===null).length;
    node.append(el("p","Raw choices · "+(t.fixed-ties)+" mistakes corrected · "+ties+" ties resolved · "+t.broken+" broken · "+t.correct+"/"+t.rows.length+" right","calHelp"));
    if(t.serving) node.append(el("h4","With review limits"),policy(t.serving));
    t.rows.forEach((row,i)=>{
      const line=el("details");
      line.append(el("summary",(row.fixed?(row.baseline.choice===null?"Tie resolved":"Mistake corrected"):row.broken?"Lost":row.edited.choice===row.expected?"Still correct":"Still wrong")+" · "+(row.baseline.choice||"Tie")+" → "+(row.edited.choice||"Tie")+" · expected "+row.expected),
        el("p",items[i][0],"calQuote"),table(["Token","Before","Trial"],row.edited.candidates.map((c,j)=>[JSON.stringify(c.token),pct(row.baseline.candidates[j].probability),pct(c.probability)])));
      if(t.serving) line.append(el("p","With limits · "+(row.original??"Review")+" → "+(row.guided??"Review"),"calHelp"));
      node.append(line);
    });
    t.protected.forEach((g,i)=>node.append(el("p","Guard "+(i+1)+" · "+JSON.stringify(g.before)+" → "+JSON.stringify(g.after)+" · "+g.js_bits.toFixed(4)+" bits"+(g.flipped?" · top token changed":g.js_bits>r.max_js?" · drift limit exceeded":" · passed"),"calHelp")));
    return node;
  }
  trial.onchange=()=>panel.replaceChildren(details(r.trials[trial.selectedIndex],calSpec().checks));
  trial.onchange();
  box.append(el("h3","Inspect a practice trial"),trial,panel);
  if(r.confirmation) box.append(el("h3","Confirmation · frozen trial "+(r.selected+1)),details(r.confirmation,calSpec().confirm));
  const compare=el("details");
  compare.append(el("summary","Could a simple cutoff work?"),
    el("p","Predict the first option only when the unedited gap exceeds "+diag.cutoff.toPrecision(5)+". Equality goes to the second option, even when the original would review a tie. No review limits apply to this comparator. Fitted on practice only.","calHelp"),
    table(["Cases","Original","Cutoff"],[["Practice",diag.practice],["Confirm",diag.confirmation]].filter(([,d])=>d).map(([n,d])=>[n,d.correct+"/"+d.total,d.cutoff_correct+"/"+d.total])));
  box.append(compare);
  box.append(el("p","These are two-choice decisions. Check the actual case before relying on the answer. JSON exports include your inputs.","calHelp"));
}
async function calRequest(endpoint) {
  if (busy || !DATA.token) return;
  const run=endpoint==="run";
  if (run) clearCal();
  const controls=[...document.querySelectorAll("button:enabled:not(dialog button):not(#guide),input:enabled,textarea:enabled,select:enabled")];
  controls.forEach(c=>c.disabled=true);
  busy=true;
  text("calStatus",run?"Checking local weights and testing both directions…":"Working locally…");
  try {
    const res=await fetch("/"+endpoint,{method:"POST",headers:{"Content-Type":"application/json","X-Origami":DATA.token},
      body:JSON.stringify(run?{model:calModel(),inputs:{calibration:calDraft}}:{})});
    const data=await res.json();
    if(!res.ok) throw Error(data.error||"Reload the Workbench.");
    if(endpoint==="discover") {
      calCached=data;
      const list=$("calModel"), current=list.value;
      list.querySelectorAll("[data-found]").forEach(o=>o.remove());
      for(const [k,v] of Object.entries(data).sort((a,b)=>Number(b[1].installed)-Number(a[1].installed))) {
        const o=new Option(v.name+" · "+v.backend+" · "+(v.size/1e9).toFixed(1)+" GB"+(v.installed?"":" · missing backend"),k);
        o.disabled=!v.installed; o.dataset.found="yes"; list.insertBefore(o,list.querySelector("option:not([data-found])"));
      }
      if([...list.options].some(o=>o.value===current&&!o.disabled)) list.value=current;
      else clearCal();
      text("found",Object.keys(data).length+" candidate setups in the HF and LM Studio caches. Installed backends are listed first. Choose a trusted checkpoint. Loading verifies compatibility.");
    } else {
      $("unload").hidden=!run;
      text("machine",run?$("calModel").selectedOptions[0].text+" loaded":"Model unloaded");
      if(run){calResult=data;calReport();$("calOutput").focus();}
    }
    text("calStatus","");
  } catch(e) {
    if(run){$("unload").hidden=false;text("machine","Check model status");}
    text("calStatus",e.message);
  } finally {
    busy=false;
    controls.forEach(c=>c.disabled=false);
  }
}
$("calPython").onclick=()=>{
  const local=calCached[calModel()],custom=calModel()==="custom";
  const name=local||custom?"/path/to/checkpoint":calModel();
  const backend=local?.backend||(custom?DATA.backend:"auto");
  const js=JSON.stringify;
  const s=calSpec(), prompt=x=>s.template.replace("{text}",()=>x);
  const pairs=s.pairs.map(p=>p.map(prompt)), labels=rows=>rows.map(([t,y])=>[prompt(t),y]);
  const checkpoint=local?"origami.resolve_checkpoint("+js(calModel())+", backend="+js(backend)+")":js(name);
  const batch=s.batch?.length?"    comparison = result.evaluate("+js(labels(s.batch))+", allow_edit=True)\n    for policy in ('original', 'threshold', 'guided'):\n        print(policy, comparison[policy])\n":"";
  dialog("import origami\n\ncheckpoint = "+checkpoint+"\nwith origami.from_pretrained(checkpoint, backend="+js(backend)+") as m:\n"+
    "    result = m.calibrate(\n        pairs="+js(pairs)+",\n        checks="+js(labels(s.checks))+",\n        confirm="+js(labels(s.confirm))+",\n        protected="+js(s.protected)+",\n        choices="+js(s.choices)+",\n        strengths="+js(s.strengths)+", max_js="+js(s.max_js)+",\n        min_mass="+js(s.min_mass)+", min_margin="+js(s.min_margin)+",\n    )\n    print(result.action, result.reason)  # 'intervene' or 'preserve'\n    print(result.predict("+js(prompt(s.probe))+", allow_edit=True))\n"+batch);
  if(local)text("codeTip","Uses the selected local cache entry on this machine. Keep prompts private.");
  if(custom)text("codeTip","Replace the folder placeholder with your trusted local folder.");
};
function exportCalibration(){
  const data={version:DATA.version,checkpointHint:calLive()?$("calModel").selectedOptions[0].text:"Qwen2.5 · 0.5B",source:calLive()?"live":"recorded",model:calModel(),input:calSpec(),result:calData()};
  saveTaskJSON(data,"origami-calibration.json");
}
$("calTask").onclick=()=>saveTaskJSON(calDraft,"origami-task.json");
function saveTaskJSON(data,filename){
  const a=el("a");
  a.download=filename;
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:"application/json"}));
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),3000);
}
