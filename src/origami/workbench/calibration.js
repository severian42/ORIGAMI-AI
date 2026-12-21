// Calibrate is intentionally separate from manual sweeps. No model operation on input.
let calDraft = structuredClone(DATA.sample);
let calResult = null, calCached = {};
$("calFill").onclick = () => {
  $("calJSON").value=JSON.stringify(calDraft,null,2);
  text("calImportStatus","");
};
$("calApply").onclick = () => {
  try {
    const doc=JSON.parse($("calJSON").value);
    const input=doc.input??doc;
    const ok=s=>typeof s==="string" && s.trim() && s.length<=512;
    const validList=(l,min,max,fn)=>Array.isArray(l)&&l.length>=min&&l.length<=max&&l.every(fn);
    const pair=r=>validList(r,2,2,ok);
    const labels=rows=>validList(rows,2,8,r=>pair(r)&&input.choices.includes(r[1]));
    if (!pair(input.choices) || !ok(input.template) || !ok(input.probe) ||
        !validList(input.pairs,1,6,pair) || !validList(input.protected,1,8,ok) ||
        !labels(input.checks) || !labels(input.confirm) ||
        !validList(input.strengths,1,4,Number.isFinite) || !Number.isFinite(input.max_js))
      throw Error();
    const draft=Object.fromEntries(Object.keys(DATA.sample).map(k=>[k,input[k]]));
    draft.min_mass??=0;
    draft.min_margin??=0;
    if(!Number.isFinite(draft.min_mass)||!Number.isFinite(draft.min_margin)) throw Error();
    calDraft=draft;
    clearCal();drawSpec();
    text("calImportStatus","Loaded. Check the form before running.");
    $("calJSON").value="";
  } catch {
    text("calImportStatus","Check the JSON structure. Show current task for an example.");
  }
};
const calLive = () => $("calSource").value === "live";
const calSpec = () => calLive() ? calDraft : $("calSource").value === "keep" ? DATA.preserve.sample : DATA.sample;
const calModel = () => calLive() ? $("calModel").value : "qwen2.5";
const calData = () => calLive() ? calResult : $("calSource").value === "keep" ? DATA.preserve.result : DATA.calibration;
options("calSource", {pass:"Replay · Edit", keep:"Replay · Preserve", live:"Live · My model"}, DATA.custom && DATA.token ? "live" : "pass");
options("calModel", {...DATA.models, ...(DATA.custom ? {custom:"Custom checkpoint"} : {})}, DATA.custom ? "custom" : "qwen2.5");
$("calSource").onchange = openCalibration;
$("calModel").onchange = clearCal;
$("findLocal").onclick = () => calRequest("discover");
$("calForm").onsubmit = e => {
  e.preventDefault();
  if (!DATA.token) return dialog(null, true);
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
    ["protected","05   Protect other behavior","Standalone prompts. Reject changes to the top token or excessive drift.",1,8]
  ]) {
    const list=spec[key],g=group(title+" · "+list.length,desc,key==="checks");
    function edit(fn) {
      const opened=[...box.children].map(d=>d.open);
      fn(); clearCal(); drawSpec();
      [...box.children].forEach((d,i)=>d.open=opened[i]);
    }
    list.forEach((pair,i)=>{
      const line=el("div",null,"calPair");
      line.append(key==="protected"?field(list,i,"Protected prompt "+(i+1),1):field(pair,0,key+" "+(i+1)));
      if(key==="pairs") line.append(field(pair,1,"After "+(i+1)));
      if(key==="checks"||key==="confirm") {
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
  const probe=group("06   Try a new case","No label needed. Only this case opts in to a confirmed edit.",true);
  probe.append(field(spec,"probe","New case"));
  const settings=group("Search settings","One to four strengths up to 0.8, separated by commas. Drift in bits from 0 to 1. Optional review limits apply only to the new case. Zero disables each limit.",false);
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
    for (const [title,desc] of [["Fix a mistake","Improve at least one practice answer without losing a correct one."],["Leave the rest alone","Keep protected top tokens and stay inside the drift limit."],["Pass fresh cases","One selected setting gets one confirmation. Any failure keeps the original behavior."]]) {
      box.append(el("h3",title),el("p",desc,"calHelp"));
    }
    box.append(el("p","A pass covers your examples only. Use new confirmation data after each revision.","calHelp"));
    text("cost","Waiting for a local run");
    return;
  }
  const r=d.report, verdict=r.action==="intervene", q=d.decision;
  text("cost", (calLive()?"Live · ":"Replay · ")+d.work.prefills+" prefills · "+d.work.prompt_tokens+" input tokens");
  const reasons={confirmed:"The selected edit passed both panels.",no_eligible_trial:"No practice setting passed. Confirmation stayed unused.",protected_drift:"Protected output changed",no_fix:"No improvement",lost_correct_answer:"Lost a correct answer",passed:"Passed"};
  const explain=s=>reasons[s] || "Confirmation failed · "+reasons[s.replace("confirmation_","")];
  box.append(el("span",d.checkpoint.backend+" · "+d.checkpoint.device+" · "+r.trials.length+" trials","label"),
    el("h2",verdict?"Use the edit · layer "+r.layer+" · "+r.strength:"Preserve the original","calVerdict"),
    el("p",explain(r.reason),"calHelp"));
  const stages=el("div",null,"calStages");
  for(const [label,value] of [["Practice",r.trials.filter(t=>t.reason==="passed").length+" passed"],["Confirmation",r.confirmation?verdict?"Passed":"Failed":"Skipped"],["Restoration",r.restored?"Exact":"Failed"]]){
    const stage=el("div"); stage.append(el("span",label),el("strong",value)); stages.append(stage);
  }
  box.append(stages);
  const diag=r.diagnostics;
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
  trial.selectedIndex=r.selected??r.trials.reduce((best,t,i)=>t.fixed>r.trials[best].fixed?i:best,0);
  const panel=el("div");
  function details(t,items) {
    const node=el("div");
    node.append(el("p",t.fixed+" fixed · "+t.broken+" broken · "+t.correct+" of "+t.rows.length+" correct","calHelp"));
    t.rows.forEach((row,i)=>{
      const line=el("details");
      line.append(el("summary",(row.fixed?"Fixed":row.broken?"Lost":row.edited.choice===row.expected?"Still correct":"Still wrong")+" · "+(row.baseline.choice||"Tie")+" → "+(row.edited.choice||"Tie")+" · expected "+row.expected),
        el("p",items[i][0],"calQuote"),table(["Token","Before","Trial"],row.edited.candidates.map((c,j)=>[JSON.stringify(c.token),pct(row.baseline.candidates[j].probability),pct(c.probability)])));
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
    el("p","Predict the first option only when the unedited gap exceeds "+diag.cutoff.toPrecision(5)+". Fitted on practice cases only. This comparison never changes your decision.","calHelp"),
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
      for(const [k,v] of Object.entries(data)) {
        const o=new Option(v.name+" · "+v.backend+" · "+(v.size/1e9).toFixed(1)+" GB"+(v.installed?"":" · missing backend"),k);
        o.disabled=!v.installed; o.dataset.found="yes"; list.add(o);
      }
      if([...list.options].some(o=>o.value===current&&!o.disabled)) list.value=current;
      else clearCal();
      text("found",Object.keys(data).length+" candidate setups in the HF and LM Studio caches. Select a trusted checkpoint below the aliases. Loading verifies compatibility.");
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
  dialog("import origami\n\nwith origami.from_pretrained("+js(name)+", backend="+js(backend)+") as m:\n"+
    "    result = m.calibrate(\n        pairs="+js(pairs)+",\n        checks="+js(labels(s.checks))+",\n        confirm="+js(labels(s.confirm))+",\n        protected="+js(s.protected)+",\n        choices="+js(s.choices)+",\n        strengths="+js(s.strengths)+", max_js="+js(s.max_js)+",\n    )\n    print(result.action, result.reason)\n    print(result.predict("+js(prompt(s.probe))+", allow_edit=True, min_mass="+js(s.min_mass)+", min_margin="+js(s.min_margin)+"))");
  if(local||custom)text("codeTip","Replace the folder placeholder with the trusted path from origami model discover.");
};
function exportCalibration(){
  const data={version:DATA.version,source:calLive()?"live":"recorded",model:calModel(),input:calSpec(),result:calData()};
  const a=el("a");
  a.download="origami-calibration.json";
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),3000);
}
