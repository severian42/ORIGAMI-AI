// The aggregate report loads first. Private case text requires a separate matching file.
function validateEvolution(d) {
  function check(b) { if (!b) throw Error("Invalid Evolve report"); }
  const count = x => Number.isSafeInteger(x) && x >= 0;
  const reasons = a => Array.isArray(a) && a.length <= 32 && a.every(s => typeof s === "string" && s.length < 256);
  if(d.predictions_sha256!==undefined)check(typeof d.predictions_sha256==="string"&&/^[a-f0-9]{64}$/.test(d.predictions_sha256));
  check(count(d.parameters) && d.parameters && count(d.work.updates) && count(d.work.candidates) && count(d.questions) && d.questions && d.questions <= 1024);
  check(["invariant","replay"].includes(d.settings.policy) && Number.isFinite(d.fit_seconds));
  const names=Object.keys(d.baseline);
  check(names.includes("target") && names.length>=2 && names.length<=16 && names.every(k=>k.trim() && k.length<=80));
  function scores(v,validation){
    check(Object.keys(v).length===names.length);
    for (const k of names){
      const x=v[k];
      check([x.n,x.correct,x.initial,x.lost,x.gained,x.both,x.pairs].every(count) && x.n>0 && x.n<=1024 && x.initial<=x.n && x.correct<=x.n && x.lost<=x.initial && x.gained<=x.n-x.initial && x.both<=x.pairs && 2*x.pairs<=x.n && x.initial-x.lost+x.gained===x.correct);
      check(count(x.changed) && x.lost+x.gained<=x.changed && x.changed<=x.n-x.initial+x.lost && 2*x.both<=x.correct && x.correct-x.both<=x.n-x.pairs);
      if ("initial_pairs" in x || "lost_pairs" in x) {
        const i=x.initial_pairs,l=x.lost_pairs;
        check(count(i)&&count(l)&&l<=x.lost&&l<=i&&i<=x.pairs&&2*i<=x.initial&&x.initial-i<=x.n-x.pairs&&i-l<=x.both&&x.both<=i-l+x.gained);
      }
      if(validation) check(x.initial_pairs===d.baseline[k].initial_pairs && x.pairs===d.baseline[k].pairs);
      if(validation) check(x.initial===d.baseline[k].initial && x.n===d.baseline[k].n);
    }
  }
  scores(d.baseline,true);
  check(Array.isArray(d.rounds) && d.rounds.length && d.rounds.length<=12);
  check(names.every(k=>d.baseline[k].changed===0));
  const cfg=d.settings;
  check(typeof cfg.scoped==="boolean" && d.rounds.length===cfg.rounds && d.fit_seconds>=0 && count(cfg.steps) && count(cfg.candidates));
  check(["line","eos"].includes(cfg.stop));
  check([cfg.min_accuracy,cfg.min_pairs,cfg.frontier,cfg.support??0.5,cfg.min_class_recall??0].every(x=>Number.isFinite(x)&&x>=0&&x<=1));
  check([[cfg.steps,1,256],[cfg.batch,1,32],[cfg.rank,1,64],[cfg.depth,1,16],[cfg.tokens,2,512],[cfg.seed,0,4294967295],[cfg.candidates,0,8]].every(([x,lo,hi])=>count(x)&&x>=lo&&x<=hi));
  check([[cfg.lr,1e-7,.01],[cfg.max_relative,1e-8,.25],[cfg.max_drift,0,1],[cfg.max_ppl,1,1e5],[cfg.max_z,0,20],[cfg.counterfactual??0,0,2]].every(([x,lo,hi])=>Number.isFinite(x)&&x>=lo&&x<=hi));
  const mode = cfg.rehearsal===undefined?"legacy":cfg.rehearsal;
  check(["legacy","uniform","paired","adaptive"].includes(mode));
  check(cfg.project===undefined || typeof cfg.project==="boolean");
  check((cfg.step_projection===undefined || typeof cfg.step_projection==="boolean") && !(cfg.project && cfg.step_projection));
  if(mode!=="legacy")check(cfg.batch>=4 && cfg.batch%2===0 && d.work.updates===cfg.steps*cfg.rounds);
  let previous=d.baseline,total=0;
  d.rounds.forEach((r,i)=>{
    check(r.round===i+1 && typeof r.promoted==="boolean" && reasons(r.reasons));
    const s=r.search;
    check(count(s.archive) && s.archive<=d.questions && count(s.frontier) && s.frontier<=s.archive && count(s.counts.generated) && (s.counts.generated>=d.questions || (d.settings.candidates===0 && s.counts.generated===0)) && Object.values(s.counts).every(count));
    check((s.counts.recovered||0)+(s.counts.greedy_correct||0)<=d.questions);
    total+=s.counts.generated;
    const a=r.training?.rehearsal;
    check((mode!=="legacy")===(a!==undefined));
    if(mode!=="legacy"){
      const n=a.archive_rows,u=a.distinct_rows,p=a.peak_reuse;
      const limit=Math.min(a.eligible_pairs, Math.floor(cfg.batch/4))*cfg.steps;
      check(["inferred","declared"].includes(a.pairing));
      check([n,u,p,a.lesson_rows,a.retry_rows,a.eligible_pairs,a.returned_pairs,a.weak_pairs,a.observed_pairs].every(count));
      check(2*a.eligible_pairs<=s.archive && n+a.lesson_rows===cfg.batch*cfg.steps && n%2===0 && n<=2*Math.floor(cfg.batch/4)*cfg.steps);
      check(a.retry_rows<=Math.min(n,s.frontier*p) && u<=Math.min(n,s.archive) && p<=Math.min(n,cfg.steps) && n<=u*p && (!n || p+u-1<=n));
      if(mode==="uniform")check(n===2*Math.min(Math.floor(s.archive/2),Math.floor(cfg.batch/4))*cfg.steps && !a.returned_pairs);
      else check(u%2===0 && u<=2*a.eligible_pairs && n/2+a.returned_pairs===limit && (mode==="adaptive" || !a.returned_pairs));
      check(a.weak_pairs<=a.observed_pairs && a.observed_pairs===(mode==="adaptive"?cfg.steps*cfg.batch/2:0));
    }
    if(cfg.step_projection && "training" in r){
      const p=r.training.projection;
      check(count(p.contractions) && p.contractions<=cfg.steps && Number.isFinite(p.peak) && p.peak>=0);
      check((p.peak>cfg.max_relative)===Boolean(p.contractions) && Number.isFinite(r.relative) && r.relative>=0 && r.relative<=Math.min(cfg.max_relative,p.peak));
    }else check(r.training?.projection===undefined);
    if(cfg.project && "training" in r){
      const raw=r.proposed_relative, expected=raw>cfg.max_relative ? 0.99*cfg.max_relative:raw;
      check(Number.isFinite(raw) && raw>=0 && Number.isFinite(r.relative) && r.relative>=0 && Math.abs(expected-r.relative)<=1e-4*Math.max(expected,r.relative));
    }else check(!("proposed_relative" in r));
    if(r.promoted && "relative" in r)check(Number.isFinite(r.relative) && r.relative>=0 && r.relative<=cfg.max_relative);
    check(s.counts.generated<=cfg.candidates*d.questions && r.promoted===!r.reasons.length);
    scores(r.candidate,true);
    scores(r.retained,true);
    if(r.promoted){
      check(r.candidate.target.correct>previous.target.correct && r.candidate.target.both>=previous.target.both);
      check(names.every(k=>k==="target"||!r.candidate[k].lost));
      previous=r.candidate;
    }
    check(names.every(k=>Object.keys(previous[k]).every(f=>previous[k][f]===r.retained[k][f])));

  });
  check(total===d.work.candidates && d.work.updates<=cfg.steps*cfg.rounds);
  if(d.audit!==undefined){
    check(typeof d.identifier==="string" && d.identifier.length===64 && d.identifier===d.rounds.at(-1).identifier);
    check(d.accepted===!d.reasons.length);
    check(cfg.scoped===(d.routed!==undefined));

    scores(d.audit,false);
    check(typeof d.accepted==="boolean" && reasons(d.reasons));
    const t=d.audit.target;
    check([d.settings.min_accuracy,d.settings.min_pairs].every(x=>Number.isFinite(x)&&x>=0&&x<=1));
    const failures=[];
    if(t.correct<=t.initial)failures.push("no target gain");
    if(t.correct<t.n*cfg.min_accuracy)failures.push("target floor");
    if(!t.pairs&&cfg.min_pairs)failures.push("missing target pairs");
    if(t.both<t.pairs*cfg.min_pairs)failures.push("paired floor");
    for(const k of names.filter(k=>k!=="target")){
      if(!d.audit[k].initial)failures.push("no baseline for "+k);
      if(d.audit[k].lost)failures.push("lost answers on "+k);
    }
    check(Boolean(d.settings.scoped)===(d.forced!==undefined));
    if(d.forced!==undefined){
      scores(d.forced,false);
      check(Object.keys(d.routed).length===names.length && names.every(k=>d.forced[k].initial_pairs===d.audit[k].initial_pairs && d.forced[k].pairs===d.audit[k].pairs));
      for(const k of names) check(d.audit[k].n===d.forced[k].n && d.audit[k].initial===d.forced[k].initial && count(d.routed[k]) && d.routed[k]<=d.audit[k].n);
    }
    const selective=cfg.selective??false, budget=cfg.max_false_activation??0;
    check(typeof selective==="boolean" && (!selective||cfg.scoped) && selective===!!d.unsupported && selective===!!d.boundary);
    check(Number.isFinite(budget)&&budget>=0&&budget<1);
    if("selective" in cfg || d.classes){
      check(Array.isArray(d.classes)&&d.classes.length&&d.classes.length<=t.n);
      for(const c of d.classes) check(count(c.n)&&c.n&&count(c.correct)&&count(c.on)&&Math.max(c.correct,c.on)<=c.n&&(!selective||c.correct<=c.on));
      const sum=k=>d.classes.reduce((v,c)=>v+c[k],0);
      check(sum("n")===t.n&&sum("correct")===t.correct&&sum("on")===(cfg.scoped?d.routed.target:t.n));
      check(Number.isFinite(cfg.min_class_recall)&&cfg.min_class_recall>=0&&cfg.min_class_recall<=1);
      if(d.accepted)check(d.classes.every(c=>c.correct>=cfg.min_class_recall*c.n));
    }
    if(selective){
      const u=d.unsupported,b=d.boundary;
      check([u.n,u.activated,u.answered,u.forced_answers,b.positive,b.negative,b.calibration,b.calibration_on].every(count));
      check(u.n&&u.n<=1024&&u.answered<=u.activated&&u.activated<=u.n&&u.answered<=u.forced_answers&&u.forced_answers<=u.n);
      check(b.positive&&b.positive<=512&&b.negative&&b.negative<=256&&b.calibration&&b.calibration<=256&&b.calibration_on<=budget*b.calibration&&Number.isFinite(b.threshold));
      if(u.activated>budget*u.n)failures.push("unsupported activation budget");
    }
    if(cfg.min_class_recall&&d.classes.some(c=>c.correct<c.n*cfg.min_class_recall))failures.push("class recall floor");
    if(!d.rounds.some(r=>r.promoted))failures.push("no promoted branch");
    check(failures.length===d.reasons.length&&failures.every(k=>d.reasons.includes(k)));
  } else check(!d.forced&&!d.routed&&d.accepted===undefined&&d.identifier===undefined);
  return d;
}
function openEvolution(){
  const d=learnData;
  text("subtitle","Evolve · Learn from verified attempts and keep the original model available.");
  const demo = d===DATA.alerts || d===DATA.evolution;
  options("evoExample",{alerts:"Incident alerts · passed",evolution:"Inventory orders · blocked",...(DATA.localEvolution?{local:"Your training run"}:{}),...(!demo && d!==DATA.localEvolution?{user:"Imported report"}:{})});
  $("evoExample").value=d===DATA.alerts?"alerts":d===DATA.evolution?"evolution":d===DATA.localEvolution?"local":"user";
  text("evoDescription",d===DATA.alerts?"Page now or log only? Change the severity while keeping the incident fixed. This seed solved both sides. Another seed got half right and failed every pair. Try Force adapter on.":d===DATA.evolution?"Order what was requested, even if the stock level comes first. Eight examples in the prompt scored 94 of 128. The adapter fell short. See which round was rolled back.":(d.lesson_examples?d.lesson_examples+" teaching examples":(d.lesson_pairs||0)+" verified teaching pairs")+". Candidate generations are checked before entering the practice archive. The verifier and prompts come from your application.");
  if(!d.settings.candidates)text("evoDescription","Supervised training · "+(d.lesson_examples?d.lesson_examples+" examples":d.lesson_pairs+" pairs")+". No search attempts. Validation decides which rounds to keep.");
  text("learnSource",(demo?"Recorded · SmolLM2-135M · seed "+d.settings.seed:"Local Evolve report")+" · "+d.settings.policy+" · "+d.parameters.toLocaleString()+" trainable weights");
  text("cost",d.work.candidates+" generations · "+d.work.updates+" updates · "+d.fit_seconds.toFixed(1)+" s training · Offline replay");
  options("evoStep",Object.fromEntries(d.rounds.map(r=>[r.round,"Round "+r.round])));
  $("evoStep").selectedIndex=d.rounds.length-1;
  options("evoView",{...(d.audit?{audit:"Final audit"}:{}),...(d.forced?{forced:"Force adapter on"}:{}),retained:"Kept validation",candidate:"Candidate validation"});
  learnTable("evoRounds",["Round","Candidate","Kept","Outcome"],d.rounds.map(r=>[[r.round,r.candidate.target.correct+" / "+r.candidate.target.n,r.retained.target.correct+" / "+r.retained.target.n,r.promoted?"Promoted":"Rolled back"],r.promoted?"learnUp":""]));
  text("evoRelease",d.audit?(d.accepted?"Passed the recorded export checks.":"Export blocked · "+d.reasons.join(" · ")):"Awaiting independent audit. Export is locked.");
  $("evoRelease").className=d.audit?(d.accepted?"learnUp":"learnDown"):"";
  $("evoPrivate").hidden=!d.predictions_sha256;
  const u=d.unsupported;
  $("evoBoundary").hidden=!u;
  if(u){
    const ok=u.activated<=u.n*d.settings.max_false_activation;
    text("evoOutside",u.activated+" of "+u.n+" unsupported prompts activated the adapter. Limit "+pct(d.settings.max_false_activation)+".");
    $("evoOutside").className=ok?"learnUp":"learnDown";
    learnTable("evoCoverage",["Unsupported","Answered","Review"],[
      [["Selective",u.answered,u.n-u.answered],""],
      [["Forced on",u.forced_answers,"—"],""]
    ]);
    text("evoGate",d.boundary.negative+" training negatives · "+d.boundary.calibration+" calibration negatives. A stopped response can still be wrong. Only the selective path abstains.");
  }
  $("evoBreakdown").hidden=!d.classes;
  $("evoBreakdown").open=false;
  if(d.classes)learnTable("evoClasses",["Class","Hits","Recall","On"],d.classes.map((c,i)=>[[i+1,c.correct+" / "+c.n,pct(c.correct/c.n),c.on],c.correct<c.n*d.settings.min_class_recall?"learnDown":""]));
  text("evoWork",[
    d.settings.counterfactual?"Pair contrast × "+d.settings.counterfactual:"",
    d.work.fit_positions+" fit positions",d.work.decode_positions+" decode positions",
    d.work.scope_positions?d.work.scope_positions+" scope positions":"",
    d.audit_seconds?d.audit_seconds.toFixed(1)+" s audit":""
  ].filter(Boolean).join(" · "));
  showEvolution();
}
function showEvolution(){
  const d=learnData,r=d.rounds[$("evoStep").selectedIndex],s=r.search,c=s.counts;
  const bars=[["First try",c.greedy_correct || 0],["Recovered on retry",c.recovered || 0],["Stored across rounds",s.archive]];
  $("evoBars").hidden=!d.settings.candidates;
  $("evoBars").replaceChildren(...bars.map(([name,value])=>{
    const row=el("div"),track=el("div"),bar=el("span");
    bar.style.width=100*value/d.questions+"%";
    track.append(bar);
    row.append(el("span",name),track,el("strong",value+" / "+d.questions));
    return row;
  }));
  text("evoAction",((c.rescued||0)?c.rescued+" admitted by refreshed reference · ":"")+c.generated+" attempts · "+((c.prism||0)+(c.ppl||0))+" filtered by geometry or probability · "+(r.promoted?"Promoted":"Rolled back · "+r.reasons.join(" · ")));
  if(!d.settings.candidates)text("evoAction",d.settings.steps+" updates · "+(Number.isFinite(r.training_seconds)?r.training_seconds.toFixed(1):"—")+" s training · "+(r.promoted?"Promoted":"Rolled back · "+r.reasons.join(" · ")));
  const a=r.training?.rehearsal, raw=r.proposed_relative;
  const step=r.training?.projection;
  $("evoPractice").hidden=!a && raw===undefined && !step;
  text("evoMixTitle",a?"What went into training? · "+d.settings.rehearsal:"Update size");
  $("evoMix").hidden=!a;
  $("evoSources").replaceChildren();
  text("evoExposure","");
  if(a){
    $("evoMix").firstElementChild.style.width=100*a.lesson_rows/(a.lesson_rows+a.archive_rows)+"%";
    $("evoSources").append(el("span",a.lesson_rows+" lesson rows"),el("span",a.archive_rows+" verified practice rows"));
    const mode=d.settings.rehearsal;
    const info=mode==="uniform"?"Uniform row sampling.":a.eligible_pairs?
      a.eligible_pairs+" complete pairs ("+a.pairing+").":"No complete verified pairs. Used only teaching examples.";
    const adaptive=mode==="adaptive"?" "+a.returned_pairs+" pair slots returned to lessons. "+a.weak_pairs+" of "+a.observed_pairs+" training pair observations had a tie or reversal at the answer fork.":"";
    text("evoExposure",info+" "+a.distinct_rows+" distinct practice prompts, "+a.retry_rows+" retry rows, at most "+a.peak_reuse+" uses of one practice prompt."+adaptive);
  }
  const rate=x=>(100*x).toFixed(3)+"%";
  text("evoContraction",raw===undefined?"":"Relative update before validation · "+rate(raw)+(raw>d.settings.max_relative?" contracted to "+rate(r.relative):" within budget")+" · limit "+rate(d.settings.max_relative));
  if(step)text("evoContraction",step.contractions+" of "+d.settings.steps+" steps contracted · peak proposal "+rate(step.peak)+" · evaluated "+rate(r.relative)+" · limit "+rate(d.settings.max_relative));
  const key=$("evoView").value, stats=key==="forced"||key==="audit"?d[key]:r[key], t=stats.target,keys=Object.keys(stats),old=keys.filter(k=>k!=="target");
  const sum=field=>old.reduce((a,k)=>a+stats[k][field],0);
  text("evoContext",({audit:d.forced?"The On column counts prompts routed to the adapter. Lost counts previously correct answers that broke.":"New test examples, scored after training.",forced:"Same test prompts. The same adapter is active for every request. Compare lost answers with the final audit.",candidate:"Proposed weights in round "+r.round+". These examples influenced promotion.",retained:"Weights kept after round "+r.round+". These examples influenced promotion."})[key]);
  const active=key==="audit"&&d.forced;
  learnTable("evoMatrix",["Skill","Base","After","Lost",...(active?["On"]:[])],keys.map(k=>{
    const x=stats[k];return [[k,x.initial+" / "+x.n,x.correct+" / "+x.n,[x.lost,x.lost?"learnDown":""],...(active?[d.routed[k]]:[])],""];
  }));
  const metrics=[[pct(t.correct/t.n),"New skill"],[t.pairs?pct(t.both/t.pairs):"—","Both prompts right"],[sum("lost")+" / "+sum("initial"),"Old answers lost"],[d.rounds.filter(r=>r.promoted).length+" / "+d.rounds.length,"Rounds kept"]];
  $("learnNumbers").replaceChildren(...metrics.map(([value,name])=>{const item=el("div");item.append(el("span",name),el("strong",value));return item;}));
}
$("evoStep").onchange=showEvolution;
$("evoView").onchange=showEvolution;
$("evoReset").onclick=()=>{learnData=DATA.alerts;text("learnStatus","");openTraining();};
$("evoExample").onchange=()=>{
  const name=$("evoExample").value;
  if(name==="evolution"||name==="alerts"||name==="local"){
    learnData=name==="local"?DATA.localEvolution:DATA[name];
    text("learnStatus","");
    openTraining();
  }
};

// Never embed private text in the standalone page. Render only a checked local file.
let evoCases=[], evoRequest=0;
function clearEvoCases(){
  evoRequest++;
  evoCases=[];
  $("evoItems").hidden=true;
  $("evoItem").replaceChildren();
  $("evoCase").replaceChildren();
  text("evoStatus","Open the matching private predictions.jsonl locally. It can contain sensitive prompts.");
}
function evoShowCase(){
  const r=evoCases[Number($("evoItem").value)];
  if(!r||!$("evoItem").value){text("evoCase","No matching cases.");return;}
  const box=$("evoCase");
  box.replaceChildren();
  const tags=[r.panel,r.class_id?"Class "+r.class_id:"",r.pair?"Pair "+r.pair:"",r.routed?"Adapter on":"Adapter off",r.action].filter(Boolean);
  box.append(el("strong",tags.join(" · ")));
  for(const [name,value] of [["Prompt",r.prompt],["Expected",r.expected??"Review"],["Original",r.original],["Deployed",r.deployed],["Forced on",r.forced]]){
    box.append(el("span",name),el("div",value??"No answer"));
  }
}
function evoList(){
  const key=$("evoFilter").value, menu=$("evoItem");
  menu.replaceChildren();
  evoCases.forEach((r,i)=>{
    const match={lost:r.lost,gained:r.gained,review:r.action==="review",outside:r.panel==="unsupported"&&r.routed,miss:r.panel==="target"&&r.deployed!==r.expected,forced:r.forced!==r.deployed,all:true};
    if(match[key]) menu.add(new Option("#"+(i+1)+" · "+r.panel+" · "+r.action,i));
  });
  menu.hidden=!menu.options.length;
  evoShowCase();
}
$("evoItem").onchange=evoShowCase;
$("evoFilter").onchange=evoList;
$("evoClear").onclick=clearEvoCases;
$("evoChoose").onclick=()=>$("evoFile").click();
$("evoFile").onchange=async e=>{
  const file=e.target.files[0];
  e.target.value="";
  if(!file)return;
  clearEvoCases();
  const request=evoRequest;
  try{
    if(file.size>32000000)throw Error();
    const bytes=await file.arrayBuffer();
    const hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),x=>x.toString(16).padStart(2,"0")).join("");
    if(request!==evoRequest)return;
    if(hash!==learnData.predictions_sha256)throw Error();
    const cases=new TextDecoder().decode(bytes).trimEnd().split("\n").map(line=>JSON.parse(line));
    if(cases.length!==Object.values(learnData.audit).reduce((n,r)=>n+r.n,learnData.unsupported?.n||0))throw Error();
    evoCases=cases;
    options("evoFilter",{all:"All examples",miss:"Target misses",outside:"Unsupported activations",lost:"Correct answers lost",gained:"New successes",forced:"Changed when forced",review:"Needs review"});
    evoList();
    $("evoItems").hidden=false;
    text("evoStatus",cases.length+" records · File matches this report.");
  }catch{
    if(request===evoRequest){
      clearEvoCases();
      text("evoStatus","Could not verify predictions. Use this run’s original file under 32 MB in a browser with Web Crypto.");
    }
  }
};
