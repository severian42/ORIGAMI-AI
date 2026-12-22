// The replay uses only the aggregate report. Imported labels are always text nodes.
function validateEvolution(d) {
  function check(b) { if (!b) throw Error("Invalid Evolve report"); }
  const count = x => Number.isSafeInteger(x) && x >= 0;
  const reasons = a => Array.isArray(a) && a.length <= 32 && a.every(s => typeof s === "string" && s.length < 256);
  check(count(d.parameters) && d.parameters && count(d.work.updates) && count(d.work.candidates) && count(d.questions) && d.questions && d.questions <= 1024);
  check(["invariant","replay"].includes(d.settings.policy) && Number.isFinite(d.fit_seconds));
  const names=Object.keys(d.baseline);
  check(names.includes("target") && names.length>=2 && names.length<=16 && names.every(k=>k.trim() && k.length<=80));
  function scores(v,validation){
    check(Object.keys(v).length===names.length);
    for (const k of names){
      const x=v[k];
      check([x.n,x.correct,x.initial,x.lost,x.gained,x.both,x.pairs].every(count) && x.n>0 && x.n<=1024 && x.initial<=x.n && x.correct<=x.n && x.lost<=x.initial && x.gained<=x.n-x.initial && x.both<=x.pairs && 2*x.pairs<=x.n && x.initial-x.lost+x.gained===x.correct);
      if(validation) check(x.initial===d.baseline[k].initial && x.n===d.baseline[k].n);
    }
  }
  scores(d.baseline,true);
  check(Array.isArray(d.rounds) && d.rounds.length && d.rounds.length<=12);
  d.rounds.forEach((r,i)=>{
    check(r.round===i+1 && typeof r.promoted==="boolean" && reasons(r.reasons));
    const s=r.search;
    check(count(s.archive) && s.archive<=d.questions && count(s.frontier) && s.frontier<=s.archive && count(s.counts.generated) && (s.counts.generated>=d.questions || (d.settings.candidates===0 && s.counts.generated===0)) && Object.values(s.counts).every(count));
    check((s.counts.recovered||0)+(s.counts.greedy_correct||0)<=d.questions);
    scores(r.candidate,true);
    scores(r.retained,true);
  });
  if(d.audit!==undefined){
    scores(d.audit,false);
    check(typeof d.accepted==="boolean" && reasons(d.reasons));
    const t=d.audit.target;
    check([d.settings.min_accuracy,d.settings.min_pairs].every(x=>Number.isFinite(x)&&x>=0&&x<=1));
    if(d.accepted) check(d.rounds.some(r=>r.promoted) && !d.reasons.length && t.correct>t.initial && t.correct>=t.n*d.settings.min_accuracy && (!d.settings.min_pairs||t.pairs>0) && t.both>=t.pairs*d.settings.min_pairs && names.every(k=>k==="target"||(d.audit[k].initial && !d.audit[k].lost)));
    check(Boolean(d.settings.scoped)===(d.forced!==undefined));
    if(d.forced!==undefined){
      scores(d.forced,false);
      for(const k of names) check(d.audit[k].n===d.forced[k].n && d.audit[k].initial===d.forced[k].initial && count(d.routed[k]) && d.routed[k]<=d.audit[k].n);
    }
  } else check(!d.forced);
  return d;
}
function openEvolution(){
  const d=learnData;
  text("subtitle","Evolve · Learn from verified attempts and keep the original model available.");
  const demo = d===DATA.alerts || d===DATA.evolution;
  options("evoExample",{alerts:"Incident alerts · passed",evolution:"Inventory orders · blocked",...(DATA.localEvolution?{local:"Your training run"}:{}),...(!demo && d!==DATA.localEvolution?{user:"Imported report"}:{})});
  $("evoExample").value=d===DATA.alerts?"alerts":d===DATA.evolution?"evolution":d===DATA.localEvolution?"local":"user";
  text("evoDescription",d===DATA.alerts?"Page now or log only? Change the severity while keeping the incident fixed. This seed solved both sides. Another seed got half right and failed every pair. Try Force adapter on.":d===DATA.evolution?"Order what was requested, even if the stock level comes first. Eight examples in the prompt scored 94 of 128. The adapter fell short. See which round was rolled back.":(d.lesson_examples?d.lesson_examples+" teaching examples":(d.lesson_pairs||0)+" verified teaching pairs")+". Candidate generations are checked before entering the practice archive. The verifier and prompts come from your application.");
  text("learnSource",(demo?"Recorded · SmolLM2-135M · seed "+d.settings.seed:"Local Evolve report")+" · "+d.settings.policy+" · "+d.parameters.toLocaleString()+" trainable weights");
  text("cost",d.work.candidates+" generations · "+d.work.updates+" updates · "+d.fit_seconds.toFixed(1)+" s training · Offline replay");
  options("evoStep",Object.fromEntries(d.rounds.map(r=>[r.round,"Round "+r.round])));
  $("evoStep").selectedIndex=d.rounds.length-1;
  options("evoView",{...(d.audit?{audit:"Final audit"}:{}),...(d.forced?{forced:"Force adapter on"}:{}),retained:"Kept validation",candidate:"Candidate validation"});
  learnTable("evoRounds",["Round","Candidate","Kept","Outcome"],d.rounds.map(r=>[[r.round,r.candidate.target.correct+" / "+r.candidate.target.n,r.retained.target.correct+" / "+r.retained.target.n,r.promoted?"Promoted":"Rolled back"],r.promoted?"learnUp":""]));
  text("evoRelease",d.audit?(d.accepted?"Passed the recorded export checks.":"Export blocked · "+d.reasons.join(" · ")):"Awaiting independent audit. Export is locked.");
  $("evoRelease").className=d.audit?(d.accepted?"learnUp":"learnDown"):"";
  showEvolution();
}
function showEvolution(){
  const d=learnData,r=d.rounds[$("evoStep").selectedIndex],s=r.search,c=s.counts;
  const bars=[["First try",c.greedy_correct || 0],["Recovered on retry",c.recovered || 0],["Stored across rounds",s.archive]];
  $("evoBars").replaceChildren(...bars.map(([name,value])=>{
    const row=el("div"),track=el("div"),bar=el("span");
    bar.style.width=100*value/d.questions+"%";
    track.append(bar);
    row.append(el("span",name),track,el("strong",value+" / "+d.questions));
    return row;
  }));
  text("evoAction",((c.rescued||0)?c.rescued+" admitted by refreshed reference · ":"")+c.generated+" attempts · "+((c.prism||0)+(c.ppl||0))+" filtered by geometry or probability · "+(r.promoted?"Promoted":"Rolled back · "+r.reasons.join(" · ")));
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
