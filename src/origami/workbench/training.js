// Reports are plain local data. Never evaluate uploaded content or send it to the server.
let learnData = DATA.alerts;
const learnPP = (x) => (x > 0 ? "+" : "") + (100 * x).toFixed(1) + " pp";
function validateLearning(d) {
  const check = (ok) => {
    if (!ok) throw Error("Invalid training report");
  };
  const unit = (x) => Number.isFinite(x) && x >= 0 && x <= 1;
  const count = (x) => Number.isSafeInteger(x) && x >= 0;
  const skillNames = new Set();
  check(
    d.schema === "origami.training.v1" &&
      Array.isArray(d.stages) &&
      d.stages.length >= 1 &&
      d.stages.length <= 16 &&
      unit(d.settings.max_drop) &&
      typeof d.settings.strategy === "string" &&
      d.settings.strategy.length < 40 &&
      count(d.work.views) &&
      count(d.work.tokens),
  );
  for (const s of d.stages) {
    check(
      typeof s.skill === "string" &&
        s.skill.trim() &&
        s.skill.length <= 80 &&
        !skillNames.has(s.skill),
    );
    skillNames.add(s.skill);
    check(
      Array.isArray(s.trials) &&
        s.trials.length >= 1 &&
        s.trials.length <= 24 &&
        count(s.selected) &&
        s.selected <= s.trials.length,
    );
    for (const k of skillNames)
      check(unit(s.metrics[k].accuracy) && unit(s.capabilities[k].accuracy));
    check(
      count(s.capabilities[s.skill].masked) &&
        count(s.capabilities[s.skill].items) &&
        count(s.memory_items),
    );
    for (const t of s.trials)
      check(
        unit(t.metrics[s.skill].accuracy) &&
          typeof t.feasible === "boolean" &&
          (t.protected == null || count(t.protected.lost)) &&
          Object.values(t.peak_drop).every(
            (v) => unit(Math.abs(v)) && Number.isFinite(v),
          ) &&
          count(t.round) &&
          unit(t.fraction),
      );
    if (d.audit !== undefined) {
      let a = d.audit[s.skill];
      check(
        Array.isArray(a.history) &&
          a.history.length === d.stages.length + 1 &&
          a.history.every((m) => unit(m.accuracy)) &&
          count(a.retention.lost) &&
          count(a.retention.gained) &&
          unit(a.worst_drop),
      );
    }
  }
  return d;
}
function learnTable(id, headers, rows) {
  const table = el("table"),
    tr = table.createTHead().insertRow(),
    body = table.createTBody();
  for (const h of headers) tr.append(el("th", h));
  for (const [cells, cls] of rows) {
    const r = body.insertRow();
    r.className = cls || "";
    for (const value of cells) {
      const cell = r.insertCell();
      if (Array.isArray(value)) {
        cell.textContent = value[0];
        cell.className = value[1];
      } else cell.textContent = value;
    }
  }
  $(id).replaceChildren(table);
}
function openTraining() {
  clearEvoCases();
  $("save").hidden = true;
  text(
    "subtitle",
    "Follow a sequence of updates. Check where new learning costs an earlier skill.",
  );
  const generative = learnData.schema === "origami.generation.v1";
  const evolving=learnData.schema==="origami.evolve.v1";
  $("evoTimeline").hidden=$("evoAudit").hidden=!evolving;
  selected("evoReset", evolving);
  $("learnScores").hidden = $("learnTrail").hidden = generative || evolving;
  $("genScores").hidden = $("genTrail").hidden = !generative;
  selected("learnReset", learnData === DATA.training);
  selected("genReset", learnData === DATA.generation);
  selected("preserveReset", learnData === DATA.preservation);
  $("preservePanel").hidden = !learnData.preservation;
  if(evolving) return openEvolution();
  if (generative && learnData.preservation)
    openPreservation(learnData.preservation);
  if (generative) return openGeneration();
  showTraining(learnData);
}
function showTraining(d) {
  const { stages, settings, work } = d;
  options(
    "learnSet",
    d.audit
      ? { audit: "Held-out audit", gate: "Training monitors" }
      : { gate: "Training monitors" },
  );
  const box = $("learnStep");
  box.replaceChildren();
  stages.forEach((s, i) => box.add(new Option(i + 1 + " · " + s.skill, i)));
  box.selectedIndex = stages.length - 1;
  const source =
    d === DATA.training
      ? "Recorded · SmolLM2-360M · One run of 24 · Sentiment, paraphrase, entailment, cause and effect"
      : "Local report · User-supplied scores";
  text(
    "learnSource",
    source +
      " · " +
      settings.strategy +
      " · " +
      learnPP(settings.max_drop).replace("+", "") +
      " monitor limit",
  );
  text(
    "cost",
    work.views.toLocaleString() +
      " recorded views · " +
      work.tokens.toLocaleString() +
      " input tokens · No live model calls",
  );
  $("learnCap").value = 100 * settings.max_drop;
  learnHistory();
  learnDecision();
}
function learnHistory() {
  const { stages, audit } = learnData,
    test = $("learnSet").value === "audit";
  const last = stages.at(-1),
    mean = (f) =>
      stages.reduce((sum, s, i) => sum + f(s, i), 0) / stages.length;
  const acc = (k, j) =>
    test
      ? audit[k].history[j].accuracy
      : j
        ? stages[j - 1].metrics[k]?.accuracy
        : stages[0].capabilities[k]?.accuracy;
  const before = (k, i) =>
    test ? acc(k, 0) : stages[i].capabilities[k].accuracy;
  const gain = mean((s, i) => acc(s.skill, i + 1) - before(s.skill, i));
  const rows = stages.map(({ skill: k }, i) => {
    const cells = [k, pct(before(k, i))];
    for (let j = 1; j <= stages.length; j++) {
      if (j <= i && !test) {
        cells.push("—");
        continue;
      }
      const v = acc(k, j),
        delta = v - (j === i + 1 ? before(k, i) : acc(k, j - 1));
      cells.push([
        pct(v),
        j === i + 1
          ? "learnFirst"
          : delta < 0
            ? "learnDown"
            : delta > 0
              ? "learnUp"
              : "",
      ]);
    }
    if (test)
      cells.push(audit[k].retention.lost + " / " + audit[k].retention.gained);
    return [cells];
  });
  learnTable(
    "learnMatrix",
    [
      "Skill",
      test ? "Base" : "Entry",
      ...stages.map((s, i) => "#" + (i + 1)),
      ...(test ? ["Lost / gained"] : []),
    ],
    rows,
  );
  const numbers = [
    [pct(mean((s) => acc(s.skill, stages.length))), "Final average"],
    [learnPP(gain), test ? "At lesson vs base" : "At lesson vs entry"],
    [
      stages.filter((s) => s.selected).length + " / " + stages.length,
      "Updates kept",
    ],
    [last.memory_items, "Replay items"],
  ];
  $("learnNumbers").replaceChildren(
    ...numbers.map(([value, label]) => {
      let n = el("div");
      n.append(el("span", label), el("strong", value));
      return n;
    }),
  );
  text(
    "learnExplain",
    "Blue marks the lesson for each skill. Coral marks a decline since the previous stage. The lesson gain is measured immediately. " +
      (test
        ? "Lost / gained counts changed correct decisions from each lesson to the end. Each question gets two separate votes, one per answer order."
        : "Entry is measured just before each lesson. These examples helped select the updates. Use an independent audit to check generalization."),
  );
}
function learnDecision() {
  const s = learnData.stages[$("learnStep").selectedIndex],
    m = s.capabilities[s.skill];
  text(
    "learnChoice",
    (s.selected ? "Kept trial " + s.selected : "Preserved previous weights") +
      " · " +
      m.masked +
      " of " +
      m.items +
      " monitor questions had a useful contrast hidden by answer order before training.",
  );
  learnTable(
    "learnTrials",
    ["Trial", "Round · step", "Current", "Prior loss", "Decision"],
    s.trials.map((t, j) => {
      const losses = Object.values(t.peak_drop),
        active = j + 1 === s.selected;
      return [
        [
          j + 1,
          t.round + " · " + pct(t.fraction),
          pct(t.metrics[s.skill].accuracy),
          losses.length
            ? learnPP(Math.max(0, ...losses)).replace("+", "")
            : "—",
          active
            ? "Kept"
            : t.feasible
              ? "Passed"
              : t.protected?.lost
                ? "Protected loss"
                : "Blocked",
        ],
        active ? "learnUp" : !t.feasible ? "learnDown" : "",
      ];
    }),
  );
  learnRisk();
}
function learnRisk() {
  const limit = Number($("learnCap").value) / 100,
    s = learnData.stages[$("learnStep").selectedIndex];
  const count = s.trials.filter(
    (t) =>
      !t.protected?.lost &&
      Object.values(t.peak_drop).every((x) => x <= limit + 1e-10),
  ).length;
  text("learnLimit", (100 * limit).toFixed(1) + " pp");
  text(
    "learnWhat",
    count +
      " of " +
      s.trials.length +
      " trials would pass this limit on earlier skills. Protected examples stay locked. Prior loss is measured from each monitor’s peak. This previews the recorded candidates only. It cannot predict a different training run.",
  );
}
$("learnCap").oninput = learnRisk;
$("learnStep").onchange = learnDecision;
$("learnSet").onchange = learnHistory;
$("learnReset").onclick = () => {
  text("learnStatus", "");
  learnData = DATA.training;
  openTraining();
};
$("learnImport").onclick = () => $("learnFile").click();
$("learnFile").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  e.target.value = "";
  try {
    if (file.size > 8_000_000) throw Error("Too large");
    const obj = JSON.parse(await file.text());
    if (
      obj.schema !== "origami.generation.v1" &&
      obj.preservation !== undefined
    )
      throw Error("Bad report");
    const d = obj.schema === "origami.evolve.v1" ? validateEvolution(obj) :
      obj.schema === "origami.generation.v1"
        ? validateGeneration(obj)
        : validateLearning(obj);
    learnData = d;
    if (tab === "training") openTraining();
    $("learnStatus").classList.add("evoSuccess");
    text("learnStatus", "Report loaded locally.");
  } catch {
    $("learnStatus").classList.remove("evoSuccess");
    text(
      "learnStatus",
      "Could not read this file. Use an ORIGAMI training report under 8 MB. The previous report is still open.",
    );
  }
};
function validateGeneration(d) {
  const check = (ok) => {
    if (!ok) throw Error("Invalid generative report");
  };
  const num = (x) => Number.isSafeInteger(x) && x >= 0;
  check(
    typeof d.settings.strategy === "string" &&
      d.settings.strategy.length < 40 &&
      num(d.settings.max_lost) &&
      num(d.settings.steps) &&
      num(d.parameters) &&
      num(d.selected) &&
      Array.isArray(d.trials) &&
      d.trials.length > 0 &&
      d.trials.length <= 64,
  );
  const keys = Object.keys(d.baseline);
  check(
    keys.includes("target") &&
      keys.length <= 16 &&
      keys.every((k) => k.length > 0 && k.length <= 80),
  );
  function stats(s, monitor) {
    check(Object.keys(s).length === keys.length);
    for (const k of keys) {
      check(Object.hasOwn(s, k));
      const v = s[k];
      check(
        [v.n, v.correct, v.initial, v.lost, v.gained, v.both, v.pairs].every(
          num,
        ) &&
          v.n >= 1 &&
          v.n <= 1024 &&
          v.correct <= v.n &&
          v.initial <= v.n &&
          v.lost <= v.initial &&
          v.gained <= v.n - v.initial &&
          v.both <= v.pairs &&
          2 * v.pairs <= v.n &&
          v.correct === v.initial - v.lost + v.gained,
      );
      if (monitor)
        check(v.n === d.baseline[k].n && v.initial === d.baseline[k].initial);
    }
  }
  if (d.preservation !== undefined)
    validatePreservation(d.preservation, d.settings.steps, check);
  stats(d.baseline, true);
  if (d.audit) stats(d.audit, false);
  let last = 0;
  for (const t of d.trials) {
    stats(t.stats, true);
    check(num(t.step) && t.step > last && t.step <= d.settings.steps);
    check(
      t.feasible ===
        keys
          .filter((k) => k !== "target")
          .every((k) => t.stats[k].lost <= d.settings.max_lost),
    );
    last = t.step;
  }
  check(
    last === d.settings.steps &&
      (!d.selected ||
        d.trials.some((t) => t.step === d.selected && t.feasible)),
  );
  return d;
}
function openGeneration() {
  const d = learnData;
  const sample = d === DATA.generation;
  text(
    "subtitle",
    "Teach a model to write new answers. Find out which earlier answers changed.",
  );
  text(
    "learnSource",
    (sample
      ? "Recorded · SmolLM2-135M · Shift and inventory commands · Seed 42"
      : d === DATA.preservation
        ? "Recorded · SmolLM2-135M · Predictive protection · Seed 42"
        : "Local report · User-supplied scores") +
      " · " +
      d.settings.strategy +
      " · " +
      d.parameters.toLocaleString() +
      " trainable parameters",
  );
  text(
    "cost",
    d.settings.steps +
       " proposed training steps · " +
      d.trials.length +
      " checks · No live model calls",
  );
  options(
    "genSet",
    d.audit
      ? { audit: "Held-out audit", monitor: "Training monitors" }
      : { monitor: "Training monitors" },
  );
  text(
    "genChoice",
    (d.selected ? "Restored step " + d.selected : "Kept the original weights") +
      " · " +
      d.settings.max_lost +
      " losses allowed per protected monitor",
  );
  learnTable(
    "genTrials",
    ["Step", "New skill", "Lost", "Result"],
    d.trials.map((t) => {
      const loss = Object.keys(t.stats)
          .filter((k) => k !== "target")
          .reduce((a, k) => a + t.stats[k].lost, 0),
        active = t.step === d.selected;
      return [
        [
          t.step,
          pct(t.stats.target.correct / t.stats.target.n),
          loss,
          active ? "Kept" : t.feasible ? "Passed" : "Blocked",
        ],
        active ? "learnUp" : t.feasible ? "" : "learnDown",
      ];
    }),
  );
  genHistory();
}
function genHistory() {
  const d = learnData,
    test = $("genSet").value === "audit";
  const set = test
    ? d.audit
    : (d.trials.find((t) => t.step === d.selected)?.stats ?? d.baseline);
  const target = set.target,
    keys = Object.keys(set),
    old = keys.filter((k) => k !== "target");
  const sum = (key) => old.reduce((a, k) => a + set[k][key], 0);
  const values = [
    [pct(target.correct / target.n), "New skill"],
    [
      target.pairs ? pct(target.both / target.pairs) : "—",
      "Both prompts right",
    ],
    [
      old.length ? sum("lost") + " / " + sum("initial") : "—",
      "Old answers lost",
    ],
    [d.selected || "Base", "Step kept"],
  ];
  $("learnNumbers").replaceChildren(
    ...values.map(([value, label]) => {
      let n = el("div");
      n.append(el("span", label), el("strong", value));
      return n;
    }),
  );
  learnTable(
    "genMatrix",
    ["Skill", "Base", "After", "Lost", "Gained"],
    keys.map((k) => {
      const s = set[k];
      return [
        [
          k,
          s.initial + " / " + s.n,
          s.correct + " / " + s.n,
          [s.lost, s.lost ? "learnDown" : ""],
          [s.gained, s.gained ? "learnUp" : ""],
        ],
      ];
    }),
  );
  text(
    "genExplain",
    (test
      ? "Held-out prompts never selected a checkpoint. "
      : "The controller saw these examples when selecting updates. ") +
      (target.pairs
        ? "Both prompts must be answered correctly when the relevant relationship changes. "
        : "") +
      "Unfinished generations count as misses.",
  );
  if (d === DATA.generation && test) {
    $("genExplain").append(
      " A separate check on other Python functions found two lost cube completions, even though total code accuracy rose. See the generative training guide.",
    );
  }
}
$("genSet").onchange = genHistory;
$("genReset").onclick = () => {
  learnData = DATA.generation;
  text("learnStatus", "");
  openTraining();
};
const stageNames = {
  full: "Full step",
  half: "Half step",
  repair: "Repaired step",
  preview: "Partial step",
  skip: "No change",
};
function validatePreservation(pre, n, check) {
  check(
    pre &&
      ["observe", "predictive", "backtrack", "oracle", "reverse", "invariant", "distant"].includes(
        pre.policy,
      ) &&
      Array.isArray(pre.steps) &&
      n === pre.steps.length &&
      n > 0 &&
      n <= 10000,
  );
  const groups = Object.entries(pre.coverage);
  check(
    groups.length >= 1 &&
      groups.length <= 128 &&
      groups.every(
        ([k, v]) =>
          k.length > 0 &&
          k.length <= 80 &&
          Array.isArray(v) &&
          v.length === 2 &&
          v.every(Number.isInteger) &&
          v[0] > 0 &&
          v[0] <= v[1] &&
          v[1] <= 128,
      ),
  );
  const width = groups.reduce((a, [k, v]) => a + v[0], 0);
  check(
    width <= 128 &&
      Number.isFinite(pre.preview) &&
      pre.preview > 0 &&
      pre.preview < 1,
  );
  check(Array.isArray(pre.paths) && pre.paths.length === width);
  for (const [name, index] of pre.paths)
    check(typeof name === "string" && Object.hasOwn(pre.coverage, name) &&
      Number.isInteger(index) && index > 0 && index <= pre.coverage[name][1]);
  for (const [name, [n]] of groups) {
    const ids = pre.paths.filter(([k]) => name === k).map(([, i]) => i);
    check(ids.length === n && new Set(ids).size === n);
  }
  for (const r of pre.steps) {
    check(typeof r.action === "string" && Object.hasOwn(stageNames, r.action));
    for (const k of ["current", "forecast", "preview", "full", "alternative"])
      check(
        Array.isArray(r[k]) &&
          r[k].length === width &&
          r[k].every(Number.isFinite),
      );
  }
}
function openPreservation(pre) {
  const box = $("preserveStep"),
    path = $("preservePath");
  box.replaceChildren();
  path.replaceChildren();
  const strip = $("preserveStrip");
  strip.replaceChildren();
  let hits = 0,
    missed = 0,
    falseAlarm = 0,
    damaged = 0;
  const distinct = new Set();
  for (const [name, row] of pre.paths)
    path.add(new Option(name + " · row " + row, path.length));
  for (const [i, r] of pre.steps.entries()) {
    box.add(new Option("Step " + (i + 1) + " · " + stageNames[r.action], i));
    let risk = false;
    for (let j = 0; j < r.full.length; j++) {
      if (r.current[j] <= 0) continue;
      if (r.full[j] <= 0) {
        distinct.add(j);
        risk = true;
        damaged++;
        if (r.forecast[j] <= 0) hits++;
        else missed++;
      } else if (r.forecast[j] <= 0) falseAlarm++;
    }
    if (pre.steps.length <= 96) {
      const b = btn(String(i + 1), () => {
        box.selectedIndex = i;
        showPreservation(true);
      });
      b.title = "Step " + (i + 1) + " · " + stageNames[r.action];
      b.className = risk ? "learnDown" : "";
      strip.append(b);
    }
  }
  text(
    "preserveSummary",
    path.length +
      " protected paths · " +
      hits +
      " of " +
      damaged +
      " threats predicted across " +
      distinct.size +
      " distinct prompts · " +
      falseAlarm +
      " false alarms · " +
      missed +
      " misses. Coral marks a threat in the full proposal.",
  );
  box.selectedIndex = Math.max(
    0,
    pre.steps.findIndex(
      (r) => r.action === "repair" || r.full.some((m) => m <= 0),
    ),
  );
  showPreservation(true);
}
function showPreservation(auto) {
  const pre = learnData.preservation,
    i = $("preserveStep").selectedIndex,
    r = pre.steps[i],
    path = $("preservePath");
  if (auto) path.selectedIndex = r.full.indexOf(Math.min(...r.full));
  const j = path.selectedIndex,
    plot = $("preservePlot");
  Array.from($("preserveStrip").children).forEach((b, k) =>
    b.setAttribute("aria-pressed", i === k),
  );
  const result = {
    skip: r.current,
    full: r.full,
    preview: r.preview,
    half: r.alternative,
    repair: r.alternative,
  }[r.action][j];
  const items = [
    ["Before", r.current[j]],
    [pct(pre.preview) + " preview", r.preview[j]],
    ["Forecast", r.forecast[j]],
    ["Full check", r.full[j]],
    ["Committed", result],
  ];
  const span = Math.max(0.00001, ...items.map(([, x]) => Math.abs(x)));
  text("preserveAction", stageNames[r.action] + " · " + pre.policy);
  plot.replaceChildren(
    ...items.map(([label, val]) => {
      const row = el("div"),
        axis = el("div"),
        bar = el("span");
      bar.style.width = (Math.abs(val) / span) * 50 + "%";
      bar.style[val > 0 ? "left" : "right"] = "50%";
      bar.className = val > 0 ? "pos" : "neg";
      axis.append(bar);
      row.append(
        el("span", label),
        axis,
        el("code", (val > 0 ? "+" : "") + val.toFixed(4)),
      );
      return row;
    }),
  );
  const forecast = r.forecast[j] <= 0,
    flip = r.full[j] <= 0;
  const message =
    r.current[j] <= 0
      ? "Already outside the protected margin."
      : forecast === flip
        ? flip
          ? "The warning was correct."
          : "The forecast correctly predicted a positive lead."
        : forecast
          ? "False alarm. The full step stayed positive."
          : "Missed by the forecast. The full check caught the threat.";
  text(
    "preserveReason",
    message +
      " " +
      (result <= 0
        ? "This token path was not preserved."
        : "The committed answer path stayed positive.") +
      (learnData.audit && Object.entries(learnData.audit).some(
        ([name, result]) => name !== "target" && result.lost > 0)
        ? " Verified export blocked. The selected checkpoint lost an answer on the separate audit."
        : " Check the selected checkpoint and audit before exporting."),
  );
}
$("preserveStep").onchange = () => showPreservation(true);
$("preservePath").onchange = () => showPreservation(false);
$("preserveReset").onclick = () => {
  learnData = DATA.preservation;
  text("learnStatus", "");
  openTraining();
};
