// Reports are plain local data. Never evaluate uploaded content or send it to the server.
let learnData = DATA.training;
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
  $("save").hidden = true;
  text(
    "subtitle",
    "Follow a sequence of updates. Check where new learning costs an earlier skill.",
  );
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
    const d = validateLearning(JSON.parse(await file.text()));
    learnData = d;
    if (tab === "training") openTraining();
    text("learnStatus", "Report loaded locally.");
  } catch {
    text(
      "learnStatus",
      "Could not read this file. Use an ORIGAMI training report under 8 MB. The previous report is still open.",
    );
  }
};
