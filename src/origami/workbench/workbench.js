"use strict";
const DATA = WORKBENCH_DATA;
const $ = (id) => document.getElementById(id);
const text = (id, s) => ($(id).textContent = s);
const el = (tag, value, cls) => {
  let n = document.createElement(tag);
  n.textContent = value ?? "";
  if (cls) n.className = cls;
  return n;
};
const btn = (s, fn) => {
  let b = el("button", s);
  b.type = "button";
  b.onclick = fn;
  return b;
};
const pct = (x) => (x > 0 && x < 0.0005 ? "<0.1%" : (100 * x).toFixed(1) + "%");
const label = (t) => t.trim() || JSON.stringify(t).replaceAll(" ", "␣");
const icon = (name) => {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "#" + name);
  svg.append(use);
  return svg;
};
let playback = null;
function stopSweep() {
  if (playback === null) return;
  clearInterval(playback);
  playback = null;
  const b = $("play");
  if (b) b.replaceChildren(icon("i-play"), "Play sweep");
  if ($("compare")) $("compare").setAttribute("aria-live", "polite");
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopSweep();
});
let live = Boolean(DATA.custom && DATA.token),
  tab = "lab",
  model = live ? "custom" : "smol",
  depth = 2,
  step = 5,
  input,
  result,
  busy = false;
const example = () => DATA.examples[$("preset").value];
const same = () => JSON.stringify(example()) === JSON.stringify(input);
function options(id, map, val) {
  const s = $(id);
  s.replaceChildren();
  for (let [k, v] of Object.entries(map)) s.add(new Option(v, k));
  if (val) s.value = val;
}
function selected(id, flag) {
  $(id).setAttribute("aria-pressed", flag);
}
// Keep private drafts only in this page. No browser storage or implicit reruns.
const sessions = new Map();
const sessionKey = (preset = $("preset").value) => [tab, live, model, preset].join("/");
const presets = new Map();
function saveView() {
  if (tab === "training" || tab === "sensitivity" || tab === "calibrate" || tab === "proof" || tab === "tickets" || !input) return;
  presets.set(tab + "/" + live, $("preset").value);
  sessions.set(sessionKey(), { input, result, depth, step });
}
const tabs = ["tickets", "lab", "sensitivity", "training", "calibrate", "reader", "proof"];
function setup(preset) {
  for (let key of tabs) selected(key, key === tab);
  stopSweep();
  document.body.dataset.tab = tab;
  const lab = tab === "lab",
    proof = tab === "proof",
    tickets = tab === "tickets";
  $("workspace").hidden = $("controls").hidden = proof || tickets || tab === "training" || tab === "calibrate" || tab === "sensitivity";
  $("trainingPanel").hidden=tab !== "training";
  $("receiverPanel").hidden=tab !== "sensitivity";
  $("calPanel").hidden = tab !== "calibrate";
  $("refunds").hidden = !tickets;
  $("evidence").hidden = !proof;
  text("title", $(tab).textContent.trim());
  document.title = $(tab).textContent.trim() + " · ORIGAMI Workbench";
  if (tab === "training") return openTraining();
  if (tab === "sensitivity") return openReceiver();
  if (tab === "calibrate") return openCalibration();
  if (tickets) {
    text("subtitle", "Does the model follow the facts or the order of the options?");
    $("save").hidden = true;
    text("cost", "Recorded decisions · No live model calls");
    showTicket();
    return;
  }
  text(
    "subtitle",
    proof
      ? "Separate a successful edit from a correct answer."
      : lab
        ? "Learn a relationship from pairs. Try it on a new prompt."
        : "Compare one unedited draft with four ways of reading the source.",
  );
  if (proof) {
    $("save").hidden = true;
    text("cost", "Recorded studies · No model calls");
    return;
  }
  options(
    "preset",
    Object.fromEntries(
      Object.entries(DATA.examples)
        .filter(([k, v]) => "pairs" in v === lab)
        .map(([k]) => [k, k]),
    ),
  );
  if (live) $("preset").add(new Option("Custom inputs", "own"));
  const wanted = preset || presets.get(tab + "/" + live);
  if (wanted) $("preset").value = wanted;
  reset();
}
function reset() {
  if (!live && model === "custom") model = "smol";
  options(
    "model",
    {
      ...DATA.models,
      ...(live && DATA.custom ? { custom: "Custom checkpoint" } : {}),
    },
    model,
  );
  document.body.dataset.mode = live ? "live" : "recorded";
  selected("recorded", !live);
  selected("live", live);
  const saved = sessions.get(sessionKey());
  const blank =
    tab === "lab"
      ? { pairs: [["", ""]], prompt: "" }
      : { passage: "", question: "" };
  input = saved?.input ?? structuredClone(example() ?? blank);
  depth = saved?.depth ?? 2;
  step = saved?.step ?? 5;
  text("inputTitle", tab === "lab" ? "Example pairs" : "Source text");
  text(
    "submit",
    live ? "Run locally" : DATA.token ? "Try your own" : "Live setup",
  );
  $("submit").prepend(icon(live ? "i-play" : DATA.token ? "i-arrow" : "i-book"));
  text(
    "hint",
    live
      ? model === "custom"
        ? "Your local folder · layers detected on run."
        : "Local weights only. First load can take a moment."
      : "Recorded on real weights. No model calls in replay.",
  );
  text("status", "");
  fields();
  show(live ? (saved?.result ?? null) : DATA.records[model][$("preset").value]);
}
function changedInputs() {
  if ($("preset").value !== "own") {
    sessions.delete(sessionKey());
    $("preset").value = "own";
  }
  invalidate();
}
function invalidate() {
  text("status", "");
  show(null);
}
function fields() {
  const box = $("fields");
  box.replaceChildren();
  function field(parent, obj, k, title, n, block = false, area = false) {
    if (!live) {
      if (block) parent.append(el("div", title, "block"));
      const read = el("div", "", "sampleText" + (area ? " passage" : ""));
      if (block) read.textContent = obj[k];
      else {
        // Only emphasize words that differ within this example pair.
        const other = obj[1 - k].split(" ");
        obj[k].split(" ").forEach((word, i) => {
          if (i) read.append(" ");
          read.append(word === other[i] ? word : el("b", word, k ? "b" : "a"));
        });
      }
      parent.append(read);
      return;
    }
    const c = el("textarea");
    if (!area) c.rows = 1;
    c.value = obj[k];
    c.readOnly = !live;
    c.maxLength = n;
    c.required = true;
    c.setAttribute("aria-label", title);
    if (block) {
      const l = el("label", title, "block");
      l.htmlFor = c.id = "f" + k;
      parent.append(l);
    }
    c.spellcheck = false;
    c.oninput = () => {
      obj[k] = c.value;
      changedInputs();
    };
    parent.append(c);
  }
  if (tab === "lab") {
    let titles = el("div", "", "pair");
    titles.append(
      el("div", "Before", "label"),
      el("span"),
      el("div", "After", "label"),
    );
    box.append(titles);
    input.pairs.forEach((pair, i) => {
      let row = el("div", "", "pair");
      field(row, pair, 0, "Before " + (i + 1), 256);
      row.append(icon("i-arrow"));
      field(row, pair, 1, "After " + (i + 1), 256);
      box.append(row);
    });
    if (live) {
      let row = el("div", "", "row");
      function edit(title, fn) {
        let b = btn(title, () => {
          fn();
          fields();
          changedInputs();
        });
        b.className = "link";
        row.append(b);
      }
      if (input.pairs.length < 6)
        edit("+ Add pair", () => input.pairs.push(["", ""]));
      if (input.pairs.length > 1) edit("Remove last", () => input.pairs.pop());
      box.append(row);
    }
    box.append(el("hr"));
    field(box, input, "prompt", "Probe prompt", 512, true);
    box.append(el("p", "Use distinct pairs and a new probe. Repeating one example adds no evidence.", "shared"));
  } else {
    field(box, input, "passage", "Passage", 5000, true, true);
    field(box, input, "question", "Question", 400, true);
  }
}
function show(data) {
  stopSweep();
  result = data;
  const lab = tab === "lab";
  const paired =
    same() && $("preset").value === (lab ? "Color shift" : "Boat color");
  $("bridge").hidden = !paired;
  if (paired) {
    text(
      "lesson",
      lab ? "The boat is still red." : "What if we nudged the model?",
    );
    text("cross", lab ? "Check the source" : "Try the direction");
    $("cross").append(icon("i-arrow"));
    $("cross").onclick = () => {
      saveView();
      tab = lab ? "reader" : "lab";
      setup(lab ? "Boat color" : "Color shift");
      $(tab).focus();
    };
  }
  const box = $("result");
  box.classList.toggle("empty", !data);
  box.replaceChildren();
  $("save").hidden = !result;
  if (!result) {
    text(
      "hint",
      model === "custom"
        ? "Local folder selected · layers detected on run."
        : "Local weights only. First load can take a moment.",
    );
    text("cost", "");
    box.append(
      icon("badge"),
      el("h2", "Ready for a local run"),
      el(
        "p",
        tab === "lab"
          ? "We’ll measure each example, try nine strengths at three layers and check that the original logits return."
          : "One instrumented generation feeds all four readers. No activation edits.",
      ),
      el(
        "p",
        model === "custom"
          ? "Press Run locally to load the selected folder. The model weights stay frozen."
          : "Choose a cached checkpoint and press Run locally. The model weights stay frozen.",
      ),
    );
    return;
  }
  const w = result.work;
  text(
    "cost",
    (live ? "Live" : "Recorded") +
      " · " +
      w.prefills +
      (w.prefills === 1 ? " prompt read · " : " prompt reads · ") +
      w.prompt_tokens +
      " input tokens · " +
      w.generated_tokens +
      " generated · " +
      w.edits +
      " edits",
  );
  if (result.checkpoint) {
    const c = result.checkpoint;
    text(
      "hint",
      c.backend +
        " · " +
        c.device +
        " · " +
        c.depth +
        " blocks · measured " +
        c.layers.join(", ") +
        (result.timing
          ? " · " +
            (result.timing.load_seconds
              ? result.timing.load_seconds.toFixed(2) + "s load"
              : "warm") +
            " · " +
            result.timing.run_seconds.toFixed(2) +
            "s run"
          : ""),
    );
  }
  if (result.layers) labView(box);
  else readerView(box);
}
function labView(box) {
  const item = result.layers[depth];
  box.innerHTML = `
    <div class="row panelHead">
      <h2><svg class="icon" aria-hidden="true"><use href="#i-pulse"/></svg>Next token</h2>
      <div class="layers" role="group" aria-label="Measured layer">
        <span>Layer</span><div id="layers" class="switch"></div>
      </div>
    </div>
    <div class="compare" aria-live="polite" id="compare"></div>
    <div class="legend" id="legend"><span>Probability</span></div>
    <div id="plot"></div>
    <div class="strength">
      <label for="strength">Strength</label>
      <output for="strength" id="power"></output>
      <input type="range" min="0" max="8" id="strength">
      <button id="play"><svg class="icon" aria-hidden="true"><use href="#i-play"/></svg>Play sweep</button>
    </div>
    <div class="note" id="note"></div>`;
  result.layers.forEach(({ layer }, i) => {
    const b = btn(layer, () => {
      depth = i;
      show(result);
      $("layers").children[i].focus({ preventScroll: true });
    });
    b.setAttribute("aria-pressed", i === depth);
    $("layers").append(b);
  });
  item.series.forEach((s, i) => {
    const a = el("b", "", i ? "b" : "a");
    a.title = JSON.stringify(s.token) + " · ID " + s.id;
    $("legend").append(a);
  });
  function seek(n) {
    step = n;
    $("strength").value = step;
    plot(item);
  }
  $("strength").oninput = (e) => {
    stopSweep();
    seek(Number(e.target.value));
  };
  $("plot").onclick = (e) => {
    stopSweep();
    const rect = $("plot").firstChild.getBoundingClientRect();
    const x = (e.clientX - rect.left) * 540 / rect.width;
    seek(Math.max(0, Math.min(8, Math.round((x - 46) / 60))));
  };
  $("play").onclick = () => {
    if (playback !== null) return stopSweep();
    const origin = step;
    $("play").replaceChildren(icon("i-pause"), "Pause");
    seek(0);
    playback = setInterval(() => {
      if (step === 8) {
        stopSweep();
        seek(origin);
      } else seek(step + 1);
    }, 950);
  };
  const note = $("note"), restored = el("span", "", item.restored ? "ok" : "warn");
  restored.append(icon(item.restored ? "i-check" : "i-pulse"),
    item.restored ? "Original logits restored" : "Original logits differ");
  note.append(restored, el("span", item.reads + " reads at this layer"), el("div", "", "effect"));
  const details = el("details");
  details.append(el("summary", "Inspect exact tokens"), el("div", "", "tokenIds"));
  box.append(details);
  seek(step);
}

function plot(item) {
  const value = item.strengths[step].toFixed(1);
  text("power", value);
  $("strength").setAttribute("aria-valuetext", value);
  $("compare").setAttribute("aria-live", playback === null ? "polite" : "off");
  $("strength").style.setProperty("--value", step * 12.5 + "%");
  const top = item.winners[0], now = item.winners[step];
  const explanation = $("note").querySelector(".effect");
  explanation.textContent = !item.restored
    ? "Pause here. Repeat a clean run before using this edit."
    : !step ? "Baseline · no activation change."
    : top.id !== now.id ? "The top token changed. Check the new answer against the source."
    : "Same top token. Its probability " + (now.probability === top.probability
      ? "held steady." : now.probability > top.probability ? "rose." : "fell.");
  if (!item.series.some((s) => s.id === now.id)) {
    explanation.textContent += " The winner is outside the two plotted tokens.";
  }
  const exact = $("result").querySelector(".tokenIds");
  exact.replaceChildren();
  for (const [title, o] of [["Original", top], ["Selected", now]]) {
    exact.append(el("div", title + "  " + JSON.stringify(o.token) + " · ID " + o.id +
      " · " + (o.probability * 100).toFixed(5) + "%"));
  }
  const card = (title, o) => {
    const idx = item.series.findIndex((s) => s.id === o.id);
    const c = el("div", "", "token " + (["a", "b"][idx] || "other"));
    const info = el("div", "", "tokenInfo");
    info.append(el("span", title, "label"), el("b", label(o.token)));
    c.append(info, el("strong", pct(o.probability)));
    if (same() && $("preset").value === "Color shift" && /^(red|blue)$/i.test(o.token.trim())) {
      const boat = icon("boat");
      boat.classList.add(o.token.trim().toLowerCase());
      c.prepend(boat);
    }
    c.title = JSON.stringify(o.token) + " · ID " + o.id;
    return c;
  };
  $("compare").replaceChildren(card("Original", top), icon("i-arrow"), card("At " + value, now));
  const max = Math.max(0.2, Math.ceil(Math.max(...item.winners.map((w) => w.probability)) * 5) / 5);
  const x = (i) => 46 + 60 * i, y = (v) => 176 - v / max * 156;
  let s = '<svg viewBox="0 0 540 208" role="img" aria-label="Next-token probabilities by strength. Use the slider for values."><defs>';
  for (const [i,c] of ["a","b"].entries()) {
    s += `<linearGradient id="area${i}" x2="0" y2="1"><stop stop-color="var(--${c})" stop-opacity=".18"/><stop offset="1" stop-color="var(--${c})" stop-opacity=".015"/></linearGradient>`;
  }
  s += '</defs>';
  for (let i = 0; i <= 4; i++) {
    const v = i * max / 4;
    s += `<path stroke="var(--grid)" stroke-dasharray="3 5" d="M46 ${y(v)}h480"/>
      <text x="35" text-anchor="end" y="${y(v)+4}">${Math.round(v*100)}%</text>`;
  }
  item.strengths.forEach((v, i) => {
    s += `<text class="${i === step ? "tick" : ""}" text-anchor="middle" x="${x(i)}" y="201">${v.toFixed(1)}</text>`;
  });
  s += `<path d="M${x(step)} 8V181" stroke="var(--mint)" stroke-width="1.5" stroke-dasharray="4 4"/>`;
  item.series.forEach(({ values, token }, j) => {
    const color = j ? "var(--b)" : "var(--a)";
    const d = values.map((v, i) => x(i)+","+y(v)).join(" ");
    s += `<path d="M${d}V176H46Z" fill="url(#area${j})"/>
      <polyline points="${d}" stroke="${color}" stroke-linejoin="round" stroke-width="3" fill="none"/>`;
    values.forEach((v, i) => {
      const r = i === step ? 6 : 4.5;
      s += `<g fill="${color}" stroke="var(--surface)" stroke-width="1.6" transform="translate(${x(i)} ${y(v)})">`;
      if (i === step) s += `<circle r="10" fill="var(--surface)" stroke="${color}"/>`;
      s += (j ? `<rect x="-${r}" y="-${r}" width="${2*r}" height="${2*r}" rx="1.5"/>`
        : `<circle r="${r}"/>`) + "</g>";
    });
    $("legend").children[j + 1].textContent = label(token) + " " + (100*values[step]).toFixed(2) + "%";
  });
  $("plot").innerHTML = s + "</svg>";
}

function table(headers, rows) {
  let t = el("table");
  for (let [i, vals] of [headers, ...rows].entries()) {
    let r = t.insertRow();
    for (let v of vals) r.append(el(i ? "td" : "th", v));
  }
  return t;
}
let reversed = false;
function showTicket() {
  const { contract, runs } = DATA.refunds;
  const current = contract.cases.find((c) => c.id === $("ticket").value);
  const order = [...contract.choices];
  if (reversed) order.reverse();
  text("ticketBody", current.question);
  text("expected", current.expected);
  text("order", "A · " + order[0] + "     B · " + order[1]);
  const picks = $("picks");
  picks.replaceChildren();
  const decisions = Object.entries(runs).map(([key, rows]) => {
    const row = rows.find((r) => r.case === current.id && r.order[0] === order[0]);
    const card = el("div", "", "choiceCard");
    const head = el("div", "", "row");
    head.append(el("b", DATA.models[key]), el("span", "First answer", "label"));
    const options = el("div", "", "picks");
    for (const [i, answer] of order.entries()) {
      const picked = answer === row.first;
      const item = el("span", (i ? "B  " : "A  ") + answer, picked ? "pick" : "");
      if (picked) item.append(el("strong", "Picked"));
      options.append(item);
    }
    const correct = row.answer === current.expected;
    const final = el("div", "Final answer · " + (row.answer ?? "Abstain") +
      (correct ? " · Correct" : " · Incorrect"), correct ? "pass" : "fail");
    card.append(head, options, final);
    picks.append(card);
    return row;
  });
  const stages = [
    ["First answer", r => r.first],
    ["Mean over orders", r => r.mean],
    ["After calibration", r => r.calibrated],
    ["Edit alone", r => r.edited],
    ["Proposed", r => r.proposal],
    ["Review", r => r.review == null ? "Skipped" : r.review ? "Accepted" : "Vetoed"],
    ["Final answer", r => r.answer],
    ["Edited layer", r => r.layer],
    ["Scores restored", r => r.restored == null ? "—" : r.restored ? "Yes" : "No"],
    ["Prompt reads", r => r.reads],
  ];
  $("refundTrace").replaceChildren(table(
    ["Stage", ...Object.keys(runs).map(k => DATA.models[k].split(" · ")[0])],
    stages.map(([label, value]) => [label, ...decisions.map(r => value(r) ?? "—")]),
  ));
  text("lessonTicket", current.id === "other-ticket" && reversed
    ? "SmolLM2 changed its answer. Averaging the two orders already favored Sent. The edit alone still picked Pending."
    : "Across the eight first answers, SmolLM2 always picked B. Qwen2.5 always picked Pending. Neither model passed every check.");
}
$("ticket").onchange = showTicket;
$("swap").onclick = () => {
  reversed = !reversed;
  showTicket();
};
function readerView(box) {
  const answers = result.answers;
  const chars = Array.from(input.passage);
  const title = el("h2");
  title.append(icon("i-file"), "Source check");
  const draft = el("div", "", "draft");
  draft.append(el("span", "Model draft", "label"), el("b", answers.protect.draft || "—"));
  const quote = el("div", "", "quote");
  quote.setAttribute("aria-live", "polite");
  const explanation = el("p", "", "explanation");
  const detail = el("details");
  const methods = Object.keys(answers);
  const rows = methods.map((key) => [key, answers[key].text || "—", answers[key].action]);
  const choices = table(["Reader", "Answer", "Action"], rows);
  draft.append(el("p", "Preserve keeps the draft. A quote can name the wrong subject. Check the event and the subject before accepting.", "shared"));
  function select(key) {
    const p = answers[key];
    const name = key[0].toUpperCase() + key.slice(1);
    for (const b of choices.querySelectorAll("button")) {
      const picked = b.dataset.key === key;
      b.setAttribute("aria-pressed", picked);
      b.closest("tr").classList.toggle("chosen", picked);
    }
    quote.replaceChildren();
    if (p.text) {
      quote.append(chars.slice(0, p.start).join(""), el("mark", p.text), chars.slice(p.end).join(""));
    } else quote.textContent = input.passage;
    // Keep the selected source span visible without scrolling the surrounding page.
    const mark = quote.querySelector("mark");
    if (mark) {
      const y = mark.getBoundingClientRect().top - quote.getBoundingClientRect().top;
      quote.scrollTop += y - quote.clientHeight / 2 + mark.offsetHeight / 2;
    } else quote.scrollTop = 0;
    explanation.textContent = p.text
      ? name + " selected characters [" + p.start + ", " + p.end + "). Check that the quote belongs to the right subject."
      : name + " abstained. The other readers may still select an unsupported quote.";
    detail.hidden = !(p.control.runner || p.text);
    detail.replaceChildren(el("summary", "Inspect the surrounding text"));
    function excerpt(title, [start, end]) {
      let left = start, right = end;
      const boundary = (i) => chars[i] === "\n" ||
        (/[.!?]/.test(chars[i]) && /\s/.test(chars[i + 1] || " "));
      while (left > 0 && !boundary(left - 1)) left--;
      while (right < chars.length && !boundary(right)) right++;
      const line = el("p", "", "context");
      line.append(el("strong", title + " · "), chars.slice(left, start).join(""),
        el("mark", chars.slice(start, end).join("")), chars.slice(end, right).join(""));
      detail.append(line);
    }
    if (p.text) excerpt("Selected", [p.start, p.end]);
    if (p.control.runner) excerpt("Ranker runner-up", p.control.runner);
    detail.append(el("p", "Context uses punctuation and line breaks. A preserved draft may differ from the ranker’s first choice.", "shared"));
  }
  methods.forEach((key,i) => {
    const b = btn(key, () => select(key));
    b.dataset.key = key;
    const row = choices.rows[i + 1];
    row.cells[0].replaceChildren(b);
    row.onclick = (e) => {
      if (!b.contains(e.target)) select(key);
    };
  });
  box.append(title, draft, quote, el("p", "Choose a reader to inspect its quote. All four share one generation.", "shared"), choices);
  if (same()) {
    const lesson = {
      "Missing evidence": "Preset check. No music winner is named. Any name here is unsupported.",
      "Boat color": "The boat is red. Blue belongs to the kayak. This read uses no edit from Direction lab.",
      "Train schedule": "Check the morning departure against Willow Creek.",
    }[$("preset").value];
    box.append(el("p", lesson, $("preset").value === "Missing evidence" ? "warn" : "verify"));
  }
  if (answers.protect.text && Object.values(answers).every((a) => a.text === answers.protect.text)) {
    box.append(el("p", "All four selected the same text. Agreement can repeat a mistake.", "shared"));
  }
  box.append(explanation, detail);
  select("protect");
}

function dialog(code, offline = false) {
  stopSweep();
  text("dialogTitle", code ? "Run in Python" : offline ? "Start a live session" : "Quick guide");
  $("snippet").hidden = !code;
  $("help").hidden = !!code;
  if (code) {
    text("code", code);
    text(
      "codeTip",
      model === "custom"
        ? "Replace the folder placeholder locally. The browser never receives your path."
        : "Requires this checkpoint in your local cache and its matching backend.",
    );
    text("copy", "Copy Python");
  }
  $("offline").hidden = !offline;
  $("modal").showModal();
  $("modal").scrollTop = 0;
}
$("python").onclick = () => {
  const js = JSON.stringify;
  const name = model === "custom" ? "/path/to/checkpoint" : model;
  const arg = js(name) + (model === "custom" && DATA.backend !== "auto" ? ", backend=" + js(DATA.backend) : "");
  dialog(
    "import origami\n\n" +
      (tab === "lab"
        ? "with origami.from_pretrained(" +
          arg +
          ") as m:\n    print(m.info['layers'])\n    relation = m.learn(" +
          js(input.pairs) +
          ")\n    for layer in m.layers:\n        print(m.sweep(" +
          js(input.prompt) +
          ", relation, layer=layer))"
        : "with origami.autonomous(" +
          arg +
          ") as bot:\n    answers = bot.compare_readers(" +
          js(input.passage) +
          ", " +
          js(input.question) +
          ')\n    print(answers["protect"].draft)\n    for policy, a in answers.items():\n        print(policy, a.text, a.action, a.start, a.end)'),
  );
};
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("code").textContent);
    text("copy", "Copied");
  } catch {
    const r = document.createRange();
    r.selectNodeContents($("code"));
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(r);
    text("copy", "Selected · use Copy");
  }
};
$("guide").onclick = () => dialog();
$("close").onclick = () => $("modal").close();
$("save").onclick = () => {
  if (tab === "sensitivity") return exportReceiver();
  if (tab === "calibrate") return exportCalibration();
  let a = el("a");
  a.href = URL.createObjectURL(
    new Blob(
      [
        JSON.stringify(
          {
            version: DATA.version,
            source: live ? "live" : "recorded",
            model,
            input,
            result,
          },
          null,
          2,
        ),
      ],
      { type: "application/json" },
    ),
  );
  a.download = "origami-" + model + "-" + tab + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 3000);
};
function mode(flag) {
  if (flag && !DATA.token) return dialog(null, true);
  if (flag !== live) {
    const current = $("preset").value;
    saveView();
    live = flag;
    if (live && DATA.custom) model = "custom";
    const draft = live && presets.get(tab + "/true") === "own" && sessions.has(sessionKey("own"));
    setup(draft || current === "own" ? undefined : current);
  }
}
$("recorded").onclick = () => mode(false);
$("live").onclick = () => mode(true);
$("model").onchange = (e) => {
  if (live) {
    saveView();
    // Carry inputs across checkpoints without mutating the earlier session.
    input = structuredClone(input);
    model = e.target.value;
    text(
      "hint",
      model === "custom"
        ? "Your local folder · layers detected on run."
        : "Local weights only. First load can take a moment.",
    );
    invalidate();
  } else {
    model = e.target.value;
    reset();
  }
};
$("preset").onchange = () => {
  // Explicit preset changes start from a clean copy.
  sessions.delete(sessionKey());
  reset();
};
for (let key of tabs)
  $(key).onclick = () => {
    if (tab !== key) {
      saveView();
      tab = key;
      setup();
    }
  };
async function request(unload) {
  if (busy) return;
  stopSweep();
  busy = true;
  const controls = document.querySelectorAll(
    "button:not(dialog button):not(#guide),input,textarea,select",
  );
  controls.forEach((c) => (c.disabled = true));
  text("status", unload ? "Unloading…" : "Measuring on your machine…");
  if (!unload) {
    show(null);
    $("result").replaceChildren(
      icon("badge"),
      el("h2", "Running locally…"),
      el("p", "Loading or reusing the checkpoint and measuring your inputs."),
    );
  }
  try {
    const res = await fetch(unload ? "/unload" : "/run", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Origami": DATA.token },
      body: JSON.stringify(unload ? {} : { model, inputs: input }),
    });
    const data = await res.json();
    if (!res.ok)
      throw Error(data.error || "Session expired. Reload the workbench.");
    $("unload").hidden = unload;
    text("machine", unload ? "Model unloaded" : $("model").selectedOptions[0].text + " loaded");
    if (!unload) show(data);
    if (unload) {
      // A saved result can still be inspected after its model has been released.
      if (live && result) text("hint", "Model unloaded. Showing the last measurements.");
    }
    text("status", "");
  } catch (e) {
    if (!unload) {
      show(null);
      // A failed run may still have opened a checkpoint.
      $("unload").hidden = false;
      text("machine", "Model status unknown");
    }
    text("status", e.message);
  } finally {
    controls.forEach((c) => (c.disabled = false));
    busy = false;
  }
}
$("form").onsubmit = (e) => {
  e.preventDefault();
  if (live) request(false);
  else mode(true);
};
$("unload").onclick = () => tab === "sensitivity" ? rxRequest(true) : tab === "calibrate" ? calRequest("unload") : request(true);
$("revisit").onclick = () => {
  tab = "lab";
  live = false;
  model = "smol";
  sessions.delete("lab/false/smol/Color shift");
  setup("Color shift");
  $("strength").focus();
};
$("theme").onclick = () => {
  const light = document.body.classList.toggle("light");
  const next = "Use " + (light ? "dark" : "light") + " theme";
  $("theme").replaceChildren(icon(light ? "i-moon" : "i-sun"));
  $("theme").title = next;
  $("theme").setAttribute("aria-label", next);
};
/*CALIBRATION*/
/*RECEIVER*/
/*TRAINING*/
text(
  "version",
  "ORIGAMI " +
    DATA.version +
    " · " +
    (DATA.token ? "Local workbench" : "Offline replay"),
);
$("checks").append(
  table(
    ["Layer", "Original", "At 0.5", "Restored"],
    DATA.records.smol["Color shift"].layers.map((l) => [
      l.layer,
      ...[0, 5].map(
        (i) => label(l.winners[i].token) + " " + pct(l.winners[i].probability),
      ),
      l.restored ? "Yes" : "No",
    ]),
  ),
);
setup();
if (DATA.localEvolution) {
  learnData = validateEvolution(DATA.localEvolution);
  $("training").click();
}
