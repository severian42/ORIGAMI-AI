// Live inputs stay in this page. Export deliberately includes the task.
let rxData = null;
const rxId = () => $("rxMode").value;
const rxClassifier = () => ["classifier", "nli"].includes(rxId());
const rxLive = () => !["grammar", "nli"].includes(rxId());
const rxTasks = new Map();
function openReceiver() {
  text(
    "subtitle",
    "Can the remaining layers use this information? Swap one token’s internal state and measure the answer.",
  );
  if (!$("rxMode").options.length) {
    options("rxMode", { grammar: "Replay · SmolLM2", nli: "Replay · DeBERTa" });
    if (DATA.token) {
      if (DATA.classifier) $("rxMode").add(new Option("Live · Local classifier", "classifier"));
      if (DATA.custom) $("rxMode").add(new Option("Live · Custom decoder", "custom"));
      for (const [key, name] of Object.entries(DATA.models))
        $("rxMode").add(new Option("Live · " + name, key));
    }
    loadReceiver();
  } else showReceiver();
}
function loadReceiver() {
  const cli = rxClassifier(),
    edit = rxLive();
  const sample = DATA.receiverTasks[Number(cli)];
  const t = rxTasks.get(rxId()) || structuredClone(sample);
  rxTasks.set(rxId(), t);
  text(
    "rxHint",
    cli
      ? "The classifier reads a text or a pair. Clear the second field for single-text classification. Use an exact class label."
      : "Choose two single-token completions. Keep their leading spaces. The target is the completion you want to test.",
  );
  const box = $("rxInputs");
  box.replaceChildren();
  function field(name, key, value, fn, multi = false) {
    const holder = el("label", name),
      node = el(multi ? "textarea" : "input");
    node.id = "rx" + key;
    node.value = value;
    node.readOnly = !edit;
    if (multi) node.rows = 2;
    node.oninput = () => {
      fn(node.value);
      rxReset();
    };
    holder.append(node);
    return holder;
  }
  for (const k of ["source", "donor"]) {
    const name =
      k === "source" ? "Source · original input" : "Donor · contains the desired information";
    if (cli) {
      box.append(
        field(name, k, t[k][0], (v) => (t[k][0] = v), true),
        field("Second text (optional)", k + "Pair", t[k][1], (v) => (t[k][1] = v), true),
      );
    } else box.append(field(name, k, t[k], (v) => (t[k] = v), true));
  }
  if (!cli) {
    const line = el("div", "", "rxSettings");
    for (let i = 0; i < 2; i++)
      line.append(
        field("Completion " + (i + 1), "Choice" + i, t.choices[i], (v) => (t.choices[i] = v)),
      );
    box.append(line);
  }
  const row = el("div", "", "rxSettings");
  row.append(
    field(cli ? "Target class" : "Target completion", "Target", t.target, (v) => (t.target = v)),
    field("Minimum margin gain", "Gain", t.min_gain, (v) => (t.min_gain = v)),
  );
  box.append(row);
  $("rxPlan").value = t.plan ?? JSON.stringify(t.control, null, 2);
  $("rxLearn").checked = t.learn ?? !edit;
  $("rxLearn").disabled = !edit;
  $("rxStrength").value = t.strength;
  $("rxDrift").value = t.max_interference;
  for (const [id, k] of [
    ["rxPlan", "plan"],
    ["rxStrength", "strength"],
    ["rxDrift", "max_interference"],
    ["rxLearn", "learn"],
  ]) {
    const node = $(id);
    node.readOnly = !edit;
    node.oninput = () => {
      t[k] = k === "learn" ? node.checked : node.value;
      rxReset();
    };
  }
  $("rxRun").hidden = !edit;
  rxData = edit ? null : DATA.receivers[Number(cli)];
  text("rxStatus", "");
  showReceiver();
}
function rxReset() {
  rxData = null;
  text("rxStatus", "");
  showReceiver();
}
$("rxMode").onchange = loadReceiver;
function rxSpec() {
  const { plan, learn, ...s } = structuredClone(rxTasks.get(rxId()));
  if (rxClassifier()) for (const k of ["source", "donor"]) if (!s[k][1]) s[k] = s[k][0];
  for (const k of ["min_gain", "max_interference", "strength"]) {
    if (!String(s[k]).trim() || !Number.isFinite(Number(s[k])))
      throw Error("Enter a number for " + k);
    s[k] = Number(s[k]);
  }
  s.control = $("rxLearn").checked ? JSON.parse($("rxPlan").value) : null;
  if ($("rxLearn").checked) {
    const c = s.control;
    const valid = (x) => typeof x === "string" && x.trim();
    const input = (x) =>
      valid(x) || (rxClassifier() && Array.isArray(x) && x.length === 2 && x.every(valid));
    if (
      !c ||
      Object.keys(c).length !== 3 ||
      !Array.isArray(c.pairs) ||
      c.pairs.length < 1 ||
      c.pairs.length > 6 ||
      !c.pairs.every((r) => Array.isArray(r) && r.length === 2 && r.every(input)) ||
      !Array.isArray(c.protect) ||
      c.protect.length < 1 ||
      c.protect.length > 4 ||
      !c.protect.every(input) ||
      !input(c.verify_on)
    )
      throw Error(
        "Direction test needs 1–6 pairs, verify_on and 1–4 protected inputs. Clear the checkbox for a donor-only test.",
      );
  }
  return s;
}
function showReceiver() {
  const d = rxData,
    box = $("rxReport");
  box.replaceChildren();
  $("save").hidden = !d;
  if (!d) {
    text("cost", "No live result");
    box.append(
      el("h2", "Start with a real donor"),
      el(
        "p",
        "The test replaces one internal vector at each block. It checks an unchanged copy first, then restores the original scores after every swap.",
        "calHelp",
      ),
      el(
        "p",
        "Enable the direction test to measure whether a learned change also works on a separate input without disturbing protected examples.",
        "calQuote",
      ),
    );
    return;
  }
  const n = (x) => Number(x.toFixed(5)).toString(),
    plus = (x) => (x > 0 ? "+" : "") + n(x);
  const printWinner = (v) => (v.winner === null ? "Tie" : v.winner.trim());
  const status = {
    local_control: "Local control observed",
    preserve: "Preserve the original",
    inconclusive: "Check the donor",
    responsive: "Receiver responds",
  };
  const reasons = {
    measured_gain:
      "A real donor improved the target margin before the final block. A learned direction still needs testing.",
    final_only: "Only the final block met the gain threshold. Earlier swaps were insufficient.",
    control_failed:
      "No measured site passed every test. Compare transfer, reverse direction and protected drift below.",
    passed_panel:
      "At least one layer passed this panel. Verify on independent cases before deployment.",
    weak_or_wrong_donor: "The donor must favor the target and clear the minimum gain.",
    final_donor_mismatch:
      "The final swap did not reproduce the donor scores. Treat this interface as unverified.",
  };
  text(
    "cost",
    (rxLive() ? "Live" : "Replay") +
      " · " +
      d.total_work.prefills +
      " prefills · " +
      d.total_work.prompt_tokens +
      " tokens · " +
      d.total_work.edits +
      " temporary writes",
  );
  box.append(
    el(
      "div",
      (rxLive() ? "Live" : "Replay") + " · " + d.checkpoint.backend + " · " + d.position,
      "label",
    ),
    el("h2", status[d.action]),
    el("p", reasons[d.reason], "calHelp"),
  );
  box.append(
    el(
      "div",
      "Source chooses “" +
        printWinner(d.baseline) +
        "” (" +
        n(d.baseline.margin) +
        "). Donor chooses “" +
        printWinner(d.reference) +
        "” (" +
        n(d.reference.margin) +
        ").",
      "calQuote",
    ),
  );
  if (d.controls.length && d.reason === "control_failed") {
    const transfer = d.controls.filter((c) => c.source.passed && c.verification.passed);
    const safe = transfer.filter((c) => c.protected.every((p) => p.passed));
    const why = !transfer.length
      ? "No direction cleared both source and transfer against its reverse."
      : !safe.length
        ? "The edit transferred, but every transferring layer disturbed a protected response."
        : "The learned edit passed somewhere without a matching donor response.";
    box.append(el("p", why, "calHelp"));
  }
  box.append(
    el("h3", "What changes with a real donor?"),
    el(
      "p",
      "Change in the logit margin for “" +
        d.target.trim() +
        "” over its strongest alternative. Right helps. Left hurts. Blue marks the final block.",
      "calHelp",
    ),
  );
  const scale = Math.max(...d.sites.map((s) => Math.abs(s.donor.gain)), 0.00001);
  const chart = el("div");
  for (const s of d.sites) {
    const row = el("div", "", "rxSite"),
      track = el("div", "", "rxTrack"),
      bar = el("i"),
      g = s.donor.gain;
    bar.style.width = (50 * Math.abs(g)) / scale + "%";
    bar.style.left = 50 + (50 * Math.min(g, 0)) / scale + "%";
    if (g < 0) bar.style.background = "var(--a)";
    track.append(bar);
    row.append(el("span", "Block " + s.layer), track, el("b", plus(g)));
    chart.append(row);
  }
  box.append(chart);
  function grid(head, rows) {
    const wrap = el("div", "", "rxScroll");
    wrap.append(table(head, rows));
    box.append(wrap);
  }
  grid(
    ["Block", "Winner", "Gain met", "Exact donor"],
    d.sites.map((s) => [
      s.layer,
      printWinner(s.donor),
      s.sensitive ? "Yes" : "No",
      s.matches_reference ? "Yes" : "No",
    ]),
  );
  if (d.controls.length) {
    box.append(
      el("h3", "Does the learned direction transfer?"),
      el(
        "p",
        "Compare margin gains on the source and a separate input. The reverse edit must do worse. Protected examples must keep their winners and drift by at most " +
          n(d.settings.max_interference) +
          ".",
        "calHelp",
      ),
    );
    grid(
      ["Block", "Source", "Transfer", "Max drift", "Eligible"],
      d.controls.map((c) => [
        c.layer,
        plus(c.source.forward.gain),
        plus(c.verification.forward.gain),
        n(Math.max(...c.protected.map((p) => Math.abs(p.forward.gain)))),
        c.eligible ? "Yes" : "No",
      ]),
    );
    for (const c of d.controls) {
      const details = el("details"),
        diag = d.diagnostics.find((v) => v.layer === c.layer);
      details.append(
        el(
          "summary",
          "Block " +
            c.layer +
            " · inverse " +
            diag.status +
            " · " +
            (c.passed ? "direction passed" : "direction failed"),
        ),
      );
      for (const [i, k] of ["source", "verification"].entries()) {
        const v = c[k];
        details.append(
          el(
            "p",
            k +
              " · forward " +
              plus(v.forward.gain) +
              " · reverse " +
              plus(v.reverse.gain) +
              " · " +
              (v.passed ? "pass" : "fail"),
            "calHelp",
          ),
        );
      }
      c.protected.forEach((v, i) =>
        details.append(
          el(
            "p",
            "Guard " +
              (i + 1) +
              " · " +
              printWinner(v.before) +
              " → " +
              printWinner(v.forward) +
              " · drift " +
              plus(v.forward.gain) +
              " · " +
              (v.passed ? "pass" : "fail"),
            "calHelp",
          ),
        ),
      );
      details.append(
        el(
          "p",
          "Inverse ray distance " +
            n(diag.paths[0].distances[0]) +
            ". This diagnostic is separate from the forward edit.",
          "calHelp",
        ),
      );
      box.append(details);
    }
  }
  box.append(
    el(
      "p",
      "Identity and restoration checks passed. A successful swap measures influence on this input. It cannot establish correctness.",
      "calQuote",
    ),
  );
}
async function rxRequest(unload) {
  if (busy || !DATA.token) return;
  let body = {};
  if (!unload) {
    rxReset();
    try {
      body = { model: rxId(), inputs: { receiver: rxSpec() } };
    } catch (e) {
      return text("rxStatus", e.message);
    }
  }
  busy = true;
  const controls = [
    ...document.querySelectorAll(
      "button:enabled:not(dialog button),input:enabled,textarea:enabled,select:enabled",
    ),
  ];
  controls.forEach((c) => (c.disabled = true));
  text("rxStatus", unload ? "Unloading…" : "Running local probes and checking restoration…");
  try {
    const res = await fetch(unload ? "/unload" : "/run", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Origami": DATA.token },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw Error(data.error || "Reload the Workbench.");
    $("unload").hidden = unload;
    text("machine", unload ? "Model unloaded" : $("rxMode").selectedOptions[0].text + " loaded");
    if (!unload) {
      rxData = data;
      showReceiver();
      $("rxReport").focus();
    }
    text("rxStatus", "");
  } catch (e) {
    $("unload").hidden = false;
    text("machine", "Check model status");
    text("rxStatus", e.message);
  } finally {
    busy = false;
    controls.forEach((c) => (c.disabled = false));
  }
}
$("rxRun").onclick = () => rxRequest(false);
function exportReceiver() {
  if (rxData)
    saveTaskJSON(
      {
        version: DATA.version,
        model: rxId(),
        source: rxLive() ? "live" : "recorded",
        input: rxSpec(),
        result: rxData,
      },
      "origami-receiver.json",
    );
}
$("rxCode").onclick = () => {
  try {
    const s = rxSpec(),
      cls = rxClassifier(),
      q = JSON.stringify;
    const item = (x) => (Array.isArray(x) ? "(" + x.map((y) => q(y)).join(", ") + ")" : q(x));
    const id =
      rxId() === "nli"
        ? "cross-encoder/nli-deberta-v3-base"
        : rxId() === "grammar"
          ? "smollm2"
          : ["classifier", "custom"].includes(rxId())
            ? "/path/to/checkpoint"
            : rxId();
    const backend = rxId() === "grammar" ? "hf" : rxId() === "custom" ? DATA.backend : "auto";
    let code =
      "import origami\n\nwith origami." +
      (cls ? "from_classifier(" : "from_pretrained(") +
      q(id) +
      (cls ? "" : ", backend=" + q(backend)) +
      (rxId() === "grammar" ? ', device="cpu"' : "") +
      ") as m:\n";
    let extra = "";
    if (s.control) {
      const c = s.control;
      code +=
        "    direction = m.learn([" +
        c.pairs.map((row) => "(" + row.map(item).join(", ") + ")").join(", ") +
        "])\n";
      extra =
        ",\n        relation=direction, strength=" +
        s.strength +
        ",\n        verify_on=" +
        item(c.verify_on) +
        ", protect=[" +
        c.protect.map(item).join(", ") +
        "],\n        max_interference=" +
        s.max_interference;
    }
    code +=
      "    report = m.sensitivity(\n        " +
      item(s.source) +
      ", " +
      item(s.donor) +
      ",\n        target=" +
      q(s.target) +
      (cls ? "" : ", choices=" + q(s.choices)) +
      ", min_gain=" +
      s.min_gain +
      extra +
      ",\n    )\n    print(report.inspect())";
    dialog(code);
    if (["classifier", "custom"].includes(rxId()))
      text("codeTip", "Replace the folder placeholder with your trusted local checkpoint.");
  } catch (e) {
    text("rxStatus", e.message);
  }
};
