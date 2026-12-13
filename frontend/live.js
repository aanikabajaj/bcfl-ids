(() => {
  const $ = (id) => document.getElementById(id);
  const MAX_POINTS = 300;
  const COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5bd6", "#d6a21b", "#c2427a", "#3aa7b8", "#7a8a2a", "#6b6b6b"];
  const state = { running: false, devices: [], names: {}, series: {}, threshold: null, segments: [], ws: null, fam: {}, delays: [] };

  async function api(path, options) {
    const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
    return res.json();
  }

  function fmt(x, d = 2) { return x == null ? "-" : Number(x).toFixed(d); }
  function pct(x, d = 1) { return x == null ? "-" : (100 * x).toFixed(d) + "%"; }

  function setControls(running) {
    state.running = running;
    $("go").textContent = running ? "Stop" : "Start";
    $("scenario").disabled = running;
    $("mode").disabled = running;
    $("fed").disabled = running;
    $("atk").disabled = running;
    $("natk").disabled = running;
    $("guard").disabled = running;
    $("extra").disabled = running;
    $("newDest").disabled = running;
    $("realFed").disabled = running;
    $("realFedDevice").disabled = running;
    $("realVerify").disabled = running;
    $("realZk").disabled = running;
    $("realZkProver").disabled = running;
    $("realChain").disabled = running;
    showScenario();
    if (!running) showOperator(null);
  }

  function showScenario() {
    const lab = state.mode === "lab", s = $("scenario").value;
    $("operatorPanel").hidden = !(lab && s === "lab_change");
    $("slowPanel").hidden = !(lab && s === "lab_slow");
  }

  function showOperator(op) {
    const running = state.running && $("scenario").value === "lab_change";
    const stage = op ? op.stage : "ready";
    $("change").disabled = !(running && op && stage === "ready");
    $("confirm").disabled = !(running && stage === "changed");
    $("mistakes").disabled = running && stage !== "ready" && stage !== "changed";
    if (!op) return;                      // stopped: keep the last status text on screen
    let text = { ready: "Normal behaviour. Simulate the change when you like.", changed: "The change is running. False alarms should rise; confirm it as normal.",
      retraining: "Re-training every device (the stream pauses)..." }[stage];
    if (stage === "collecting") text = `Confirmed. Collecting normal traffic: ${Math.ceil(op.seconds_left)} s of stream time left.`;
    if (stage === "done") {
      const kept = op.result.kept_old_model.map((d) => state.names[d] || d);
      text = `Done: ${Object.keys(op.result.retrained).length} devices re-trained` + (kept.length ? `; too little traffic, old model kept: ${kept.join(", ")}.` : ".");
    }
    $("opStatus").textContent = text;
  }

  function showFigures(m) {
    if (m.recent) {
      const r = m.recent;
      $("recent").textContent = `false alarms ${r.benign_rows ? pct(r.fp / r.benign_rows, 2) : "-"} of normal rows, attacks ${r.attack_rows ? pct(r.tp / r.attack_rows) : "-"} flagged`;
    }
    if (m.slow) {
      $("slowShare").textContent = m.slow.total ? pct(m.slow.alerted / m.slow.total) : "-";
      $("slowSub").textContent = m.slow.total ? `${m.slow.alerted.toLocaleString()} of ${m.slow.total.toLocaleString()} rows` : "";
    }
    if (m.operator) showOperator(m.operator);
  }

  function showHeld(status) {
    const note = $("rounds").querySelector(".note");
    if (status.running && status.rounds_held && note) note.textContent = "Rounds are off with safeguards on: the model does not change.";
  }

  function setMode(mode) {
    state.mode = mode;
    $("mode").value = mode;
    $("labOpts").hidden = mode !== "lab";
    $("realOpts").hidden = mode !== "real";
    $("rateWrap").hidden = mode !== "replay";
    $("roundsPanel").hidden = mode !== "lab" && mode !== "real";
    showScenario();
    $("modeNote").textContent = mode === "lab"
      ? "Packets from the virtual lab go through the feature extractor and a lab-trained autoencoder, one edge agent per device. The traffic is simulated; every other stage is the real pipeline."
      : mode === "real"
      ? "Real packets from the user's own devices (real_device/), each scored by a detector fitted to that device's own normal traffic. Reads the newest real_device capture, live if one is running. With \"federate a real round\" on, the chosen device also takes part in an ordinary federated round (the project's own trust gate, ledger and, with the second box, signing and IPFS), starting from its own fitted model; every other device always stays on its own model, outside federation."
      : "Recorded N-BaIoT traffic replayed through the autoencoder at a chosen rate. The pipeline is live; the traffic is a recording.";
  }

  function onRound(m) {
    $("proofStatus").hidden = true;
    const feed = $("rounds"); if (feed.querySelector(".note")) feed.innerHTML = "";
    const div = document.createElement("div"); div.className = "alert"; div.style.borderLeftColor = "var(--accent)"; div.style.background = "var(--raised)";
    if (m.skipped) div.innerHTML = `<b>Round ${m.round} skipped</b><small>${m.skipped}</small>`;
    else {
      const rej = m.rejected && m.rejected.length ? `rejected by the trust gate: ${m.rejected.map((d) => state.names[d] || d).join(", ")}` : "no update rejected";
      if (m.rejected_model) {
        div.innerHTML = `<b>Round ${m.round}: model v${m.version} was NOT installed</b><small>${m.rejected_model} The previous model stays live.</small>`;
        feed.prepend(div); return;
      }
      const checked = m.hash_check ? `. Model hash matched ${m.hash_check}` : "";
      const rep = m.reputation ? Object.entries(m.reputation).map(([d, r]) => `${state.names[d] || d}: ${r}`).join(", ") : "";
      const failed = m.failed_agents && m.failed_agents.length ? `. Left out of this round: ${m.failed_agents.map((f) => (state.names[f.device] || f.device) + " (" + f.error + ")").join("; ")}` : "";
      div.innerHTML = `<b>Round ${m.round}: model v${m.version} is live</b> (${m.accepted} of ${(m.participants || []).length} updates accepted, ${m.seconds}s, new threshold ${Number(m.threshold).toPrecision(3)}${m.threshold_clamped ? ", clamped" : ""}, via ${m.transport || "local"})<small>${rej}${failed}${checked}${proofLine(m)}<br>reputation after this round: ${rep}</small>`;
    }
    feed.prepend(div); while (feed.children.length > 20) feed.lastChild.remove();
  }

  function proofLine(m) {
    if (!m.proofs) return "";
    const one = ([d, p]) => `${state.names[d] || d}: ` + (!p.proved ? `no proof (${p.reason || "not given"})` : p.size_ok === false || p.direction_ok === false
      ? `proved, outside the ${[p.size_ok === false ? "size" : "", p.direction_ok === false ? "direction" : ""].filter(Boolean).join(" and ")} rule` : "proved, within both rules");
    const all = Object.entries(m.proofs);
    return `<br>zero-knowledge: ${all.filter(([, p]) => p.proved).length} of ${all.length} updates proved. ${all.map(one).join("; ")}`;
  }
  function onProving() {
    const p = $("proofStatus"); p.hidden = false;
    p.textContent = "A round is running: the devices are proving their updates. This takes a few minutes; detection carries on with the current model.";
  }
  function onVerify(m) {
    const p = $("verifyResult"); p.hidden = false;
    // textContent, not innerHTML: problem texts can quote error messages
    const first = (m.problems || []).slice(0, 3).map((x) => `round ${x.round}${x.client ? `, ${state.names[x.client] || x.client}` : ""}: ${x.problem}`).join("; ");
    p.textContent = m.valid
      ? `Re-check passed: ${m.rounds_checked} rounds replayed from ${m.files_checked} stored files (${m.ipfs_files} on IPFS), verdicts, models and thresholds agree. Ledger read from ${m.ledger_read_from}.${m.zk ? ` ${m.zk.chunks_verified} zero-knowledge proofs verified again, for ${m.zk.updates_proved} updates.` : ""}`
      : m.rounds_checked ? `Re-check FAILED: ${first}` : `Nothing to re-check: no round ran. With safeguards on, rounds are off; choose "rounds forced".`;
  }

  function onRoundFailed(m) {
    const feed = $("rounds"); if (feed.querySelector(".note")) feed.innerHTML = "";
    const div = document.createElement("div"); div.className = "alert"; div.innerHTML = `<b>A round failed; the previous model stays live</b><small>${m.error}</small>`;
    feed.prepend(div);
  }

  function updateCounters(c, status) {
    const attackRows = c.tp + c.fn, benignRows = c.fp + c.tn;
    $("tpr").textContent = attackRows ? pct(c.tp / attackRows) : "-";
    $("tprSub").textContent = `${c.tp.toLocaleString()} of ${attackRows.toLocaleString()} attack rows flagged`;
    $("fpr").textContent = benignRows ? pct(c.fp / benignRows, 2) : "-";
    $("fprSub").textContent = `${c.fp.toLocaleString()} of ${benignRows.toLocaleString()} benign rows flagged`;
  }

  function draw() {
    const cv = $("chart"), ctx = cv.getContext("2d");
    const cs = getComputedStyle(document.documentElement);
    const W = cv.width = cv.clientWidth * devicePixelRatio, H = cv.height = cv.clientHeight * devicePixelRatio;
    ctx.clearRect(0, 0, W, H);
    ctx.font = `${11 * devicePixelRatio}px system-ui`;
    const pad = { l: 48 * devicePixelRatio, r: 8 * devicePixelRatio, t: 8 * devicePixelRatio, b: 20 * devicePixelRatio };
    const all = state.devices.flatMap((d) => state.series[d] || []).filter((v) => v > 0);
    if (!all.length || state.threshold == null) return;
    const lo = Math.log10(Math.min(...all, state.threshold) * 0.7), hi = Math.log10(Math.max(...all, state.threshold) * 1.4);
    const y = (v) => pad.t + (1 - (Math.log10(Math.max(v, 1e-9)) - lo) / (hi - lo)) * (H - pad.t - pad.b);
    const n = MAX_POINTS, x = (i) => pad.l + (i / (n - 1)) * (W - pad.l - pad.r);
    ctx.strokeStyle = cs.getPropertyValue("--grid"); ctx.fillStyle = cs.getPropertyValue("--muted"); ctx.lineWidth = 1;
    for (let p = Math.ceil(lo); p <= Math.floor(hi); p++) {
      const yy = y(10 ** p); ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(W - pad.r, yy); ctx.stroke(); ctx.fillText("1e" + p, 4, yy + 4);
    }
    // attack segments as shaded bands
    ctx.fillStyle = "rgba(179,42,42,0.10)";
    for (const s of state.segments) {
      if (s.family === "benign") continue;
      const a = Math.max(0, s.from), b = Math.min(n - 1, s.to);
      if (b > a) ctx.fillRect(x(a), pad.t, x(b) - x(a), H - pad.t - pad.b);
    }
    ctx.strokeStyle = cs.getPropertyValue("--bad"); ctx.setLineDash([6 * devicePixelRatio, 4 * devicePixelRatio]); ctx.lineWidth = 1.5 * devicePixelRatio;
    ctx.beginPath(); ctx.moveTo(pad.l, y(state.threshold)); ctx.lineTo(W - pad.r, y(state.threshold)); ctx.stroke(); ctx.setLineDash([]);
    state.devices.forEach((d, k) => {
      const s = state.series[d] || []; if (s.length < 2) return;
      ctx.strokeStyle = COLORS[k % COLORS.length]; ctx.lineWidth = 1.6 * devicePixelRatio; ctx.beginPath();
      s.forEach((v, i) => { const xx = x(n - s.length + i); i ? ctx.lineTo(xx, y(v)) : ctx.moveTo(xx, y(v)); }); ctx.stroke();
    });
  }

  function onTick(m) {
    state.threshold = m.threshold;
    const idx = (state.segments.length ? state.segments[state.segments.length - 1].to : -1);
    for (const s of m.series) {
      const arr = (state.series[s.device] = state.series[s.device] || []);
      arr.push(s.err_mean); if (arr.length > MAX_POINTS) arr.shift();
    }
    const last = state.segments[state.segments.length - 1];
    const pos = Math.min(MAX_POINTS - 1, (state.series[m.series[0].device] || []).length - 1);
    if (last && last.family === m.segment.family) last.to = pos; else state.segments.push({ family: m.segment.family, from: pos, to: pos });
    // slide bands left once the window is full
    if ((state.series[m.series[0].device] || []).length >= MAX_POINTS) for (const s of state.segments) { s.from -= 1; s.to -= 1; }
    state.segments = state.segments.filter((s) => s.to >= 0);
    const attack = m.segment.family !== "benign";
    $("seg").textContent = m.segment.family; $("seg").className = "seg" + (attack ? " attack" : "");
    $("segSub").textContent = (m.segment.remaining == null ? "" : `${m.segment.remaining}s left, `) + `stream time ${m.elapsed}s`;
    showFigures(m);
    updateCounters(m.counters);
    $("lat").textContent = fmt(m.latency_ms, 1);
    $("thr").textContent = Math.round(m.rows_per_s).toLocaleString();
    $("thrSub").textContent = `rows per second across ${m.series.length} device${m.series.length > 1 ? "s" : ""}`;
    $("ver").textContent = "v" + m.model_version;
    $("verSub").textContent = `threshold ${m.threshold.toPrecision(3)}`;
    draw();
  }

  function onAlert(m) {
    const feed = $("alerts"); if (feed.querySelector(".note")) feed.innerHTML = "";
    const div = document.createElement("div"); div.className = "alert";
    const tf = m.top_features.slice(0, 3).map((f) => `${f.feature} (${f.error.toFixed(1)})`).join(", ");
    // lab alerts name the rule that raised them; the dataset replay has only the model's vote
    const why = m.rules ? `Raised by ${m.rules.map((r) => `${r.name} (${r.detail})`).join("; ")}.` : "";
    const features = tf ? ` Worst features: ${tf}` : m.rules ? " This rule does not use the model, so there are no features to show." : "";
    const head = !m.rules || m.rules.some((r) => r.rule === "model") ? `, error ${m.error.toPrecision(3)} over ${m.threshold.toPrecision(3)}` : "";
    div.innerHTML = `<b>${m.device_name}</b> at ${m.elapsed}s${head}<small>true traffic: ${m.true_family}. ${why}${features}</small>`;
    feed.prepend(div); while (feed.children.length > 30) feed.lastChild.remove();
  }

  function onDelay(m) {
    state.delays.push(m);
    const tb = $("delays").querySelector("tbody");
    const tr = document.createElement("tr"); tr.innerHTML = `<td>${state.names[m.device] || m.device}</td><td>${m.family}</td><td class="n">${m.seconds}</td>`;
    tb.prepend(tr); while (tb.children.length > 40) tb.lastChild.remove();
  }

  async function refreshFamilies() {
    try {
      const s = await api("/api/live/status");
      const tb = $("fam").querySelector("tbody"); tb.innerHTML = "";
      Object.entries(s.by_family).sort().forEach(([f, v]) => { const tr = document.createElement("tr"); tr.innerHTML = `<td>${f}</td><td class="n">${pct(v.total ? v.flagged / v.total : null)}</td><td class="n">${v.total.toLocaleString()}</td>`; tb.appendChild(tr); });
      showHeld(s);
      $("latSub").textContent = `p50 ${fmt(s.latency_ms.p50, 1)}  p95 ${fmt(s.latency_ms.p95, 1)}  p99 ${fmt(s.latency_ms.p99, 1)}`;
    } catch (e) { /* the next poll will try again */ }
  }

  function connect() {
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/live`);
    state.ws = ws;
    ws.onopen = () => { $("conn").textContent = "connected"; };
    ws.onclose = () => { $("conn").textContent = "reconnecting"; setTimeout(connect, 1500); };
    ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.type === "tick") onTick(m);
      else if (m.type === "alert") onAlert(m);
      else if (m.type === "delay") onDelay(m);
      else if (m.type === "round") onRound(m);
      else if (m.type === "round_failed") onRoundFailed(m);
      else if (m.type === "verify") onVerify(m);
      else if (m.type === "proving") onProving();
      else if (m.type === "state") setControls(m.running);
      else if (m.type === "notice") $("notice").textContent = m.text;
      else if (m.type === "operator") showOperator(m);
      else if (m.type === "hello") { setMode(m.status.mode || "replay"); loadOptions(state.mode); setControls(m.status.running); $("ver").textContent = "v" + m.status.model_version; $("verSub").textContent = `threshold ${m.status.threshold.toPrecision(3)}`; }
    };
  }

  async function loadOptions(mode) {
    const o = await api("/api/live/options?mode=" + mode);
    state.names = {};
    for (const d of o.devices) state.names[d.id] = d.name;
    Object.assign(state.names, o.name_aliases || {});
    state.devices = o.devices.map((d) => d.id);
    $("legend").innerHTML = o.devices.map((d, k) => `<span><i style="background:${COLORS[k % COLORS.length]}"></i>${d.name}</span>`).join("") + `<span><i style="background:var(--bad)"></i>threshold</span>`;
    $("scenario").innerHTML = Object.entries(o.scenarios).map(([k, v]) => `<option value="${k}">${k.replace(/_/g, " ")} (${v.reduce((a, s) => a + s.seconds, 0)}s)</option>`).join("")
      + Object.keys(o.open_scenarios || {}).map((k) => `<option value="${k}">${k.replace(/_/g, " ")} (until stopped)</option>`).join("");
    showScenario();
  }

  function resetView() {
    state.series = {}; state.segments = []; state.delays = [];
    $("delays").querySelector("tbody").innerHTML = ""; $("alerts").innerHTML = '<span class="note">No alerts yet.</span>';
    $("rounds").innerHTML = '<span class="note">Tick "live federated rounds" and start to see rounds here.</span>';
    $("fam").querySelector("tbody").innerHTML = "";
    $("verifyResult").hidden = true; $("proofStatus").hidden = true;
    $("opStatus").textContent = "Starting..."; $("recent").textContent = "-"; $("slowShare").textContent = "-"; $("slowSub").textContent = ""; $("notice").textContent = "";
    const cv = $("chart"); cv.getContext("2d").clearRect(0, 0, cv.width, cv.height);
  }

  async function init() {
    setMode("replay");
    await loadOptions("replay");
    $("mode").onchange = async () => { setMode($("mode").value); await loadOptions(state.mode); resetView(); };
    $("rate").oninput = () => { $("rateLabel").textContent = $("rate").value; if (state.running && state.mode === "replay") api("/api/live/configure", { method: "POST", body: JSON.stringify({ rate: Number($("rate").value) }) }); };
    $("go").onclick = async () => {
      if (state.running) { await api("/api/live/stop", { method: "POST" }); return; }
      resetView();
      const body = { mode: state.mode, scenario: $("scenario").value };
      if (state.mode === "lab") {
        body.speed = Number($("speed").value); body.federate = $("fed").checked || $("atk").value !== "" || $("zk").value !== ""; body.round_seconds = 60;
        body.attack = $("atk").value; body.n_attackers = Number($("natk").value); body.safeguards = $("guard").value;
        body.extra_rules = $("extra").checked; body.new_destinations = $("newDest").checked;
        body.verify = $("verify").checked; body.zk = $("zk").value; body.zk_prover = $("zkProver").value;
        if ($("atk").value !== "") $("fed").checked = true;
      }
      else if (state.mode === "replay") body.rate = Number($("rate").value);
      else if (state.mode === "real") { body.source = ""; body.federate = $("realFed").checked; body.federate_device = $("realFedDevice").value; body.verify = $("realVerify").checked; body.zk = $("realZk").value; body.zk_prover = $("realZkProver").value; body.chain_rpc = $("realChain").checked ? "http://127.0.0.1:8545" : ""; }
      try { await api("/api/live/start", { method: "POST", body: JSON.stringify(body) }); $("notice").textContent = ""; }
      catch (e) { $("notice").textContent = e.message; }
    };
    $("scenario").onchange = () => { showScenario(); $("opStatus").textContent = "Press Start."; };
    const act = async (path, body) => {
      try { await api(path, { method: "POST", body: JSON.stringify(body || {}) }); } catch (e) { $("notice").textContent = e.message; }
    };
    $("change").onclick = () => { $("change").disabled = true; act("/api/live/lab/change"); };
    $("confirm").onclick = () => { $("confirm").disabled = true; act("/api/live/lab/confirm", { mistakes: $("mistakes").checked }); };
    connect();
    setInterval(refreshFamilies, 2000);
  }
  init().catch((e) => { $("conn").textContent = "error: " + e.message; });
})();
