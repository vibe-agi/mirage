/* Mirage Studio — Unified Control Plane SPA (pure ES2020 + vendored uPlot) */
(function () {
  "use strict";

  const state = {
    view: "overview",
    overview: null,
    artifacts: [],
    jobs: [],
    gates: [],
    evolution: null,
    leases: null,
    audit: [],
    selectedJobId: null,
    jobLogText: "",
    effortSimResult: null,
    exl3EstResult: null,
    rangeHours: 1,
    charts: {},
  };

  const $ = (sel) => document.querySelector(sel);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmtTs = (ts) => (ts ? new Date(ts * 1000).toISOString().replace("T", " ").slice(5, 19) + "Z" : "—");
  const fmtNum = (v, d = 1) => (v == null || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d));
  const fmtGib = (bytes) => (bytes ? (bytes / 1073741824).toFixed(1) + " GiB" : "0 GiB");

  function toast(msg) {
    const el = $("#toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.add("hidden"), 4000);
  }

  async function apiGet(path) {
    const res = await fetch(path, { cache: "no-store" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function apiWrite(method, path, body) {
    const res = await fetch(path, {
      method,
      headers: { "Content-Type": "application/json", "X-Mirage-Control": "1" },
      body: JSON.stringify(body || {}),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function pillClass(status) {
    const s = String(status || "").toLowerCase();
    if (["ok", "active", "verified", "succeeded", "keep", "pass", "passed", "promoted"].includes(s)) return "ok";
    if (["queued", "waiting_lease", "running", "starting", "soaking", "preempting", "awaiting_approval", "staging"].includes(s)) return "warn";
    if (["failed", "fail", "invalidated", "rolled_back", "aborted", "crit", "expired", "preempted"].includes(s)) return "err";
    return "";
  }

  function renderHeader() {
    const ov = state.overview;
    if (!ov) return;
    $("#cluster-name").textContent = `${ov.cluster.name} · ${ov.cluster.hosts.length}× Spark`;

    const pa = $("#pill-active");
    pa.textContent = `active: ${ov.active_recipe_id || "none"}`;
    pa.className = `pill ${ov.health.status === "ok" ? "ok" : ov.active_recipe_id ? "warn" : ""}`;

    const pl = $("#pill-lease");
    if (ov.lease) {
      pl.textContent = `lease: ${ov.lease.kind} (${ov.lease.state})`;
      pl.className = `pill ${ov.lease.state === "preempting" ? "warn" : "accent"}`;
    } else {
      pl.textContent = "lease: free";
      pl.className = "pill";
    }

    const pw = $("#pill-wd");
    const wds = (ov.evolution && ov.evolution.active_watchdogs) || [];
    if (wds.length) {
      pw.textContent = `watchdog: ${wds[0].recipe_id} soaking`;
      pw.className = "pill warn";
    } else {
      pw.textContent = "watchdog: idle";
      pw.className = "pill";
    }

    const banner = $("#alert-banner");
    if (ov.alerts && ov.alerts.length) {
      banner.classList.remove("hidden");
      banner.innerHTML = ov.alerts.map((a) => `<span><strong>[${esc(a.severity.toUpperCase())}]</strong> ${esc(a.what)}</span>`).join("");
    } else {
      banner.classList.add("hidden");
      banner.innerHTML = "";
    }
  }

  function renderOverview() {
    const ov = state.overview;
    if (!ov) return;
    const h = ov.health || {};
    const desired = ov.desired_serving ? ov.desired_serving.recipe_id : "unset";
    const hostCards = (ov.hosts || []).map((node) => {
      const gov = node.governor || {};
      const memUsed = node.mem.used_gib || 0;
      const memTot = node.mem.total_gib || 128;
      const pct = Math.min(100, (memUsed / memTot) * 100);
      const barCls = pct > 90 ? "err" : pct > 80 ? "warn" : "ok";
      const lockTxt = node.gpu_lock && node.gpu_lock.locked ? "LOCKED" : "free";
      return `
        <div class="card">
          <div class="card-head">
            <span class="mono"><strong>${esc(node.host)}</strong> (r${node.rank})</span>
            <span class="pill ${node.online ? "ok" : "err"}">${node.online ? "online" : "offline"}</span>
          </div>
          <div class="kpi-row">
            <div class="kpi"><div class="label">GPU / Board</div><div class="val">${fmtNum(node.gpu.temp_c, 0)}° / ${fmtNum(gov.board_c ?? node.temps.board_max_c, 0)}°C</div></div>
            <div class="kpi"><div class="label">SM / Cap</div><div class="val">${fmtNum(node.gpu.sm_mhz, 0)} / ${esc(gov.cap_mhz ?? "—")}</div></div>
            <div class="kpi"><div class="label">Power</div><div class="val">${fmtNum(node.gpu.power_w, 0)} W</div></div>
            <div class="kpi"><div class="label">MemAvail</div><div class="val">${fmtNum(node.mem.available_gib, 1)} GiB</div></div>
          </div>
          <div class="bar-track"><div class="bar-fill ${barCls}" style="width:${pct.toFixed(0)}%"></div></div>
          <div class="chip-row">
            <span class="pill">cpu load ${fmtNum(node.cpu.load1, 2)}</span>
            <span class="pill">gpu.lock ${lockTxt}</span>
            ${gov.reason ? `<span class="pill">${esc(gov.reason)}</span>` : ""}
          </div>
        </div>`;
    }).join("");

    const quickBtns = (ov.recipes || []).map((r) => {
      const active = r.recipe_id === ov.active_recipe_id;
      return `<button class="btn ${active ? "primary" : ""}" data-activate="${esc(r.recipe_id)}" ${!ov.control_enabled ? "disabled" : ""}>${esc(r.label)}</button>`;
    }).join("");

    $("#view-overview").innerHTML = `
      <div class="card">
        <div class="card-head">
          <h2>Serving Status &amp; Quick Switch</h2>
          <div class="chip-row">
            <span class="pill ${pillClass(h.status)}">health: ${esc(h.status)}</span>
            <span class="pill">desired: ${esc(desired)}</span>
            <span class="pill">idle: ${fmtNum(ov.idle_minutes, 1)}m</span>
          </div>
        </div>
        <div class="kpi-row" style="margin-bottom:12px">
          <div class="kpi"><div class="label">Active Model</div><div class="val">${esc(h.model || ov.active_recipe_id || "stopped")}</div></div>
          <div class="kpi"><div class="label">In-Flight / Queue</div><div class="val">${esc(h.active ?? 0)} / ${esc(h.queued ?? 0)}</div></div>
          <div class="kpi"><div class="label">Decode tok/s</div><div class="val">${fmtNum(h.last_decode_tok_s, 1)}</div></div>
          <div class="kpi"><div class="label">Spec Tau</div><div class="val">${fmtNum(h.spec_tau, 2)}</div></div>
          <div class="kpi"><div class="label">Active Jobs</div><div class="val">${ov.active_jobs.length}</div></div>
        </div>
        <div class="chip-row">${quickBtns}</div>
      </div>

      <div class="grid-4">${hostCards}</div>

      <div class="card">
        <div class="card-head">
          <h2>Live Telemetry</h2>
          <div class="chip-row">
            ${[0.25, 1, 6, 24].map((hr) => `<button class="btn ${state.rangeHours === hr ? "primary" : ""}" data-range="${hr}">${hr < 1 ? "15m" : hr + "h"}</button>`).join("")}
          </div>
        </div>
        <div class="grid-2">
          <div><div class="muted" style="margin-bottom:4px">GPU Temperature (°C)</div><div id="chart-temp" class="chart-wrap"></div></div>
          <div><div class="muted" style="margin-bottom:4px">MemAvailable (GiB)</div><div id="chart-mem" class="chart-wrap"></div></div>
        </div>
      </div>
    `;
    bindOverviewActions();
    refreshCharts();
  }

  async function refreshCharts() {
    if (state.view !== "overview" || !state.overview || typeof uPlot === "undefined") return;
    const hosts = state.overview.cluster.hosts;
    const now = Date.now() / 1000;
    const from = now - state.rangeHours * 3600;
    const tempNames = hosts.map((h) => `${h}/gpu/temp_c`);
    const memNames = hosts.map((h) => `${h}/mem/available_gib`);
    try {
      const data = await apiGet(`/api/telemetry/series?names=${encodeURIComponent(tempNames.concat(memNames).join(","))}&from=${from}&to=${now}&points=240`);
      drawChart("#chart-temp", hosts, tempNames, data.series, "°C");
      drawChart("#chart-mem", hosts, memNames, data.series, "GiB");
    } catch (_) {
      /* ignore transient fetch errors */
    }
  }

  function drawChart(sel, labels, names, seriesMap, unit) {
    const el = $(sel);
    if (!el) return;
    const colors = ["#4c9aff", "#2ecc71", "#f1c40f", "#ff5c6c"];
    const tsSet = new Set();
    for (const n of names) for (const pt of seriesMap[n] || []) tsSet.add(Math.round(pt[0]));
    const xs = Array.from(tsSet).sort((a, b) => a - b);
    if (xs.length < 2) {
      el.innerHTML = `<div class="muted" style="padding:32px 8px">Waiting for telemetry samples…</div>`;
      return;
    }
    const maps = names.map((n) => new Map((seriesMap[n] || []).map((pt) => [Math.round(pt[0]), pt[1]])));
    const ys = maps.map((m) => xs.map((t) => (m.has(t) ? m.get(t) : null)));
    el.innerHTML = "";
    new uPlot({
      width: Math.max(280, el.clientWidth - 4),
      height: 190,
      scales: { x: { time: true } },
      axes: [
        { stroke: "#8b99b2", grid: { stroke: "#1c2434" } },
        { stroke: "#8b99b2", grid: { stroke: "#1c2434" }, values: (_, vals) => vals.map((v) => `${v}${unit}`) },
      ],
      series: [{ label: "time" }].concat(labels.map((l, i) => ({ label: l, stroke: colors[i % colors.length], width: 2 }))),
    }, [xs, ...ys], el);
  }

  function renderModels() {
    const ov = state.overview;
    if (!ov) return;
    const cards = (ov.recipes || []).map((r) => {
      const adm = r.admission || {};
      const live = r.live || {};
      const r0 = (adm.per_rank_gib && adm.per_rank_gib[0]) || { used_gib: 0, host_ram_gib: 128 };
      const pct = Math.min(100, (r0.used_gib / (r0.host_ram_gib || 128)) * 100);
      const isAct = r.recipe_id === ov.active_recipe_id;
      return `
        <div class="card">
          <div class="card-head">
            <div>
              <h3>${esc(r.label)}</h3>
              <div class="mono muted">${esc(r.recipe_id)} · ${esc(r.served_model)}</div>
            </div>
            <div class="chip-row">
              <span class="pill ${isAct ? "ok" : ""}">${isAct ? "ACTIVE" : `${live.running || 0}/${live.of || 0}`}</span>
              <span class="pill ${adm.admitted ? "ok" : "err"}">${adm.admitted ? "Rule-H PASS" : "Rule-H BLOCK"}</span>
              <button class="btn primary" data-activate="${esc(r.recipe_id)}" ${!ov.control_enabled ? "disabled" : ""}>Activate</button>
            </div>
          </div>
          <div class="chip-row">
            <span class="pill">base: ${esc(r.base_artifact_id)}</span>
            ${r.overlay_artifact_id ? `<span class="pill accent">overlay: ${esc(r.overlay_artifact_id)}</span>` : ""}
            ${r.drafter_artifact_id ? `<span class="pill ok">drafter: ${esc(r.drafter_artifact_id)}</span>` : ""}
            <span class="pill">ctx: ${esc(r.runtime_profile.max_context)} · slots: ${esc(r.runtime_profile.slots)}</span>
          </div>
          <div class="muted">${esc(adm.reason || "")}</div>
          <div class="bar-track"><div class="bar-fill ${adm.admitted ? "ok" : "err"}" style="width:${pct.toFixed(0)}%"></div></div>
        </div>`;
    }).join("");

    const artRows = (state.artifacts || []).map((a) => `
      <tr>
        <td class="mono">${esc(a.artifact_id)}</td>
        <td><span class="pill">${esc(a.kind)}</span></td>
        <td>${esc(a.name)}<div class="mono muted">${esc(a.source_uri)}</div></td>
        <td class="mono">${esc(a.sha256.slice(0, 14))}…</td>
        <td>${fmtGib(a.size_bytes)}</td>
        <td><span class="pill ${pillClass(a.acceptance_status)}">${esc(a.acceptance_status)}</span></td>
        <td><button class="btn" data-verify-art="${esc(a.artifact_id)}" data-sha="${esc(a.sha256)}">Verify</button></td>
      </tr>`).join("");

    const tierRows = (ov.effort_tiers || []).map((t) => `
      <tr>
        <td class="mono">${esc(t.model_family)}</td>
        <td><span class="pill ${t.effort_level === "max" ? "ok" : t.effort_level === "xhigh" ? "accent" : ""}">${esc(t.effort_level)}</span></td>
        <td class="mono">${esc(t.recipe_id)}</td>
        <td><span class="pill ${t.precision_mode === "full" ? "ok" : t.precision_mode === "exl3" ? "accent" : ""}">${esc(t.precision_mode)}</span></td>
        <td class="mono">${fmtNum(t.bpw_target, 2)} bpw</td>
        <td>${esc(t.thinking_budget)}%</td>
        <td class="mono muted">${esc(t.switch_policy)}</td>
      </tr>`).join("");

    const sim = state.effortSimResult;
    const est = state.exl3EstResult;

    $("#view-models").innerHTML = `
      <div class="grid-2">${cards}</div>
      <div class="card">
        <div class="card-head">
          <h2>Effort-Bound Precision &amp; EXL3 Tiering</h2>
          <span class="pill accent">max = Full Lossless · xhigh = EXL3 4bpw · Giant 1.1T = EXL3 3.08-3.5bpw</span>
        </div>
        <table style="margin-bottom:14px">
          <thead><tr><th>Model Family</th><th>Effort</th><th>Target Recipe</th><th>Precision</th><th>Bitrate</th><th>Think Budget</th><th>Switch Policy</th></tr></thead>
          <tbody>${tierRows || '<tr><td colspan="7" class="muted">No effort tiers configured</td></tr>'}</tbody>
        </table>
        <div class="grid-2">
          <div>
            <h3 style="margin-bottom:8px">Effort Request Router Simulator</h3>
            <form id="form-effort-sim" class="form-grid">
              <div class="field"><label>Model Family</label>
                <select name="model_family">
                  <option value="glm53_flash">glm53_flash</option>
                  <option value="ergo_1t">ergo_1t (1.1T Giant)</option>
                  <option value="deepseek_v41">deepseek_v41</option>
                </select>
              </div>
              <div class="field"><label>Effort Level</label>
                <select name="effort">
                  <option value="max">max</option>
                  <option value="xhigh" selected>xhigh</option>
                  <option value="high">high</option>
                  <option value="medium">medium</option>
                  <option value="low">low</option>
                </select>
              </div>
              <div class="field"><label>Tenant ID (optional)</label><input name="tenant_id" placeholder="shared / zhangsan"></div>
              <div class="field" style="align-self:end"><button class="btn primary" type="submit">Simulate Route</button></div>
            </form>
            ${sim ? `
              <div class="chip-row" style="margin-top:8px">
                <span class="pill ${sim.action === "route_direct" ? "ok" : "warn"}">${esc(sim.action)}</span>
                <span class="pill accent">${esc(sim.precision_mode)} · ${fmtNum(sim.bpw_target, 2)} bpw</span>
                <span class="pill">target: ${esc(sim.target_recipe_id)}</span>
                <span class="pill">served: ${esc(sim.served_recipe_id)}</span>
                <span class="pill">think: ${esc(sim.thinking_budget)}%</span>
              </div>
              <div class="muted" style="margin-top:6px">${esc(sim.reason)}</div>` : ""}
          </div>
          <div>
            <h3 style="margin-bottom:8px">EXL3 Giant-Model 4× Spark Rule-H Calculator</h3>
            <form id="form-exl3-est" class="form-grid">
              <div class="field"><label>Total Params (B)</label><input type="number" step="10" name="total_params_b" value="1100"></div>
              <div class="field"><label>Active Params (B)</label><input type="number" step="1" name="active_params_b" value="55"></div>
              <div class="field"><label>Expert BPW</label><input type="number" step="0.05" name="expert_bpw" value="3.08"></div>
              <div class="field"><label>KV / Rank (GiB)</label><input type="number" step="1" name="kv_per_rank_gib" value="6"></div>
              <div class="field" style="align-self:end"><button class="btn primary" type="submit">Estimate Fit</button></div>
            </form>
            ${est ? `
              <div class="chip-row" style="margin-top:8px">
                <span class="pill ${est.admitted ? "ok" : "err"}">${est.admitted ? "Rule-H PASS" : "Rule-H REFUSED"}</span>
                <span class="pill">weights/rank: ${fmtNum(est.weights_per_rank_gib, 1)} GiB</span>
                <span class="pill">rank0 used: ${fmtNum(est.rank0_used_gib, 1)} / 128 GiB</span>
                <span class="pill accent">est decode: ~${fmtNum(est.est_decode_tok_s, 1)} tok/s</span>
              </div>
              <div class="muted" style="margin-top:6px">${esc(est.reason)}</div>` : ""}
          </div>
        </div>
      </div>
      <div class="card">
        <div class="card-head"><h2>Download / Register Model Artifact</h2></div>
        <form id="form-download" class="form-grid">
          <div class="field"><label>Source URI / HF Repo</label><input name="source_uri" placeholder="hf://org/model-repo" required></div>
          <div class="field"><label>Revision</label><input name="revision" value="main"></div>
          <div class="field"><label>Artifact Kind</label>
            <select name="artifact_kind">
              <option value="base_weights">base_weights</option>
              <option value="exl3_weights">exl3_weights</option>
              <option value="overlay">overlay</option>
              <option value="drafter">drafter</option>
              <option value="rank_package">rank_package</option>
              <option value="engine_release">engine_release</option>
            </select>
          </div>
          <div class="field"><label>Display Name</label><input name="name" placeholder="Optional label"></div>
          <div class="field" style="align-self:end"><button class="btn primary" type="submit">Submit Download Job</button></div>
        </form>
      </div>
      <div class="card">
        <div class="card-head"><h2>Content-Addressed Artifact Ledger (${state.artifacts.length})</h2></div>
        <table>
          <thead><tr><th>ID</th><th>Kind</th><th>Name / URI</th><th>SHA256</th><th>Size</th><th>Acceptance</th><th>Action</th></tr></thead>
          <tbody>${artRows || '<tr><td colspan="7" class="muted">No artifacts</td></tr>'}</tbody>
        </table>
      </div>`;
    bindModelsActions();
  }

  function renderJobs() {
    const jobRows = (state.jobs || []).map((j) => `
      <tr>
        <td class="mono">${esc(j.job_id)}</td>
        <td><span class="pill">${esc(j.kind)}</span></td>
        <td>${esc(j.title)}<div class="muted">${esc(j.current_step || j.error || "")}</div></td>
        <td><span class="pill ${pillClass(j.state)}">${esc(j.state)}</span></td>
        <td>${j.requires_gpu ? "GPU" : "CPU"} · P${j.priority}</td>
        <td>${fmtNum(j.progress_pct, 0)}%</td>
        <td>
          <button class="btn" data-job-log="${esc(j.job_id)}">Logs</button>
          ${["queued", "waiting_lease", "running"].includes(j.state) ? `<button class="btn danger" data-job-cancel="${esc(j.job_id)}">Cancel</button>` : ""}
        </td>
      </tr>`).join("");

    const gateRows = (state.gates || []).map((g) => `
      <tr>
        <td class="mono">${esc(g.gate_id)}</td>
        <td>${esc(g.recipe_id)} · <span class="pill">${esc(g.gate_suite)}</span></td>
        <td><span class="pill ${pillClass(g.verdict)}">${esc(g.verdict)}</span></td>
        <td>${g.clock_valid ? "ok" : "INVALID"} / ${g.twin_verified ? "twin=eq" : "unverified"}</td>
        <td>${esc(g.approved_by || "pending")}</td>
        <td>${!g.approved_by && ["KEEP", "PASS"].includes(g.verdict) ? `<button class="btn ok" data-gate-approve="${esc(g.gate_id)}">Approve</button>` : "—"}</td>
      </tr>`).join("");

    $("#view-jobs").innerHTML = `
      <div class="card">
        <div class="card-head"><h2>Unified Job Queue (${state.jobs.length})</h2></div>
        <table>
          <thead><tr><th>Job ID</th><th>Kind</th><th>Title</th><th>State</th><th>Resource</th><th>Progress</th><th>Actions</th></tr></thead>
          <tbody>${jobRows || '<tr><td colspan="7" class="muted">No jobs yet</td></tr>'}</tbody>
        </table>
      </div>
      ${state.selectedJobId ? `
        <div class="card">
          <div class="card-head">
            <h3>Job Log: <span class="mono">${esc(state.selectedJobId)}</span></h3>
            <button class="btn" id="btn-refresh-log">Refresh</button>
          </div>
          <div class="log-box">${esc(state.jobLogText || "(empty)")}</div>
        </div>` : ""}
      <div class="card">
        <div class="card-head"><h2>Fail-Closed Gate Verdicts (${state.gates.length})</h2></div>
        <table>
          <thead><tr><th>Gate ID</th><th>Recipe / Suite</th><th>Verdict</th><th>Clock / Twin</th><th>Approval</th><th>Action</th></tr></thead>
          <tbody>${gateRows || '<tr><td colspan="6" class="muted">No gate verdicts recorded yet</td></tr>'}</tbody>
        </table>
      </div>`;
    bindJobsActions();
  }

  function renderEvolution() {
    const evo = state.evolution;
    if (!evo) return;
    const p = evo.policy || {};
    const tel = evo.telemetry || {};
    const tenants = evo.tenants || [];
    const tenantRows = tenants.map((t) => {
      const adapters = Object.entries(t.active_adapters || {}).map(([mf, aid]) => `${mf}:${aid}`).join(", ") || "base drafter";
      return `
      <tr>
        <td class="mono"><strong>${esc(t.tenant_id)}</strong></td>
        <td>${esc(t.label)}</td>
        <td class="mono muted">${esc(t.token_fingerprint)}…</td>
        <td><span class="pill ${t.learning_mode === "isolated" ? "accent" : t.learning_mode === "off" ? "" : "ok"}">${esc(t.learning_mode)}</span></td>
        <td class="mono">${esc(adapters)}</td>
        <td>
          ${t.learning_mode === "isolated" ? `<button class="btn primary" data-tenant-cycle="${esc(t.tenant_id)}">Run Cycle</button>` : ""}
          <button class="btn" data-tenant-mode="${esc(t.tenant_id)}" data-next-mode="${t.learning_mode === "off" ? "isolated" : "off"}">${t.learning_mode === "off" ? "Enable" : "Opt-Out"}</button>
        </td>
      </tr>`;
    }).join("");

    const runRows = (evo.runs || []).map((r) => `
      <tr>
        <td class="mono">${esc(r.run_id)}</td>
        <td><span class="pill ${r.tenant_id === "shared" ? "" : "accent"}">${esc(r.tenant_id)}</span> <span class="muted">${esc(r.adapter_scope)}</span></td>
        <td>${esc(r.recipe_id)}</td>
        <td><span class="pill ${pillClass(r.state)}">${esc(r.state)}</span></td>
        <td>${esc(r.trigger_reason)}</td>
        <td>${esc(r.train_tokens)} tok / ${esc(r.heldout_anchors)} anchors</td>
        <td>${r.state === "awaiting_approval" ? `<button class="btn ok" data-evo-promote="${esc(r.run_id)}">Promote</button>` : esc(r.approved_by || "—")}</td>
      </tr>`).join("");

    const wdRows = (evo.watchdogs || []).map((w) => `
      <tr>
        <td class="mono">${esc(w.watchdog_id)}</td>
        <td><span class="pill ${w.tenant_id === "shared" ? "" : "accent"}">${esc(w.tenant_id)}</span></td>
        <td>${esc(w.recipe_id)}</td>
        <td><span class="pill ${pillClass(w.state)}">${esc(w.state)}</span></td>
        <td class="mono">${esc(w.active_drafter_id)} -> ${esc(w.rollback_drafter_id || "base")}</td>
        <td>base tau ${fmtNum(w.baseline_tau, 2)} · ${w.samples.length} samples</td>
        <td>${w.state === "soaking" ? `<button class="btn danger" data-wd-rollback="${esc(w.watchdog_id)}">Rollback</button>` : esc(w.reason || "—")}</td>
      </tr>`).join("");

    $("#view-evolution").innerHTML = `
      <div class="card">
        <div class="card-head">
          <h2>Multi-Tenant API Token Isolation (${tenants.length} tenants)</h2>
          <span class="pill accent">Shared Frozen Base + Private LoRA Bank (8-25 MB/tenant)</span>
        </div>
        <form id="form-tenant-add" class="form-grid" style="margin-bottom:12px">
          <div class="field"><label>Tenant ID</label><input name="tenant_id" placeholder="zhangsan" required></div>
          <div class="field"><label>Display Name</label><input name="label" placeholder="Zhang San" required></div>
          <div class="field"><label>API Bearer Token (hashed SHA256)</label><input type="password" name="raw_token" placeholder="sk-..." required></div>
          <div class="field"><label>Learning Mode</label>
            <select name="learning_mode">
              <option value="isolated" selected>isolated (private LoRA)</option>
              <option value="off">off (no capture)</option>
              <option value="shared">shared (global pool)</option>
            </select>
          </div>
          <div class="field" style="align-self:end"><button class="btn primary" type="submit">Register Tenant</button></div>
        </form>
        <table>
          <thead><tr><th>Tenant</th><th>Label</th><th>Token SHA</th><th>Mode</th><th>Active LoRA Adapters</th><th>Actions</th></tr></thead>
          <tbody>${tenantRows || '<tr><td colspan="6" class="muted">No tenants registered yet (all unmapped traffic uses shared base)</td></tr>'}</tbody>
        </table>
      </div>
      <div class="card">
        <div class="card-head">
          <h2>Self-Evolving Drafter Policy &amp; Leakage-Free Telemetry</h2>
          <div class="chip-row">
            <button class="btn" id="btn-evo-tick">Run Scheduler Tick</button>
            <button class="btn primary" id="btn-evo-trigger">Trigger Full Cycle (shared)</button>
          </div>
        </div>
        <div class="kpi-row" style="margin-bottom:12px">
          <div class="kpi"><div class="label">Train Pool (85%)</div><div class="val">${esc(tel.train_tokens || 0)} tok</div></div>
          <div class="kpi"><div class="label">Heldout Lock (15%)</div><div class="val">${esc(tel.heldout_tokens || 0)} tok</div></div>
          <div class="kpi"><div class="label">Rolling Tau</div><div class="val">${fmtNum(tel.rolling_tau, 3)}</div></div>
          <div class="kpi"><div class="label">Mean Decode</div><div class="val">${fmtNum(tel.mean_decode_tok_s, 1)} tok/s</div></div>
        </div>
        <form id="form-evo-policy" class="form-grid">
          <div class="field"><label>Auto-Evolution Enabled</label>
            <select name="enabled"><option value="false" ${!p.enabled ? "selected" : ""}>Disabled</option><option value="true" ${p.enabled ? "selected" : ""}>Enabled</option></select>
          </div>
          <div class="field"><label>Require Manual Approval</label>
            <select name="require_manual_approval"><option value="true" ${p.require_manual_approval ? "selected" : ""}>Yes (Semi-Auto)</option><option value="false" ${!p.require_manual_approval ? "selected" : ""}>No (Full Canary)</option></select>
          </div>
          <div class="field"><label>Min Idle Minutes</label><input type="number" step="1" name="min_idle_minutes" value="${esc(p.min_idle_minutes)}"></div>
          <div class="field"><label>Tenant LoRA Min Tokens</label><input type="number" step="10000" name="tenant_lora_min_train_tokens" value="${esc(p.tenant_lora_min_train_tokens || 60000)}"></div>
          <div class="field"><label>Min Net Gain (%)</label><input type="number" step="0.5" name="min_net_gain_pct" value="${esc(p.min_net_gain_pct)}"></div>
          <div class="field"><label>Max General Drop (%)</label><input type="number" step="0.2" name="max_general_drop_pct" value="${esc(p.max_general_drop_pct)}"></div>
          <div class="field" style="align-self:end"><button class="btn primary" type="submit">Save Policy</button></div>
        </form>
      </div>
      <div class="card">
        <div class="card-head"><h2>Evolution Runs</h2></div>
        <table>
          <thead><tr><th>Run ID</th><th>Tenant / Scope</th><th>Recipe</th><th>State</th><th>Trigger</th><th>Data</th><th>Action</th></tr></thead>
          <tbody>${runRows || '<tr><td colspan="7" class="muted">No evolution runs yet</td></tr>'}</tbody>
        </table>
      </div>
      <div class="card">
        <div class="card-head"><h2>24h Canary Watchdogs</h2></div>
        <table>
          <thead><tr><th>Watchdog</th><th>Tenant</th><th>Recipe</th><th>State</th><th>Active -> Rollback</th><th>Soak Stats</th><th>Action</th></tr></thead>
          <tbody>${wdRows || '<tr><td colspan="7" class="muted">No watchdogs recorded</td></tr>'}</tbody>
        </table>
      </div>`;
    bindEvolutionActions();
  }

  function renderOps() {
    const leases = state.leases || { active: null, desired_serving: null, history: [] };
    const lRows = (leases.history || []).map((l) => `
      <tr>
        <td class="mono">${esc(l.lease_id)}</td>
        <td><span class="pill">${esc(l.kind)} (P${l.priority})</span></td>
        <td>${esc(l.owner)}</td>
        <td><span class="pill ${pillClass(l.state)}">${esc(l.state)}</span></td>
        <td>${l.t_ceil_mhz ? `${l.t_ceil_mhz} MHz (${l.t_ceil_restored ? "restored" : "ACTIVE"})` : "default"}</td>
        <td>${["active", "preempting"].includes(l.state) ? `<button class="btn danger" data-lease-release="${esc(l.lease_id)}">Release</button>` : fmtTs(l.released_ts)}</td>
      </tr>`).join("");

    const aRows = (state.audit || []).slice(0, 40).map((a) => `
      <tr>
        <td class="mono">${fmtTs(a.ts)}</td>
        <td>${esc(a.actor)}</td>
        <td class="mono">${esc(a.action)}</td>
        <td class="mono">${esc(a.resource_kind)}:${esc(a.resource_id)}</td>
        <td><span class="pill ${pillClass(a.outcome)}">${esc(a.outcome)}</span></td>
      </tr>`).join("");

    $("#view-ops").innerHTML = `
      <div class="card">
        <div class="card-head"><h2>Cluster GPU Leases &amp; Thermal Ceiling Guard</h2></div>
        <form id="form-lease" class="form-grid" style="margin-bottom:12px">
          <div class="field"><label>Kind</label>
            <select name="kind">
              <option value="GATE_WINDOW">GATE_WINDOW (P60)</option>
              <option value="OPERATOR_SWITCH">OPERATOR_SWITCH (P80)</option>
              <option value="PACK_BUILD">PACK_BUILD (P40)</option>
              <option value="IDLE_EVOLUTION">IDLE_EVOLUTION (P20)</option>
            </select>
          </div>
          <div class="field"><label>Owner</label><input name="owner" value="operator" required></div>
          <div class="field"><label>Reason</label><input name="reason" value="manual maintenance" required></div>
          <div class="field"><label>T_CEIL (optional 2000..2418)</label><input name="t_ceil_mhz" type="number" min="2000" max="2418" placeholder="2418"></div>
          <div class="field" style="align-self:end"><button class="btn primary" type="submit">Acquire Lease</button></div>
        </form>
        <table>
          <thead><tr><th>Lease ID</th><th>Kind</th><th>Owner</th><th>State</th><th>T_CEIL</th><th>Action / Ended</th></tr></thead>
          <tbody>${lRows || '<tr><td colspan="6" class="muted">No leases recorded</td></tr>'}</tbody>
        </table>
      </div>
      <div class="card">
        <div class="card-head"><h2>Audit Ledger</h2></div>
        <table>
          <thead><tr><th>Time</th><th>Actor</th><th>Action</th><th>Resource</th><th>Outcome</th></tr></thead>
          <tbody>${aRows || '<tr><td colspan="5" class="muted">No audit entries</td></tr>'}</tbody>
        </table>
      </div>`;
    bindOpsActions();
  }

  async function activateRecipe(rid) {
    try {
      const res = await apiWrite("POST", `/api/recipes/${encodeURIComponent(rid)}/activate`, { actor: "studio" });
      toast(`Queued activation job ${res.job.job_id}`);
      state.selectedJobId = res.job.job_id;
      await refreshAll();
    } catch (err) {
      if (String(err.message).includes("in flight")) {
        if (confirm(`${err.message}\nForce switch anyway?`)) {
          const res = await apiWrite("POST", `/api/recipes/${encodeURIComponent(rid)}/activate`, { actor: "studio", force: true });
          toast(`Forced activation job ${res.job.job_id}`);
          await refreshAll();
        }
      } else {
        toast(`Activation failed: ${err.message}`);
      }
    }
  }

  function bindOverviewActions() {
    document.querySelectorAll("[data-activate]").forEach((btn) => {
      btn.onclick = () => activateRecipe(btn.dataset.activate);
    });
    document.querySelectorAll("[data-range]").forEach((btn) => {
      btn.onclick = () => {
        state.rangeHours = Number(btn.dataset.range);
        renderOverview();
      };
    });
  }

  function bindModelsActions() {
    document.querySelectorAll("[data-activate]").forEach((btn) => {
      btn.onclick = () => activateRecipe(btn.dataset.activate);
    });
    document.querySelectorAll("[data-verify-art]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          await apiWrite("POST", `/api/artifacts/${encodeURIComponent(btn.dataset.verifyArt)}/verify`, { observed_sha256: btn.dataset.sha });
          toast(`Verified ${btn.dataset.verifyArt}`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    });
    const effForm = $("#form-effort-sim");
    if (effForm) {
      effForm.onsubmit = async (ev) => {
        ev.preventDefault();
        const fd = new FormData(effForm);
        try {
          const r = await apiWrite("POST", "/api/effort/resolve", {
            model_family: fd.get("model_family"),
            effort: fd.get("effort"),
            tenant_id: fd.get("tenant_id") || null,
          });
          state.effortSimResult = r.route;
          renderModels();
        } catch (e) { toast(e.message); }
      };
    }
    const exlForm = $("#form-exl3-est");
    if (exlForm) {
      exlForm.onsubmit = async (ev) => {
        ev.preventDefault();
        const fd = new FormData(exlForm);
        try {
          const r = await apiWrite("POST", "/api/exl3/estimate", {
            total_params_b: Number(fd.get("total_params_b")),
            active_params_b: Number(fd.get("active_params_b")),
            expert_bpw: Number(fd.get("expert_bpw")),
            kv_per_rank_gib: Number(fd.get("kv_per_rank_gib")),
          });
          state.exl3EstResult = r.estimate;
          renderModels();
        } catch (e) { toast(e.message); }
      };
    }
    const form = $("#form-download");
    if (form) {
      form.onsubmit = async (ev) => {
        ev.preventDefault();
        const fd = new FormData(form);
        try {
          const r = await apiWrite("POST", "/api/artifacts/download", {
            source_uri: fd.get("source_uri"),
            revision: fd.get("revision"),
            artifact_kind: fd.get("artifact_kind"),
            name: fd.get("name") || fd.get("source_uri"),
            dry_run: true,
          });
          toast(`Download job queued: ${r.job.job_id}`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    }
  }

  function bindJobsActions() {
    document.querySelectorAll("[data-job-log]").forEach((btn) => {
      btn.onclick = async () => {
        state.selectedJobId = btn.dataset.jobLog;
        await loadJobLog();
        renderJobs();
      };
    });
    document.querySelectorAll("[data-job-cancel]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          await apiWrite("POST", `/api/jobs/${encodeURIComponent(btn.dataset.jobCancel)}/cancel`, {});
          toast(`Cancelled ${btn.dataset.jobCancel}`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    });
    document.querySelectorAll("[data-gate-approve]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          await apiWrite("POST", `/api/gates/${encodeURIComponent(btn.dataset.gateApprove)}/approve`, { actor: "operator" });
          toast(`Approved gate ${btn.dataset.gateApprove}`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    });
    const refBtn = $("#btn-refresh-log");
    if (refBtn) refBtn.onclick = async () => { await loadJobLog(); renderJobs(); };
  }

  function bindEvolutionActions() {
    const tform = $("#form-tenant-add");
    if (tform) {
      tform.onsubmit = async (ev) => {
        ev.preventDefault();
        const fd = new FormData(tform);
        try {
          await apiWrite("POST", "/api/tenants", {
            tenant_id: fd.get("tenant_id"),
            label: fd.get("label"),
            raw_token: fd.get("raw_token"),
            learning_mode: fd.get("learning_mode"),
          });
          toast(`Registered tenant ${fd.get("tenant_id")}`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    }
    document.querySelectorAll("[data-tenant-cycle]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          const tid = btn.dataset.tenantCycle;
          const r = await apiWrite("POST", "/api/evolution/cycle", { force: true, tenant_id: tid, model_family: "deepseek_v41", recipe_id: "deepseek-v41-1017" });
          toast(`Started isolated cycle ${r.run.run_id} for ${tid}`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    });
    document.querySelectorAll("[data-tenant-mode]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          await apiWrite("PUT", `/api/tenants/${encodeURIComponent(btn.dataset.tenantMode)}`, { learning_mode: btn.dataset.nextMode });
          toast(`Tenant ${btn.dataset.tenantMode} -> ${btn.dataset.nextMode}`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    });
    const form = $("#form-evo-policy");
    if (form) {
      form.onsubmit = async (ev) => {
        ev.preventDefault();
        const fd = new FormData(form);
        try {
          await apiWrite("PUT", "/api/evolution/policy", {
            enabled: fd.get("enabled") === "true",
            require_manual_approval: fd.get("require_manual_approval") === "true",
            min_idle_minutes: Number(fd.get("min_idle_minutes")),
            tenant_lora_min_train_tokens: Number(fd.get("tenant_lora_min_train_tokens")),
            min_net_gain_pct: Number(fd.get("min_net_gain_pct")),
            max_general_drop_pct: Number(fd.get("max_general_drop_pct")),
          });
          toast("Evolution policy saved");
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    }
    const tickBtn = $("#btn-evo-tick");
    if (tickBtn) {
      tickBtn.onclick = async () => {
        try {
          const r = await apiWrite("POST", "/api/evolution/tick", {});
          toast(`Scheduler tick: ${r.actions.length} action(s)`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    }
    const trig = $("#btn-evo-trigger");
    if (trig) {
      trig.onclick = async () => {
        try {
          const r = await apiWrite("POST", "/api/evolution/cycle", { force: true, model_family: "deepseek_v41", recipe_id: "deepseek-v41-1017" });
          toast(`Started full evolution cycle ${r.run.run_id}`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    }
    document.querySelectorAll("[data-evo-promote]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          await apiWrite("POST", `/api/evolution/runs/${encodeURIComponent(btn.dataset.evoPromote)}/promote`, { actor: "operator" });
          toast(`Promoted run ${btn.dataset.evoPromote}`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    });
    document.querySelectorAll("[data-wd-rollback]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          await apiWrite("POST", `/api/evolution/watchdogs/${encodeURIComponent(btn.dataset.wdRollback)}/rollback`, { reason: "manual studio rollback" });
          toast(`Rolled back watchdog ${btn.dataset.wdRollback}`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    });
  }

  function bindOpsActions() {
    const form = $("#form-lease");
    if (form) {
      form.onsubmit = async (ev) => {
        ev.preventDefault();
        const fd = new FormData(form);
        const body = { kind: fd.get("kind"), owner: fd.get("owner"), reason: fd.get("reason") };
        if (fd.get("t_ceil_mhz")) body.t_ceil_mhz = Number(fd.get("t_ceil_mhz"));
        try {
          const r = await apiWrite("POST", "/api/leases/acquire", body);
          toast(`Acquired ${r.lease.lease_id}`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    }
    document.querySelectorAll("[data-lease-release]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          await apiWrite("POST", `/api/leases/${encodeURIComponent(btn.dataset.leaseRelease)}/release`, { force: true });
          toast(`Released ${btn.dataset.leaseRelease}`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    });
  }

  async function loadJobLog() {
    if (!state.selectedJobId) return;
    try {
      const r = await apiGet(`/api/jobs/${encodeURIComponent(state.selectedJobId)}/logs`);
      state.jobLogText = r.text || "";
    } catch (_) {}
  }

  function renderActiveView() {
    renderHeader();
    if (state.view === "overview") renderOverview();
    else if (state.view === "models") renderModels();
    else if (state.view === "jobs") renderJobs();
    else if (state.view === "evolution") renderEvolution();
    else if (state.view === "ops") renderOps();
  }

  async function refreshAll() {
    try {
      const [ov, arts, jobs, gates, evo, leases, audit] = await Promise.all([
        apiGet("/api/overview"),
        apiGet("/api/artifacts"),
        apiGet("/api/jobs?limit=50"),
        apiGet("/api/gates?limit=50"),
        apiGet("/api/evolution?model_family=deepseek_v41"),
        apiGet("/api/leases?limit=30"),
        apiGet("/api/audit?limit=60"),
      ]);
      state.overview = ov;
      state.artifacts = arts.artifacts || [];
      state.jobs = jobs.jobs || [];
      state.gates = gates.gates || [];
      state.evolution = evo;
      state.leases = leases;
      state.audit = audit.audit || [];
      if (state.selectedJobId) await loadJobLog();
      renderActiveView();
    } catch (_) {}
  }

  function connectSSE() {
    const dot = $("#sse-dot");
    const es = new EventSource("/api/events");
    es.onopen = () => { dot.className = "dot ok"; };
    es.onerror = () => { dot.className = "dot err"; };
    const onChange = () => refreshAll();
    ["lease.acquired", "lease.released", "lease.changed", "lease.preempting", "job.queued", "job.started", "job.finished", "gate.recorded", "gate.approved", "recipe.updated", "cluster.active_changed", "effort.tier_updated", "tenant.updated", "tenant.adapter_changed", "evolution.promoted", "evolution.rolled_back"].forEach((t) => es.addEventListener(t, onChange));
  }

  document.querySelectorAll("#nav-tabs .tab").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#nav-tabs .tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
      btn.classList.add("active");
      state.view = btn.dataset.view;
      $(`#view-${state.view}`).classList.add("active");
      renderActiveView();
    };
  });

  refreshAll();
  connectSSE();
  setInterval(refreshAll, 10000);
})();
