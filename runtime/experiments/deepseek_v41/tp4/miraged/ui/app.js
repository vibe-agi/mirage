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
    modelsTab: "installed",
    modelSearch: "",
    expandedModelId: null,
    exl3InspectResult: null,
    exl3EstResult: null,
    draftTenant: { tenant_id: "", label: "", raw_token: "", learning_mode: "isolated" },
    evoFamily: "",
    evoTenant: "",
    draftMemory: { category: "preference", title: "", content: "" },
    usage: null,
    usageHours: 24,
    usageTenant: "",
    usageRecipe: "",
    expandedUsageTenant: null,
    rangeHours: 1,
    charts: {},
    dirtyPricing: false,
    dirtyAliases: {},
    dirtyEvoPolicy: false,
  };

  function destroyCharts(prefix = "") {
    for (const key of Object.keys(state.charts)) {
      if (prefix && !key.startsWith(prefix)) continue;
      try { state.charts[key].destroy(); } catch (_) {}
      delete state.charts[key];
    }
  }

  function isUserEditingActiveView() {
    const ae = document.activeElement;
    if (!ae) return false;
    const viewEl = $(`#view-${state.view}`);
    if (!viewEl || !viewEl.contains(ae)) return false;
    const tag = (ae.tagName || "").toUpperCase();
    return tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || ae.isContentEditable;
  }

  const $ = (sel) => document.querySelector(sel);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmtTs = (ts) => (ts ? new Date(ts * 1000).toISOString().replace("T", " ").slice(5, 19) + "Z" : "—");
  const fmtNum = (v, d = 1) => (v == null || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d));
  const fmtGib = (bytes) => (bytes ? (bytes / 1073741824).toFixed(1) + " GiB" : "0 GiB");
  const fmtTokens = (n) => {
    if (n == null || Number.isNaN(Number(n))) return "—";
    const v = Number(n);
    if (v >= 1e9) return (v / 1e9).toFixed(2) + "B";
    if (v >= 1e6) return (v / 1e6).toFixed(2) + "M";
    if (v >= 1e3) return (v / 1e3).toFixed(1) + "K";
    return String(Math.round(v));
  };
  const fmtMs = (ms) => {
    if (ms == null || Number.isNaN(Number(ms))) return "—";
    const v = Number(ms);
    return v >= 1000 ? (v / 1000).toFixed(2) + " s" : v.toFixed(0) + " ms";
  };
  const fmtDisk = (gib) => {
    if (gib == null || Number.isNaN(Number(gib))) return "—";
    const g = Number(gib);
    return g >= 1024 ? (g / 1024).toFixed(2) + " TiB" : g.toFixed(0) + " GiB";
  };
  const fmtUsd = (v) => {
    if (v == null || Number.isNaN(Number(v))) return "—";
    const n = Number(v);
    if (n === 0) return "$0.00";
    if (n < 0.01) return "$" + n.toFixed(4);
    if (n < 100) return "$" + n.toFixed(2);
    return "$" + n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  };
  const fmtCny = (v) => {
    if (v == null || Number.isNaN(Number(v))) return "—";
    const n = Number(v);
    if (n === 0) return "¥0.00";
    if (n < 0.1) return "¥" + n.toFixed(3);
    return "¥" + n.toFixed(2);
  };
  const isInstalledRecipe = (r) => r && r.status !== "archived" && r.status !== "draft";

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
      const cpu = node.cpu || {};
      const disk = node.disk || {};
      const memUsed = node.mem.used_gib || 0;
      const memTot = node.mem.total_gib || 128;
      const pct = Math.min(100, (memUsed / memTot) * 100);
      const barCls = pct > 90 ? "err" : pct > 80 ? "warn" : "ok";
      const diskPct = disk.root_used_pct != null ? Math.min(100, disk.root_used_pct) : 0;
      const diskCls = diskPct > 88 ? "err" : diskPct > 75 ? "warn" : "ok";
      const lockTxt = node.gpu_lock && node.gpu_lock.locked ? "LOCKED" : "free";
      return `
        <div class="card">
          <div class="card-head">
            <span class="mono"><strong>${esc(node.host)}</strong> (r${node.rank})</span>
            <span class="pill ${node.online ? "ok" : "err"}">${node.online ? "online" : "offline"}</span>
          </div>
          <div class="kpi-row">
            <div class="kpi"><div class="label">GPU / Board</div><div class="val">${fmtNum(node.gpu.temp_c, 0)}° / ${fmtNum(gov.board_c ?? node.temps.board_max_c, 0)}°C</div></div>
            <div class="kpi"><div class="label">GPU SM / Cap</div><div class="val">${fmtNum(node.gpu.sm_mhz, 0)} / ${esc(gov.cap_mhz ?? "—")}</div></div>
            <div class="kpi"><div class="label">Power</div><div class="val">${fmtNum(node.gpu.power_w, 0)} W</div></div>
            <div class="kpi"><div class="label">CPU Util / Freq</div><div class="val">${fmtNum(cpu.util_pct, 1)}% · ${fmtNum(cpu.freq_avg_mhz, 0)}</div></div>
            <div class="kpi"><div class="label">MemAvail</div><div class="val">${fmtNum(node.mem.available_gib, 1)} GiB</div></div>
            <div class="kpi"><div class="label">Disk Free</div><div class="val">${fmtDisk(disk.root_free_gib)} / ${fmtDisk(disk.root_total_gib)}</div></div>
          </div>
          <div class="muted" style="font-size:11px;margin-top:4px">RAM ${fmtNum(memUsed, 1)} / ${fmtNum(memTot, 0)} GiB (${pct.toFixed(0)}%)</div>
          <div class="bar-track"><div class="bar-fill ${barCls}" style="width:${pct.toFixed(0)}%"></div></div>
          <div class="muted" style="font-size:11px;margin-top:6px">NVMe Disk ${disk.root_used_pct != null ? `${disk.root_used_pct.toFixed(0)}% used · ${fmtDisk(disk.root_free_gib)} free` : "—"}</div>
          <div class="bar-track"><div class="bar-fill ${diskCls}" style="width:${diskPct.toFixed(0)}%"></div></div>
          <div class="chip-row" style="margin-top:8px">
            <span class="pill">load ${fmtNum(cpu.load1, 2)}</span>
            <span class="pill">cpu max ${fmtNum(cpu.freq_max_mhz, 0)} MHz</span>
            <span class="pill">gpu.lock ${lockTxt}</span>
            ${gov.reason ? `<span class="pill">${esc(gov.reason)}</span>` : ""}
          </div>
        </div>`;
    }).join("");

    const recipeById = new Map((ov.recipes || []).map((r) => [r.recipe_id, r]));
    const baseAliases = (ov.model_aliases || []).filter((al) => {
      const target = recipeById.get(al.recipe_id);
      return target && isInstalledRecipe(target);
    });
    const quickBtns = baseAliases.length
      ? baseAliases.map((al) => {
          const target = recipeById.get(al.recipe_id);
          const active = Boolean(al.is_active || al.recipe_id === ov.active_recipe_id);
          const targetLabel = (target && target.label) || al.recipe_id;
          return `<button class="btn ${active ? "primary" : ""}" data-activate="${esc(al.recipe_id)}" data-base-alias="${esc(al.alias)}" title="母体模型 ${esc(al.alias)} → ${esc(al.recipe_id)} (${esc(targetLabel)})" ${active || !ov.control_enabled ? "disabled" : ""}><span class="mono" style="font-weight:600">${esc(al.alias)}</span><span style="opacity:${active ? "0.85" : "0.65"};font-size:11px;margin-left:6px">→ ${esc(al.recipe_id)}</span></button>`;
        }).join("") + `<button class="btn" type="button" id="btn-open-alias-map" style="margin-left:auto" title="前往 Models 页面调整母体模型背后的具体量化/派系映射">配置映射 →</button>`
      : (ov.recipes || []).filter(isInstalledRecipe).map((r) => {
          const active = r.recipe_id === ov.active_recipe_id;
          return `<button class="btn ${active ? "primary" : ""}" data-activate="${esc(r.recipe_id)}" ${active || !ov.control_enabled ? "disabled" : ""}>${esc(r.label)}</button>`;
        }).join("");

    const u24 = ov.usage_24h || {};
    const uAll = ov.usage_all_time || {};
    const kv = ov.kv_cache || {};
    const kvJobsBusy = (ov.active_jobs || []).some((j) => j.kind === "kv_maintenance_restart" || j.kind === "recipe_switch");
    const kvStatusPill = kv.enabled
      ? (kv.pending > 0 ? `<span class="pill warn">正在落盘 (${esc(kv.pending)} 项)…</span>` : `<span class="pill ok">已开启 · 自动落盘</span>`)
      : `<span class="pill">未启用 / 待检测</span>`;
    const kvAdoptedPill = kv.adopted > 0 ? `<span class="pill ok">本次启动已自动恢复 ${esc(kv.adopted)} 条上下文</span>` : "";
    const kvStaleTxt = kv.stale_disk_gib_cluster > 0
      ? ` · <strong style="color:var(--warn)">含 ${fmtDisk(kv.stale_disk_gib_cluster)} 历史废弃缓存可清理</strong>`
      : ` · 无废弃缓存堆积`;
    const kvCardHtml = (kv.enabled || kv.total_disk_gib_cluster > 0 || ov.active_recipe_id) ? `
      <div class="card" style="border-color:rgba(46,204,113,.28)">
        <div class="card-head">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <h2>KV 缓存持久化维护（重启免重算 Prefill）</h2>
            ${kvStatusPill}
            ${kvAdoptedPill}
          </div>
          <div class="chip-row" style="margin:0">
            <button class="btn primary" type="button" id="btn-kv-maint-restart" ${!ov.control_enabled || !ov.active_recipe_id || kvJobsBusy ? "disabled" : ""}>${kvJobsBusy ? "重启任务进行中…" : "一键维护重启（保留上下文）"}</button>
            <button class="btn ${kv.stale_disk_gib_cluster > 0 && kv.can_cleanup_stale ? "warn" : ""}" type="button" id="btn-kv-cleanup" ${!ov.control_enabled || !kv.can_cleanup_stale || !kv.stale_count ? "disabled" : ""}>${kv.stale_count > 0 ? `清理废弃缓存（释放 ${fmtDisk(kv.stale_disk_gib_cluster)}）` : "清理废弃缓存"}</button>
            <button class="btn" type="button" id="btn-kv-refresh" title="刷新 NVMe KV 缓存磁盘占用">刷新</button>
          </div>
        </div>
        <div class="muted" style="font-size:12px">
          ${kv.enabled
            ? `已保存上下文：<strong>${esc(kv.entries || 0)} 条</strong>（${fmtNum(kv.used_gib || 0, 2)} GiB） · 热缓存槽位：<strong>${esc(kv.prefix_entries || 0)} / ${esc(kv.prefix_slots || 0)}</strong> · 磁盘占用：<strong>${fmtDisk(kv.total_disk_gib_per_host || 0)} / 台</strong>${kvStaleTxt}`
            : `当前模型未开启 NVMe KV 持久化${kv.stale_disk_gib_cluster > 0 ? `（4 台主机残留 ${fmtDisk(kv.stale_disk_gib_cluster)} 历史废弃缓存，可安全清理）` : ""}。`}
        </div>
      </div>` : "";
    const ovEvo = ov.evolution || {};
    const ovRs = ovEvo.router_stats || {};
    const ovRt = ovEvo.runtime_adapters || {};
    const ovMemSaved = (ovRs.memory_ledger || {}).est_saved_gib_per_rank;
    const totalFreeRamGib = (ov.hosts || []).reduce((acc, host) => acc + Number((host.mem || {}).available_gib || 0), 0);
    const no1WarRoomHtml = `
      <div class="card" style="border-color:rgba(56,189,248,.34)">
        <div class="card-head">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <h2>Mirage Top No.1 四维自进化作战大盘（零降智 · 无损提速 · 省内存）</h2>
            <span class="pill ok">主权重 100% 冻结</span>
            ${ovRt.supported ? `<span class="pill accent">M3 零显存热切 ${fmtNum(ovRt.swap_avg_us || 0, 1)} μs</span>` : ""}
          </div>
          <button class="btn" type="button" id="btn-open-evo-warroom">进入自进化中心 →</button>
        </div>
        <div class="kpi-row">
          <div class="kpi"><div class="label">智能层（Playbook + RSI）</div><div class="val">${esc(ovEvo.memories_total || 0)} 条规则</div><div class="sub">Session Pinning · 0% KV 失效</div></div>
          <div class="kpi"><div class="label">速度层（Spec τ / 缓存命中）</div><div class="val">${(h.spec_tau && h.spec_tau > 0) ? `τ ${fmtNum(h.spec_tau, 2)}` : `${fmtNum(u24.cache_hit_pct || 0, 1)}% KV`}</div><div class="sub">${ovRt.supported ? `M3 切换 ${esc(ovRt.swap_count || 0)} 次 · 0 重捕获` : `24h 均速 ${fmtNum(u24.avg_decode_tok_s || 0, 1)} tok/s`}</div></div>
          <div class="kpi"><div class="label">内存层（4 卡可用 / NVMe KV）</div><div class="val">${fmtNum(totalFreeRamGib, 1)} GiB</div><div class="sub">持久化 KV ${esc(kv.entries || 0)} 条 · 继承 ${esc(kv.adopted || 0)} 条</div></div>
          <div class="kpi"><div class="label">S3.1 热专家收敛 / 预计减负</div><div class="val" style="color:var(--ok)">${ovMemSaved != null ? `-${fmtNum(ovMemSaved, 1)} GiB/卡` : `${fmtNum(ovRs.token_progress_pct || 0, 1)}%`}</div><div class="sub">${ovRs.ready_for_repack ? "已收敛可生成 S3.2 混合精度包" : `已采 ${fmtTokens(ovRs.observed_tokens || 0)} tok · 进度 ${fmtNum(ovRs.token_progress_pct || 0, 1)}%`}</div></div>
        </div>
      </div>`;
    destroyCharts("#chart-");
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
          <div class="kpi"><div class="label">Decode tok/s</div><div class="val">${fmtNum(u24.avg_decode_tok_s ?? h.last_decode_tok_s, 1)}</div></div>
          <div class="kpi"><div class="label">24h Gateway Tokens</div><div class="val">${fmtTokens(u24.total_tokens || 0)}</div><div class="sub">${esc(u24.requests || 0)} reqs · cache ${fmtNum(u24.cache_hit_pct || 0, 1)}%</div></div>
          <div class="kpi" style="border-color:rgba(46,204,113,.4)"><div class="label">DGX Spark Saved (Official API)</div><div class="val" style="color:var(--ok)">${fmtUsd(uAll.saved_usd || 0)}</div><div class="sub">≈ ${fmtCny(uAll.saved_cny || 0)} total · 24h ${fmtUsd(u24.saved_usd || 0)} (Opus eq ${fmtUsd(uAll.equiv_claude_opus_usd || 0)})</div></div>
          <div class="kpi"><div class="label">API Gateway</div><div class="val">${ov.gateway && ov.gateway.enabled ? esc(ov.gateway.listen) : "off"}</div><div class="sub">${ov.gateway && ov.gateway.enabled ? `${ov.gateway.in_flight || 0} active` : "direct :18971"}</div></div>
          <div class="kpi"><div class="label">Active Jobs</div><div class="val">${ov.active_jobs.length}</div></div>
        </div>
        <div class="chip-row">${quickBtns}</div>
      </div>

      ${no1WarRoomHtml}

      ${kvCardHtml}

      <div class="grid-4">${hostCards}</div>

      <div class="card">
        <div class="card-head">
          <h2>Live Telemetry (4× Spark)</h2>
          <div class="chip-row">
            ${[0.25, 1, 6, 24].map((hr) => `<button class="btn ${state.rangeHours === hr ? "primary" : ""}" data-range="${hr}">${hr < 1 ? "15m" : hr + "h"}</button>`).join("")}
          </div>
        </div>
        <div class="grid-2">
          <div><div class="muted" style="margin-bottom:4px">GPU Temperature (°C)</div><div id="chart-temp" class="chart-wrap"></div></div>
          <div><div class="muted" style="margin-bottom:4px">Board Temperature (°C)</div><div id="chart-board" class="chart-wrap"></div></div>
          <div><div class="muted" style="margin-bottom:4px">GPU SM Clock (MHz)</div><div id="chart-sm" class="chart-wrap"></div></div>
          <div><div class="muted" style="margin-bottom:4px">Thermal Governor Cap (MHz)</div><div id="chart-cap" class="chart-wrap"></div></div>
          <div><div class="muted" style="margin-bottom:4px">CPU Utilization (%)</div><div id="chart-cpu" class="chart-wrap"></div></div>
          <div><div class="muted" style="margin-bottom:4px">CPU Frequency Avg (MHz)</div><div id="chart-cpufreq" class="chart-wrap"></div></div>
          <div><div class="muted" style="margin-bottom:4px">MemAvailable (GiB)</div><div id="chart-mem" class="chart-wrap"></div></div>
          <div><div class="muted" style="margin-bottom:4px">GPU Power Draw (W)</div><div id="chart-power" class="chart-wrap"></div></div>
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
    const chartDefs = [
      ["#chart-temp", "gpu/temp_c", "°C"],
      ["#chart-board", "governor/board_c", "°C"],
      ["#chart-sm", "gpu/sm_mhz", " MHz"],
      ["#chart-cap", "governor/cap_mhz", " MHz"],
      ["#chart-cpu", "cpu/util_pct", "%"],
      ["#chart-cpufreq", "cpu/freq_avg_mhz", " MHz"],
      ["#chart-mem", "mem/available_gib", " GiB"],
      ["#chart-power", "gpu/power_w", " W"],
    ];
    const allNames = [];
    for (const [, metric] of chartDefs) for (const h of hosts) allNames.push(`${h}/${metric}`);
    try {
      const data = await apiGet(`/api/telemetry/series?names=${encodeURIComponent(allNames.join(","))}&from=${from}&to=${now}&points=240`);
      for (const [sel, metric, unit] of chartDefs) {
        drawChart(sel, hosts, hosts.map((h) => `${h}/${metric}`), data.series, unit);
      }
    } catch (_) {
      /* ignore transient fetch errors */
    }
  }

  function drawChart(sel, labels, names, seriesMap, unit) {
    const el = $(sel);
    if (!el) return;
    if (state.charts[sel]) {
      try { state.charts[sel].destroy(); } catch (_) {}
      delete state.charts[sel];
    }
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
    state.charts[sel] = new uPlot({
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

  function fmtCtx(n) {
    if (!n) return "—";
    if (n >= 1048576) return Math.round(n / 1048576) + "M";
    if (n >= 1024) return Math.round(n / 1024) + "K";
    return String(n);
  }

  function renderModels() {
    const ov = state.overview;
    if (!ov) return;
    const allRecipes = ov.recipes || [];
    const installedRecipes = allRecipes.filter(isInstalledRecipe);
    const aliases = ov.model_aliases || [];
    const artById = Object.fromEntries((state.artifacts || []).map((a) => [a.artifact_id, a]));

    const freeList = (ov.hosts || []).map((n) => (n.disk || {}).root_free_gib).filter((v) => v != null);
    const minFree = freeList.length ? Math.min(...freeList) : null;
    const diskNodes = (ov.hosts || []).map((n) => {
      const d = n.disk || {};
      const pct = d.root_used_pct != null ? Math.min(100, d.root_used_pct) : 0;
      const cls = pct > 88 ? "err" : pct > 75 ? "warn" : "ok";
      return `
        <div class="kpi" style="min-width:190px;flex:1">
          <div class="label">${esc(n.host)} (r${n.rank}) NVMe</div>
          <div class="val" style="font-size:15px">${fmtDisk(d.root_free_gib)} free <span class="muted" style="font-size:12px">/ ${fmtDisk(d.root_total_gib)}</span></div>
          <div class="bar-track"><div class="bar-fill ${cls}" style="width:${pct.toFixed(0)}%"></div></div>
        </div>`;
    }).join("");

    const subBar = `
      <div class="subtabs">
        <div class="subtab-group">
          <button class="subtab ${state.modelsTab === "installed" ? "active" : ""}" data-models-tab="installed">Installed Models (${installedRecipes.length})</button>
          <button class="subtab ${state.modelsTab === "download" ? "active" : ""}" data-models-tab="download">Download &amp; EXL3</button>
          <button class="subtab ${state.modelsTab === "artifacts" ? "active" : ""}" data-models-tab="artifacts">Artifacts (${state.artifacts.length})</button>
        </div>
        <div class="chip-row" style="margin:0">
          <span class="pill ${minFree != null && minFree < 250 ? "warn" : "ok"}">Min Disk Free: ${fmtDisk(minFree)}</span>
          ${state.modelsTab !== "download" ? `<button class="btn primary" data-models-tab="download">+ Download / Import</button>` : ""}
        </div>
      </div>`;

    let bodyHtml = "";

    if (state.modelsTab === "installed") {
      const q = (state.modelSearch || "").trim().toLowerCase();
      const filtered = installedRecipes.filter((r) => {
        if (!q) return true;
        return (
          r.label.toLowerCase().includes(q) ||
          r.recipe_id.toLowerCase().includes(q) ||
          r.model_family.toLowerCase().includes(q) ||
          String((r.runtime_profile || {}).format || "").toLowerCase().includes(q)
        );
      });

      const rows = filtered.map((r) => {
        const adm = r.admission || {};
        const live = r.live || {};
        const rp = r.runtime_profile || {};
        const r0 = (adm.per_rank_gib && adm.per_rank_gib[0]) || { used_gib: 0, host_ram_gib: 128 };
        const pct = Math.min(100, (r0.used_gib / (r0.host_ram_gib || 128)) * 100);
        const isAct = r.recipe_id === ov.active_recipe_id;
        const expanded = state.expandedModelId === r.recipe_id;
        const baseArt = artById[r.base_artifact_id];
        const ovArt = r.overlay_artifact_id ? artById[r.overlay_artifact_id] : null;
        const drArt = r.drafter_artifact_id ? artById[r.drafter_artifact_id] : null;
        return `
          <tr>
            <td>
              <strong>${esc(r.label)}</strong>
              <div class="mono muted">${esc(r.served_model)} · ${esc(r.recipe_id)}</div>
            </td>
            <td>
              <span class="pill accent">${esc(String(rp.format || "fp8").toUpperCase())}</span>
              <span class="pill">${fmtCtx(rp.max_context)} ctx · ${esc(rp.slots || 1)} slot</span>
            </td>
            <td style="min-width:190px">
              <div class="mono">${fmtNum(r0.used_gib, 1)} / ${fmtNum(r0.host_ram_gib, 0)} GiB <span class="muted">(+${fmtNum(adm.min_headroom_gib, 1)} free)</span></div>
              <div class="bar-track"><div class="bar-fill ${adm.admitted ? "ok" : "err"}" style="width:${pct.toFixed(0)}%"></div></div>
            </td>
            <td>
              <span class="pill ${isAct ? "ok" : ""}">${isAct ? "RUNNING 4/4" : `stopped (${live.running || 0}/${live.of || 4})`}</span>
            </td>
            <td style="white-space:nowrap">
              <button class="btn ${isAct ? "" : "primary"}" data-activate="${esc(r.recipe_id)}" ${isAct || !ov.control_enabled ? "disabled" : ""}>${isAct ? "Active" : "Start / Switch"}</button>
              <button class="btn" data-toggle-model="${esc(r.recipe_id)}">${expanded ? "Hide" : "Details"}</button>
            </td>
          </tr>
          ${expanded ? `
            <tr class="detail-row">
              <td colspan="5">
                <div class="detail-grid">
                  <div>
                    <div class="muted">Base Weights</div>
                    <div class="mono">${esc(baseArt ? baseArt.name : r.base_artifact_id)}</div>
                    <div class="mono muted">${esc(baseArt ? `${baseArt.source_uri} (${fmtGib(baseArt.size_bytes)})` : "")}</div>
                  </div>
                  <div>
                    <div class="muted">Overlay / Drafter</div>
                    <div class="mono">${ovArt ? `Overlay: ${esc(ovArt.name)}` : "Overlay: none"}</div>
                    <div class="mono">${drArt ? `Drafter: ${esc(drArt.name)}` : "Drafter: none"}</div>
                  </div>
                  <div>
                    <div class="muted">Rank-0 Memory Breakdown (Rule-H)</div>
                    <div class="mono">weights ${fmtNum(r0.weights_gib, 1)} · kv ${fmtNum(r0.kv_gib, 1)} · draft ${fmtNum(r0.drafter_gib, 1)} · ws ${fmtNum(r0.workspace_gib, 1)} · os ${fmtNum(r0.os_baseline_gib, 1)} GiB</div>
                    <div class="muted">${esc(adm.reason || "")}</div>
                  </div>
                </div>
              </td>
            </tr>` : ""}`;
      }).join("");

      const aliasRows = aliases.map((al) => {
        const selectedRid = state.dirtyAliases[al.alias] || al.recipe_id;
        const opts = installedRecipes.map((r) => {
          const rp = r.runtime_profile || {};
          const ctxTag = fmtCtx(rp.max_context) + " ctx";
          return `<option value="${esc(r.recipe_id)}" ${r.recipe_id === selectedRid ? "selected" : ""}>${esc(r.recipe_id)} — ${esc(r.label)} (${esc(ctxTag)})</option>`;
        }).join("");
        return `
          <tr>
            <td style="min-width:210px">
              <div style="display:flex;align-items:center;gap:6px;flex-wrap:nowrap">
                <strong class="mono" style="white-space:nowrap">${esc(al.alias)}</strong>
                <button class="btn" type="button" data-copy-alias="${esc(al.alias)}" style="padding:1px 6px;font-size:11px;white-space:nowrap">Copy</button>
              </div>
              <div class="muted" style="font-size:11px;margin-top:2px">${esc(al.description || "Logical client base name")}</div>
            </td>
            <td style="min-width:260px;max-width:460px">
              <select class="filter-select" data-alias-select="${esc(al.alias)}" style="width:100%;max-width:440px">
                ${opts}
              </select>
              <div class="mono muted" style="font-size:11px;margin-top:2px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(al.served_model || "")}">served_model: ${esc(al.served_model || "—")}</div>
            </td>
            <td style="white-space:nowrap;vertical-align:middle">
              <span class="pill ${al.is_active ? "ok" : ""}">${al.is_active ? "SERVING LIVE" : "mapped"}</span>
            </td>
            <td style="white-space:nowrap;vertical-align:middle">
              <button class="btn" type="button" data-alias-save="${esc(al.alias)}">Save</button>
              <button class="btn primary" type="button" data-alias-activate="${esc(al.alias)}" ${!ov.control_enabled ? "disabled" : ""}>Map &amp; Activate</button>
              <button class="btn" type="button" data-alias-del="${esc(al.alias)}" title="Delete alias">×</button>
            </td>
          </tr>`;
      }).join("");

      const addAliasOpts = installedRecipes.map((r) => `<option value="${esc(r.recipe_id)}">${esc(r.recipe_id)} — ${esc(r.label)}</option>`).join("");

      bodyHtml = `
        <div class="card">
          <div class="card-head">
            <h2>Cluster NVMe Storage (4× Spark)</h2>
            <span class="muted">Available space before downloading new weights</span>
          </div>
          <div class="kpi-row">${diskNodes}</div>
        </div>
        <div class="card" style="border-color:rgba(76,154,255,.35)">
          <div class="card-head">
            <h2>Official Base Model Aliases (客户端母体模型路由)</h2>
            <span class="muted">Clients only configure canonical base names (<span class="mono">ergo</span> / <span class="mono">glm-5.3-flash</span> / <span class="mono">deepseek-v4.1-flash</span>) — switch backend derivative &amp; quantization here</span>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Client Model Name (Alias)</th><th>Backend Quantization Recipe</th><th style="white-space:nowrap">Live Status</th><th style="white-space:nowrap">Action</th></tr></thead>
              <tbody>${aliasRows || '<tr><td colspan="4" class="muted">No aliases configured yet.</td></tr>'}</tbody>
            </table>
          </div>
          <form id="form-add-alias" class="chip-row" style="margin-top:10px;gap:8px;align-items:center">
            <input name="alias" class="search-input" style="min-width:0;width:190px" placeholder="New base alias (e.g. ergo)" required>
            <select name="recipe_id" class="filter-select" style="min-width:0;max-width:360px">${addAliasOpts}</select>
            <input name="description" class="search-input" style="min-width:0;width:220px" placeholder="Description (optional)">
            <button class="btn primary" type="submit">+ Add / Update Alias</button>
          </form>
        </div>
        <div class="card">
          <div class="card-head">
            <h2>Installed Models (${filtered.length})</h2>
            <input id="input-model-search" class="search-input" type="search" placeholder="Filter models by name or format…" value="${esc(state.modelSearch)}">
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Model</th><th>Precision &amp; Context</th><th>Cluster Memory (Rank 0)</th><th>Status</th><th>Action</th></tr></thead>
              <tbody>${rows || '<tr><td colspan="5" class="muted">No matching installed models</td></tr>'}</tbody>
            </table>
          </div>
        </div>`;
    } else if (state.modelsTab === "download") {
      const insp = state.exl3InspectResult;
      const est = state.exl3EstResult;
      bodyHtml = `
        <div class="card">
          <div class="card-head">
            <h2>Download Model from HuggingFace</h2>
            <span class="pill ok">Safe Download Budget: ${fmtDisk(minFree)}</span>
          </div>
          <form id="form-download" class="form-grid">
            <div class="field"><label>HuggingFace Repo</label><input name="source_uri" placeholder="hf://org/model-repo" required></div>
            <div class="field"><label>Revision / Branch</label><input name="revision" value="main"></div>
            <div class="field"><label>Model Type</label>
              <select name="artifact_kind">
                <option value="base_weights">Full Weights (FP8 / BF16 / NVFP4)</option>
                <option value="exl3_weights">EXL3 Quantized Weights</option>
                <option value="overlay">Weight Overlay / Patch</option>
                <option value="drafter">Speculative Drafter</option>
              </select>
            </div>
            <div class="field"><label>Local Path (optional)</label><input name="local_path" placeholder="/srv/mirage/models/..."></div>
            <div class="field"><label>Display Name</label><input name="name" placeholder="Optional display name"></div>
            <div class="field" style="align-self:end"><button class="btn primary" type="submit">Queue Download</button></div>
          </form>
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="card-head">
              <h2>Inspect / Pack Local EXL3 Directory</h2>
              <span class="pill accent">Zero-RAM Header Scan</span>
            </div>
            <form id="form-exl3-local" class="form-grid">
              <div class="field"><label>Local Checkpoint Dir on Hub</label><input name="checkpoint_dir" placeholder="/srv/mirage/models/my-exl3-model" required></div>
              <div class="field" style="align-self:end;display:flex;gap:6px">
                <button class="btn" type="submit" data-exl3-act="inspect">Inspect</button>
                <button class="btn primary" type="button" id="btn-exl3-pack">Pack TP4</button>
              </div>
            </form>
            ${insp ? `
              <div class="chip-row" style="margin-top:8px">
                <span class="pill ${insp.alignment_ok ? "ok" : "err"}">${insp.alignment_ok ? "Hadamard-128 OK" : "Misaligned"}</span>
                <span class="pill accent">${esc(insp.primary_codebook)} · ${fmtNum(insp.avg_exl3_bpw, 2)} bpw</span>
                <span class="pill">${esc(insp.exl3_layer_count)} layers · ${fmtNum(insp.total_weight_gib, 1)} GiB</span>
              </div>` : `<div class="muted" style="margin-top:8px">Reads only safetensors JSON headers; safe on 500+ GB checkpoints.</div>`}
          </div>

          <div class="card">
            <div class="card-head">
              <h2>EXL3 Giant-Model Capacity Planner</h2>
              <span class="pill">4× 128 GiB Spark Calculator</span>
            </div>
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
                <span class="pill">rank0: ${fmtNum(est.rank0_used_gib, 1)} / 128 GiB</span>
                <span class="pill accent">~${fmtNum(est.est_decode_tok_s, 1)} tok/s</span>
              </div>
              <div class="muted" style="margin-top:4px">${esc(est.reason)}</div>` : ""}
          </div>
        </div>`;
    } else {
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
      bodyHtml = `
        <div class="card">
          <div class="card-head">
            <h2>Content-Addressed Artifact Ledger (${state.artifacts.length})</h2>
            <span class="muted">SHA256 provenance &amp; incremental acceptance records</span>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>ID</th><th>Kind</th><th>Name / Source</th><th>SHA256</th><th>Size</th><th>Acceptance</th><th>Action</th></tr></thead>
              <tbody>${artRows || '<tr><td colspan="7" class="muted">No artifacts</td></tr>'}</tbody>
            </table>
          </div>
        </div>`;
    }

    $("#view-models").innerHTML = subBar + bodyHtml;
    bindModelsActions();
  }

  function renderUsage() {
    const u = state.usage;
    const ov = state.overview || {};
    if (!u) {
      $("#view-usage").innerHTML = `<div class="card"><div class="muted">Loading usage analytics…</div></div>`;
      return;
    }
    const gw = u.gateway || ov.gateway || {};
    const s = u.summary || {};
    const tenants = u.by_tenant || [];
    const models = u.by_model || [];
    const inFlight = u.in_flight || [];
    const recent = u.recent_requests || [];
    const allRecipes = (ov.recipes || []).filter(isInstalledRecipe);
    const pricingMap = u.pricing || ov.pricing || {};
    const cnyRate = u.cny_rate || ov.cny_rate || 7.25;
    const knownTenants = Array.from(new Set([
      ...(ov.tenants || []).map((t) => t.tenant_id),
      ...tenants.map((t) => t.tenant_id),
    ])).sort();

    const okPct = s.requests ? (100 - (s.error_rate_pct || 0)).toFixed(1) + "%" : "—";
    const inFlightHtml = inFlight.length ? `
      <div class="card" style="border-color:rgba(76,154,255,.45)">
        <div class="card-head">
          <h2>Live In-Flight Requests (${inFlight.length})</h2>
          <span class="pill accent">streaming now</span>
        </div>
        <div class="chip-row">
          ${inFlight.map((r) => `<span class="pill accent">${esc(r.tenant_label || r.tenant_id)} · ${esc(r.model)} · ${esc(r.endpoint)} · ${fmtNum(r.elapsed_s, 1)}s</span>`).join("")}
        </div>
      </div>` : "";

    const tenantRows = tenants.map((t) => {
      const exp = state.expandedUsageTenant === t.tenant_id;
      const subRows = (t.models || []).map((m) => `
        <tr>
          <td class="mono">${esc(m.recipe_id)} <span class="muted">(${esc(m.model)})</span></td>
          <td>${esc(m.requests)} <span class="muted">(${fmtNum(m.error_rate_pct, 1)}% err)</span></td>
          <td>${fmtTokens(m.prompt_tokens)} <span class="muted">/ ${fmtTokens(m.cached_tokens)} (${fmtNum(m.cache_hit_pct, 1)}%)</span></td>
          <td>${fmtTokens(m.generated_tokens)}</td>
          <td><strong>${fmtTokens(m.total_tokens)}</strong></td>
          <td><strong style="color:var(--ok)">${fmtUsd(m.saved_usd)}</strong> <span class="muted">(${fmtCny(m.saved_cny)})</span></td>
          <td>${fmtNum(m.avg_decode_tok_s, 1)} / ${fmtNum(m.p50_decode_tok_s, 1)} tok/s</td>
          <td>${fmtNum(m.avg_prefill_tok_s, 0)} tok/s</td>
          <td>${fmtMs(m.p50_ttft_ms)} / ${fmtMs(m.p95_ttft_ms)}</td>
          <td>${m.avg_tpot_ms != null ? fmtNum(m.avg_tpot_ms, 1) + " ms" : "—"}</td>
        </tr>`).join("");

      return `
        <tr class="clickable-row" data-usage-expand="${esc(t.tenant_id)}">
          <td>
            <strong>${esc(t.label)}</strong>
            <span class="mono muted" style="margin-left:6px">${esc(t.tenant_id)}</span>
            ${t.in_flight > 0 ? `<span class="pill accent" style="margin-left:6px">${t.in_flight} live</span>` : ""}
            <div class="mono muted" style="font-size:11px">sha256: ${esc(t.token_fingerprint)} · <span class="pill ${t.status === "active" ? "ok" : "err"}" style="padding:0 5px">${esc(t.status)}</span></div>
          </td>
          <td><strong>${esc(t.requests)}</strong>${t.error_requests ? `<div class="muted" style="color:var(--err);font-size:11px">${t.error_requests} err (${fmtNum(t.error_rate_pct, 1)}%)</div>` : `<div class="muted" style="font-size:11px">0 err</div>`}</td>
          <td>${fmtTokens(t.prompt_tokens)}<div class="muted" style="font-size:11px">cached ${fmtTokens(t.cached_tokens)} (${fmtNum(t.cache_hit_pct, 1)}%)</div></td>
          <td><strong>${fmtTokens(t.generated_tokens)}</strong></td>
          <td><strong>${fmtTokens(t.total_tokens)}</strong></td>
          <td><strong style="color:var(--ok)">${fmtUsd(t.saved_usd)}</strong><div class="muted" style="font-size:11px">≈ ${fmtCny(t.saved_cny)} · Opus ${fmtUsd(t.equiv_claude_opus_usd)}</div></td>
          <td><strong>${fmtNum(t.avg_decode_tok_s, 1)}</strong> <span class="muted">/ ${fmtNum(t.p50_decode_tok_s, 1)} tok/s</span></td>
          <td>${fmtNum(t.avg_prefill_tok_s, 0)} <span class="muted">tok/s</span></td>
          <td>${fmtMs(t.p50_ttft_ms)} <span class="muted">/ ${fmtMs(t.p95_ttft_ms)}</span></td>
          <td>${t.avg_tpot_ms != null ? fmtNum(t.avg_tpot_ms, 1) + " ms" : "—"}</td>
          <td class="mono muted">${fmtTs(t.last_active_ts)}</td>
        </tr>
        ${exp ? `
        <tr class="usage-subrow">
          <td colspan="11">
            <div class="muted" style="margin-bottom:6px">Per-Model Breakdown for <strong>${esc(t.label)}</strong> (${esc(t.tenant_id)})</div>
            ${subRows ? `
              <table>
                <thead><tr><th>Model / Recipe</th><th>Reqs</th><th>Prompt / Cached</th><th>Output</th><th>Total</th><th>API Saved ($)</th><th>Decode (Avg/P50)</th><th>Prefill</th><th>TTFT (P50/P95)</th><th>TPOT</th></tr></thead>
                <tbody>${subRows}</tbody>
              </table>` : `<div class="muted">No requests in this time window.</div>`}
          </td>
        </tr>` : ""}`;
    }).join("");

    const modelRows = models.map((m) => {
      const pr = m.price_ref || {};
      return `
      <tr>
        <td><strong>${esc(m.recipe_label || m.recipe_id)}</strong><div class="mono muted" style="font-size:11px">${esc(m.recipe_id)} · ${esc(m.model)}</div></td>
        <td>${esc(m.requests)} <span class="muted">(${fmtNum(m.error_rate_pct, 1)}% err)</span></td>
        <td>${fmtTokens(m.total_tokens)}<div class="muted" style="font-size:11px">in ${fmtTokens(m.prompt_tokens)} · out ${fmtTokens(m.generated_tokens)}</div></td>
        <td><span class="pill ${m.cache_hit_pct >= 50 ? "ok" : ""}">${fmtNum(m.cache_hit_pct, 1)}%</span></td>
        <td>
          <strong style="color:var(--ok)">${fmtUsd(m.saved_usd)}</strong> <span class="muted">(${fmtCny(m.saved_cny)})</span>
          <div class="mono muted" style="font-size:11px">${esc(pr.label || m.pricing_key || "")}: $${fmtNum(pr.input_usd_per_m, 2)} / $${fmtNum(pr.cached_input_usd_per_m, 3)} / $${fmtNum(pr.output_usd_per_m, 2)} per 1M</div>
        </td>
        <td><strong>${fmtNum(m.avg_decode_tok_s, 1)}</strong> <span class="muted">/ P50 ${fmtNum(m.p50_decode_tok_s, 1)} / P95 ${fmtNum(m.p95_decode_tok_s, 1)} tok/s</span></td>
        <td>${fmtNum(m.avg_prefill_tok_s, 0)} <span class="muted">tok/s</span></td>
        <td>${fmtMs(m.p50_ttft_ms)} <span class="muted">/ ${fmtMs(m.p95_ttft_ms)}</span></td>
        <td>${m.avg_tpot_ms != null ? fmtNum(m.avg_tpot_ms, 1) + " ms" : "—"}</td>
      </tr>`;
    }).join("");

    const reqRows = recent.map((r) => {
      const hitPct = r.prompt_tokens > 0 ? (100.0 * (r.cached_tokens || 0) / r.prompt_tokens) : 0;
      const stCls = r.status === "ok" ? "ok" : "err";
      return `
        <tr>
          <td class="mono muted">${fmtTs(r.ts)}</td>
          <td><strong>${esc(r.tenant_label || r.tenant_id)}</strong><div class="mono muted" style="font-size:11px">${esc(r.tenant_id)}</div></td>
          <td class="mono">${esc(r.recipe_id)}<div class="muted" style="font-size:11px">${esc(r.endpoint || "—")} ${r.stream ? "· SSE" : "· JSON"}</div></td>
          <td><span class="pill ${stCls}">${esc(r.status)}</span></td>
          <td>${fmtTokens(r.prompt_tokens)}<div class="muted" style="font-size:11px">${fmtTokens(r.cached_tokens)} (${hitPct.toFixed(0)}%)</div></td>
          <td><strong>${fmtTokens(r.generated_tokens)}</strong></td>
          <td class="mono" style="color:var(--ok)"><strong>${fmtUsd(r.saved_usd)}</strong></td>
          <td>${r.ttft_s != null ? fmtMs(r.ttft_s * 1000) : "—"}</td>
          <td>${r.prefill_tok_s != null ? fmtNum(r.prefill_tok_s, 0) + " tok/s" : "—"}</td>
          <td><strong>${r.decode_tok_s != null ? fmtNum(r.decode_tok_s, 1) + " tok/s" : "—"}</strong></td>
          <td>${r.tpot_ms != null ? fmtNum(r.tpot_ms, 1) + " ms" : "—"}</td>
          <td>${r.total_s != null ? fmtNum(r.total_s, 2) + " s" : "—"}</td>
        </tr>`;
    }).join("");

    const pricingRows = Object.entries(pricingMap).map(([key, p]) => `
      <tr>
        <td class="mono"><strong>${esc(key)}</strong><div class="muted" style="font-size:11px">${esc(p.label || "")}</div></td>
        <td class="muted">${esc(p.source || p.provider || "")}</td>
        <td><input type="number" step="0.001" min="0" class="num-input" data-price-key="${esc(key)}" data-price-field="input_usd_per_m" value="${esc(p.input_usd_per_m)}"></td>
        <td><input type="number" step="0.001" min="0" class="num-input" data-price-key="${esc(key)}" data-price-field="cached_input_usd_per_m" value="${esc(p.cached_input_usd_per_m)}"></td>
        <td><input type="number" step="0.001" min="0" class="num-input" data-price-key="${esc(key)}" data-price-field="output_usd_per_m" value="${esc(p.output_usd_per_m)}"></td>
      </tr>`).join("");

    const winLabel = state.usageHours <= 0 ? "All-Time" : (state.usageHours >= 24 ? (state.usageHours / 24) + "d" : state.usageHours + "h");
    destroyCharts("#chart-usage-");

    $("#view-usage").innerHTML = `
      <div class="card">
        <div class="gw-bar">
          <div>
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:4px">
              <h2 style="margin:0">Multi-Tenant API Gateway &amp; Per-Token Telemetry</h2>
              <span class="pill ${gw.enabled ? "ok" : "warn"}">${gw.enabled ? "gateway online" : "gateway disabled"}</span>
            </div>
            <div class="muted">Point Claude Code / Codex / OpenAI SDK here with each user's <span class="mono">sk-mirage-...</span> Bearer token to track exact per-user tokens, cache hit rate, TTFT, TPOT, and prefill/decode speed across all models.</div>
          </div>
          <div class="gw-endpoints">
            ${gw.enabled ? `
              <span class="code-pill">OpenAI: <strong>${esc(gw.openai_base_url)}</strong> <button class="btn" type="button" data-copy-url="${esc(gw.openai_base_url)}" style="padding:2px 7px;font-size:11px">Copy</button></span>
              <span class="code-pill">Anthropic: <strong>${esc(gw.anthropic_base_url)}</strong> <button class="btn" type="button" data-copy-url="${esc(gw.anthropic_base_url)}" style="padding:2px 7px;font-size:11px">Copy</button></span>` : ""}
            <button class="btn primary" type="button" id="btn-usage-manage-tokens">Manage API Tokens →</button>
          </div>
        </div>
      </div>

      ${inFlightHtml}

      <div class="card">
        <div class="card-head">
          <h2>Usage, API Savings &amp; Speed Overview (${esc(winLabel)})</h2>
          <div class="chip-row">
            ${[1, 6, 24, 168, 720, 0].map((hr) => `<button class="btn ${state.usageHours === hr ? "primary" : ""}" data-usage-hours="${hr}">${hr === 0 ? "All" : (hr >= 24 ? (hr / 24) + "d" : hr + "h")}</button>`).join("")}
            <select id="sel-usage-tenant" class="filter-select">
              <option value="">All Users / Tokens</option>
              ${knownTenants.map((tid) => `<option value="${esc(tid)}" ${state.usageTenant === tid ? "selected" : ""}>${esc(tid)}</option>`).join("")}
            </select>
            <select id="sel-usage-recipe" class="filter-select">
              <option value="">All Models</option>
              ${allRecipes.map((r) => `<option value="${esc(r.recipe_id)}" ${state.usageRecipe === r.recipe_id ? "selected" : ""}>${esc(r.recipe_id)}</option>`).join("")}
            </select>
          </div>
        </div>
        <div class="kpi-row">
          <div class="kpi" style="border-color:rgba(46,204,113,.45);min-width:220px">
            <div class="label">DGX Spark Saved (Official API Rate)</div>
            <div class="val" style="color:var(--ok)">${fmtUsd(s.saved_usd || 0)} <span style="font-size:13px;color:var(--muted)">≈ ${fmtCny(s.saved_cny || 0)}</span></div>
            <div class="sub">vs Sonnet 5.5: <strong>${fmtUsd(s.equiv_claude_sonnet_usd || 0)}</strong> · Opus 5.5: <strong>${fmtUsd(s.equiv_claude_opus_usd || 0)}</strong></div>
            <div class="sub">in ${fmtUsd(s.input_usd || 0)} · cache ${fmtUsd(s.cached_usd || 0)} · out ${fmtUsd(s.output_usd || 0)} (cache saved ${fmtUsd(s.cache_saved_usd || 0)})</div>
          </div>
          <div class="kpi"><div class="label">Total Tokens</div><div class="val">${fmtTokens(s.total_tokens || 0)}</div><div class="sub">in ${fmtTokens(s.prompt_tokens || 0)} · out ${fmtTokens(s.generated_tokens || 0)}</div></div>
          <div class="kpi"><div class="label">Requests</div><div class="val">${esc(s.requests || 0)}</div><div class="sub">ok ${okPct} · ${esc(s.error_requests || 0)} err</div></div>
          <div class="kpi"><div class="label">KV Cache Hit</div><div class="val">${fmtNum(s.cache_hit_pct || 0, 1)}%</div><div class="sub">${fmtTokens(s.cached_tokens || 0)} reused</div></div>
          <div class="kpi"><div class="label">Decode Speed</div><div class="val">${fmtNum(s.avg_decode_tok_s, 1)} <span style="font-size:12px">tok/s</span></div><div class="sub">P50 ${fmtNum(s.p50_decode_tok_s, 1)} · P95 ${fmtNum(s.p95_decode_tok_s, 1)}</div></div>
          <div class="kpi"><div class="label">Prefill / TTFT</div><div class="val">${fmtMs(s.p50_ttft_ms)}</div><div class="sub">Prefill ${fmtNum(s.avg_prefill_tok_s, 0)} t/s · TPOT ${s.avg_tpot_ms != null ? fmtNum(s.avg_tpot_ms, 1) + " ms" : "—"}</div></div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Throughput &amp; Latency Trends</h2>
          <span class="muted">Bucket size: ${u.bucket_s >= 3600 ? (u.bucket_s / 3600) + "h" : (u.bucket_s / 60) + "m"}</span>
        </div>
        <div class="grid-2">
          <div><div class="muted" style="margin-bottom:4px">Token Volume (Prompt / Cached / Output)</div><div id="chart-usage-tokens" class="chart-wrap"></div></div>
          <div><div class="muted" style="margin-bottom:4px">Decode Throughput (tok/s)</div><div id="chart-usage-decode" class="chart-wrap"></div></div>
          <div><div class="muted" style="margin-bottom:4px">Time To First Token — TTFT (ms)</div><div id="chart-usage-ttft" class="chart-wrap"></div></div>
          <div><div class="muted" style="margin-bottom:4px">Effective Prefill Throughput (tok/s)</div><div id="chart-usage-prefill" class="chart-wrap"></div></div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Usage &amp; Speed by API Token / User (${tenants.length})</h2>
          <span class="muted">Click any user row to expand per-model breakdown</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>User / API Token</th><th>Requests</th><th>Prompt / Cached</th><th>Output</th><th>Total</th><th>API Saved ($)</th><th>Decode (Avg/P50)</th><th>Prefill</th><th>TTFT (P50/P95)</th><th>TPOT</th><th>Last Active</th></tr></thead>
            <tbody>${tenantRows || '<tr><td colspan="11" class="muted">No API gateway traffic recorded in this window yet.</td></tr>'}</tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Observed Performance &amp; API Savings by Model (${models.length})</h2>
          <span class="muted">Production speed &amp; official API cost comparison across serving models</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Model / Recipe</th><th>Requests</th><th>Tokens</th><th>Cache Hit</th><th>Official API Value ($)</th><th>Decode (Avg / P50 / P95)</th><th>Prefill</th><th>TTFT (P50 / P95)</th><th>TPOT</th></tr></thead>
            <tbody>${modelRows || '<tr><td colspan="9" class="muted">No model traffic recorded in this window yet.</td></tr>'}</tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Recent Gateway Requests (${recent.length})</h2>
          <span class="muted">Per-request token accounting, API value, TTFT, prefill/decode speed &amp; TPOT</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Time</th><th>User</th><th>Model / API</th><th>Status</th><th>Prompt (Cache)</th><th>Output</th><th>Saved ($)</th><th>TTFT</th><th>Prefill</th><th>Decode</th><th>TPOT</th><th>Total</th></tr></thead>
            <tbody>${reqRows || '<tr><td colspan="12" class="muted">No requests recorded yet.</td></tr>'}</tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Official API Reference Pricing ($ / 1M Tokens)</h2>
          <div class="chip-row">
            <label class="muted" style="font-size:12px">CNY/USD: <input id="input-cny-rate" type="number" step="0.01" min="0.1" class="num-input" style="width:76px;margin-left:4px" value="${esc(cnyRate)}"></label>
            <button class="btn primary" type="button" id="btn-save-pricing">Save Pricing</button>
            <button class="btn" type="button" id="btn-reset-pricing">Reset Official Defaults</button>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Model Key</th><th>Official Price Source</th><th>Input ($/1M)</th><th>Cached Input ($/1M)</th><th>Output ($/1M)</th></tr></thead>
            <tbody>${pricingRows}</tbody>
          </table>
        </div>
      </div>`;

    bindUsageActions();
    drawUsageCharts(u.timeseries || []);
  }

  function drawUsageCharts(tsRows) {
    if (typeof uPlot === "undefined") return;
    const renderOne = (sel, seriesDefs, unit) => {
      const el = $(sel);
      if (!el) return;
      if (state.charts[sel]) {
        try { state.charts[sel].destroy(); } catch (_) {}
        delete state.charts[sel];
      }
      if (!tsRows || tsRows.length < 2) {
        el.innerHTML = `<div class="muted" style="padding:32px 8px">Need ≥2 time buckets with traffic to plot trend…</div>`;
        return;
      }
      const xs = tsRows.map((r) => Number(r.ts));
      const ys = seriesDefs.map((d) => tsRows.map((r) => (r[d.key] == null ? null : Number(r[d.key]))));
      if (ys.every((arr) => arr.every((v) => v == null))) {
        el.innerHTML = `<div class="muted" style="padding:32px 8px">No measured samples yet…</div>`;
        return;
      }
      el.innerHTML = "";
      state.charts[sel] = new uPlot({
        width: Math.max(280, el.clientWidth - 4),
        height: 185,
        scales: { x: { time: true } },
        axes: [
          { stroke: "#8b99b2", grid: { stroke: "#1c2434" } },
          { stroke: "#8b99b2", grid: { stroke: "#1c2434" }, values: (_, vals) => vals.map((v) => `${v}${unit}`) },
        ],
        series: [{ label: "time" }].concat(seriesDefs.map((d) => ({ label: d.label, stroke: d.color, width: 2 }))),
      }, [xs, ...ys], el);
    };

    renderOne("#chart-usage-tokens", [
      { key: "prompt_tokens", label: "Prompt", color: "#4c9aff" },
      { key: "cached_tokens", label: "Cached", color: "#2ecc71" },
      { key: "generated_tokens", label: "Output", color: "#f1c40f" },
    ], "");
    renderOne("#chart-usage-decode", [
      { key: "avg_decode_tok_s", label: "Decode", color: "#2ecc71" },
    ], " t/s");
    renderOne("#chart-usage-ttft", [
      { key: "avg_ttft_ms", label: "TTFT", color: "#ff5c6c" },
    ], " ms");
    renderOne("#chart-usage-prefill", [
      { key: "avg_prefill_tok_s", label: "Prefill", color: "#4c9aff" },
    ], " t/s");
  }

  function bindUsageActions() {
    document.querySelectorAll("[data-copy-url]").forEach((btn) => {
      btn.onclick = async () => {
        const ok = await copyText(btn.dataset.copyUrl);
        toast(ok ? `Copied ${btn.dataset.copyUrl}` : "Copy failed");
      };
    });
    const manageBtn = $("#btn-usage-manage-tokens");
    if (manageBtn) manageBtn.onclick = () => switchView("evolution");
    document.querySelectorAll("[data-usage-hours]").forEach((btn) => {
      btn.onclick = async () => {
        state.usageHours = Number(btn.dataset.usageHours);
        await loadUsage();
        renderUsage();
      };
    });
    const selT = $("#sel-usage-tenant");
    if (selT) {
      selT.onchange = async () => {
        state.usageTenant = selT.value;
        await loadUsage();
        renderUsage();
      };
    }
    const selR = $("#sel-usage-recipe");
    if (selR) {
      selR.onchange = async () => {
        state.usageRecipe = selR.value;
        await loadUsage();
        renderUsage();
      };
    }
    document.querySelectorAll("[data-usage-expand]").forEach((tr) => {
      tr.onclick = () => {
        const tid = tr.dataset.usageExpand;
        state.expandedUsageTenant = state.expandedUsageTenant === tid ? null : tid;
        renderUsage();
      };
    });
    document.querySelectorAll("[data-price-key]").forEach((inp) => {
      inp.oninput = () => { state.dirtyPricing = true; };
    });
    const cnyInput = $("#input-cny-rate");
    if (cnyInput) {
      cnyInput.oninput = () => { state.dirtyPricing = true; };
    }
    const savePriceBtn = $("#btn-save-pricing");
    if (savePriceBtn) {
      savePriceBtn.onclick = async () => {
        const updates = {};
        let invalidMsg = null;
        document.querySelectorAll("[data-price-key]").forEach((inp) => {
          if (invalidMsg) return;
          const k = inp.dataset.priceKey;
          const f = inp.dataset.priceField;
          const raw = String(inp.value == null ? "" : inp.value).trim();
          const num = Number(raw);
          if (raw === "" || !Number.isFinite(num) || num < 0) {
            invalidMsg = `Invalid ${f} for ${k}: enter a number >= 0`;
            return;
          }
          updates[k] = updates[k] || {};
          updates[k][f] = num;
        });
        if (invalidMsg) {
          toast(invalidMsg);
          return;
        }
        const cnyInp = $("#input-cny-rate");
        let cny = undefined;
        if (cnyInp) {
          const rawCny = String(cnyInp.value == null ? "" : cnyInp.value).trim();
          cny = Number(rawCny);
          if (rawCny === "" || !Number.isFinite(cny) || cny <= 0 || cny > 1000) {
            toast("Invalid CNY/USD rate: enter a number in (0, 1000]");
            return;
          }
        }
        try {
          await apiWrite("PUT", "/api/pricing", { pricing: updates, cny_rate: cny, actor: "studio" });
          state.dirtyPricing = false;
          toast("Saved reference API pricing");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`Pricing save failed: ${e.message}`); }
      };
    }
    const resetPriceBtn = $("#btn-reset-pricing");
    if (resetPriceBtn) {
      resetPriceBtn.onclick = async () => {
        try {
          await apiWrite("POST", "/api/pricing/reset", { actor: "studio" });
          state.dirtyPricing = false;
          toast("Reset pricing to official 2026 provider rates");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`Reset failed: ${e.message}`); }
      };
    }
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
        <div class="table-wrap">
          <table>
            <thead><tr><th>Job ID</th><th>Kind</th><th>Title</th><th>State</th><th>Resource</th><th>Progress</th><th>Actions</th></tr></thead>
            <tbody>${jobRows || '<tr><td colspan="7" class="muted">No jobs yet</td></tr>'}</tbody>
          </table>
        </div>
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
        <div class="table-wrap">
          <table>
            <thead><tr><th>Gate ID</th><th>Recipe / Suite</th><th>Verdict</th><th>Clock / Twin</th><th>Approval</th><th>Action</th></tr></thead>
            <tbody>${gateRows || '<tr><td colspan="6" class="muted">No gate verdicts recorded yet</td></tr>'}</tbody>
          </table>
        </div>
      </div>`;
    bindJobsActions();
  }

  function renderEvolution() {
    const evo = state.evolution;
    if (!evo) return;
    const p = evo.policy || {};
    const tel = evo.telemetry || {};
    const mems = evo.memories || { config: {}, memories: [], active_count: 0, proposed_count: 0, playbook_tokens: 0, playbook_version: "empty", playbook_preview: "" };
    const memCfg = mems.config || {};
    const tenants = evo.tenants || [];
    const activeFamily = evo.model_family || evo.active_model_family || "ergo";
    const activeTenant = evo.tenant_id || "shared";
    const selectedTenantObj = tenants.find((t) => t.tenant_id === activeTenant) || null;
    const selectedTenantMode = selectedTenantObj ? selectedTenantObj.learning_mode : "shared";
    const playbookModeWarning = (activeTenant !== "shared" && selectedTenantMode === "off")
      ? `<div class="muted" style="color:var(--warn);font-size:12px;margin-bottom:8px">注意：租户 <strong>${esc(activeTenant)}</strong> 当前处于 <strong>off</strong> 模式，不会采集对话也不会注入 Playbook。如需生效，请在下方租户表中切换为 <code>isolated</code>。</div>`
      : (activeTenant !== "shared" && selectedTenantMode === "shared")
      ? `<div class="muted" style="color:var(--warn);font-size:12px;margin-bottom:8px">注意：租户 <strong>${esc(activeTenant)}</strong> 当前处于 <strong>shared</strong> 模式，实际对话会读取 <code>shared</code> 公共 Playbook（不会读取该租户私有规则）。</div>`
      : "";
    const families = (evo.model_families && evo.model_families.length) ? evo.model_families : [activeFamily];
    const tenantOpts = [
      { id: "shared", label: "shared (共享全局池)" },
      ...tenants.map((t) => ({ id: t.tenant_id, label: `${t.tenant_id} (${t.label} · ${t.learning_mode})` })),
    ];
    const minTokTarget = activeTenant === "shared"
      ? Math.max(1, Number(p.min_new_train_tokens || 200000))
      : Math.max(1, Number(p.tenant_lora_min_train_tokens || 60000));
    const trainTok = Number(tel.train_tokens || 0);
    const poolPct = Math.min(100, Math.round((trainTok / minTokTarget) * 100));
    const domainsTxt = Object.entries(tel.by_domain || {})
      .map(([k, v]) => `${k}:${fmtTokens((v && v.generated_tokens) || 0)}`)
      .join(" · ") || "暂无样本";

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
          <button class="btn" data-tenant-select="${esc(t.tenant_id)}">查看进化</button>
          <button class="btn" data-tenant-usage="${esc(t.tenant_id)}">Usage</button>
          ${t.learning_mode === "isolated" ? `<button class="btn primary" data-tenant-cycle="${esc(t.tenant_id)}">Run Cycle</button>` : ""}
          <button class="btn" data-tenant-mode="${esc(t.tenant_id)}" data-next-mode="${t.learning_mode === "off" ? "isolated" : t.learning_mode === "isolated" ? "shared" : "off"}">${t.learning_mode === "off" ? "启用隔离" : t.learning_mode === "isolated" ? "切共享" : "停用"}</button>
        </td>
      </tr>`;
    }).join("");

    const memRows = (mems.memories || []).map((m) => `
      <tr>
        <td><span class="pill ${m.status === "active" ? "ok" : m.status === "proposed" ? "warn" : ""}">${esc(m.status === "active" ? "已启用" : m.status === "proposed" ? "待审核" : "已停用")}</span></td>
        <td><span class="pill">${esc(m.category)}</span></td>
        <td><strong>${esc(m.title)}</strong><div class="muted" style="font-size:12px;margin-top:2px;white-space:pre-wrap">${esc(m.content)}</div></td>
        <td class="mono">${esc(m.hits || 0)} 次</td>
        <td>
          <div class="chip-row" style="margin:0">
            ${m.status !== "active" ? `<button class="btn ok" data-mem-status="${esc(m.memory_id)}" data-next-status="active">批准启用</button>` : `<button class="btn" data-mem-status="${esc(m.memory_id)}" data-next-status="disabled">暂停</button>`}
            <button class="btn danger" data-mem-del="${esc(m.memory_id)}">删除</button>
          </div>
        </td>
      </tr>`).join("");

    const rtAdapters = evo.runtime_adapters || {};
    const rtRawLoaded = rtAdapters.loaded;
    const rtLoadedEntries = Array.isArray(rtRawLoaded)
      ? rtRawLoaded.filter((x) => x && x.tenant_id).map((x) => [String(x.tenant_id), x])
      : ((rtRawLoaded && typeof rtRawLoaded === "object") ? Object.entries(rtRawLoaded) : []);
    const rtAdapterRows = rtLoadedEntries.map(([tid, info]) => {
      const inf = info || {};
      const isGpuActive = rtAdapters.active_gpu_tenant === tid;
      const isEvalTenant = tid === "__evo_eval__";
      const hasConf = Boolean(inf.has_confidence || (Number(inf.flags || 0) & 1));
      return `
      <tr>
        <td class="mono"><strong>${esc(tid)}</strong> ${isGpuActive ? '<span class="pill ok">GPU 生效中</span>' : ""} ${isEvalTenant ? '<span class="pill warn">M4 评测中</span>' : ""}</td>
        <td class="mono">${esc(inf.adapter_id || "—")}</td>
        <td class="mono">${fmtNum((inf.bytes || 0) / 1048576, 2)} MiB</td>
        <td>w1:${esc(inf.w1_rows || 0)} · w2:${esc(inf.w2_rows || 0)}${hasConf ? " · conf" : ""}</td>
        <td class="mono muted">${esc(String(inf.sha256 || "").slice(0, 12))}…</td>
        <td>${isEvalTenant ? '<span class="muted">自动卸载</span>' : `<button class="btn danger" data-rt-unload="${esc(tid)}">一键回滚基座</button>`}</td>
      </tr>`;
    }).join("");
    const rtErrNote = (!rtAdapters.supported && rtAdapters.error)
      ? `<div class="muted" style="color:var(--warn);font-size:12px;margin-bottom:8px">引擎状态：${esc(rtAdapters.error)}</div>`
      : "";
    const rtAdapterCardHtml = activeFamily === "ergo" ? `
      <div class="card" style="border-color:rgba(163,113,247,.32)">
        <div class="card-head">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <h2>M3 运行时 DSpark 适配器（零显存热切换 · &lt;0.2 ms 一键回滚）</h2>
            <span class="pill ${rtAdapters.supported ? "ok" : ""}">${rtAdapters.supported ? "引擎支持热切换" : "等待 M3 引擎上线"}</span>
            ${rtAdapters.active_gpu_tenant ? `<span class="pill accent">当前 GPU: ${esc(rtAdapters.active_gpu_tenant)}</span>` : `<span class="pill">当前 GPU: 原始基座</span>`}
          </div>
          <div class="chip-row" style="margin:0">
            <span class="pill">切换次数: ${esc(rtAdapters.swap_count || 0)}</span>
            <span class="pill">平均耗时: ${fmtNum(rtAdapters.swap_avg_us || 0, 1)} μs</span>
          </div>
        </div>
        ${rtErrNote}
        <div class="table-wrap">
          <table>
            <thead><tr><th>租户</th><th>适配器 ID</th><th>体积 (0 GPU 显存)</th><th>覆盖范围</th><th>SHA256</th><th>操作</th></tr></thead>
            <tbody>${rtAdapterRows || '<tr><td colspan="6" class="muted">当前所有租户均运行在冻结原始 DSpark 基座上。完成 M3 闲时微调并批准发布后，将自动热加载到此处。</td></tr>'}</tbody>
          </table>
        </div>
      </div>` : "";

    const rstats = evo.router_stats || {};
    const rTiers = rstats.tiers || {};
    const rMem = rstats.memory_ledger || {};
    const rStatusPill = rstats.drift_alert
      ? '<span class="pill warn">热专家漂移 · 建议重打包</span>'
      : rstats.ready_for_repack
      ? '<span class="pill ok">分布已收敛 · 可生成 S3.2 混合精度包</span>'
      : `<span class="pill">冷启动采集中 (${fmtNum(rstats.token_progress_pct || 0, 1)}%)</span>`;
    const routerCardHtml = activeFamily === "ergo" ? `
      <div class="card" style="border-color:rgba(56,189,248,.32)">
        <div class="card-head">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <h2>S3.1 MoE 热专家遥测 &amp; Usage-Aware 混合精度就绪度</h2>
            ${rStatusPill}
          </div>
          <div class="chip-row" style="margin:0">
            <button class="btn" type="button" id="btn-router-plan" ${!(rstats.windows > 0) ? "disabled" : ""}>预览 S3.2 位宽方案</button>
            <button class="btn" type="button" id="btn-router-poll">立即采集一次</button>
          </div>
        </div>
        <div class="kpi-row" style="margin-bottom:8px">
          <div class="kpi"><div class="label">已观测 Tokens</div><div class="val">${fmtTokens(rstats.observed_tokens || 0)}</div><div class="sub">门槛 ${fmtTokens(rstats.min_tokens_threshold || 10000000)} · ${esc(rstats.windows || 0)} 窗口</div></div>
          <div class="kpi"><div class="label">Top-20% 窗口收敛度</div><div class="val">${rstats.top20_jaccard != null ? `${fmtNum(rstats.top20_jaccard * 100, 1)}%` : "待 2 窗口"}</div><div class="sub">目标 ≥ ${fmtNum((rstats.jaccard_threshold || 0.9) * 100, 0)}%</div></div>
          <div class="kpi"><div class="label">热/温/冷 流量占比</div><div class="val">${rTiers.tier_a_hot ? `${fmtNum(rTiers.tier_a_hot.traffic_share_pct, 1)}% / ${fmtNum(rTiers.tier_b_warm.traffic_share_pct, 1)}% / ${fmtNum(rTiers.tier_c_cold.traffic_share_pct, 1)}%` : "—"}</div><div class="sub">4bpw(20%) · 3bpw(30%) · 2bpw(50%)</div></div>
          <div class="kpi"><div class="label">预计净省内存</div><div class="val" style="color:var(--ok)">${rMem.est_saved_gib_per_rank != null ? `-${fmtNum(rMem.est_saved_gib_per_rank, 1)} GiB/卡` : "—"}</div><div class="sub">${rMem.est_saved_gib_cluster != null ? `全集群 -${fmtNum(rMem.est_saved_gib_cluster, 1)} GiB · 解锁 ${esc(rMem.est_unlocked_concurrency || 6)}+ 并发` : "冷启动期不动原版 3.08bpw"}</div></div>
        </div>
      </div>` : "";

    const rsiRuns = evo.rsi_runs || [];
    const lastRsi = rsiRuns[0] || null;
    const liveStaleCount = Number(evo.stale_memories_count || 0);
    const rsiDisabled = Boolean(selectedTenantObj && (selectedTenantObj.learning_mode === "off" || selectedTenantObj.status !== "active"));
    const rsiCardHtml = `
      <div class="card" style="border-color:rgba(46,204,113,.30)">
        <div class="card-head">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <h2>S4.1 轨迹级正则化 RSI（多轮纠错复盘 · Dream-RSI 留出回放门禁）</h2>
            <span class="pill ok">0% 权重漂移 · 0% KV 失效</span>
          </div>
          <div class="chip-row" style="margin:0">
            <button class="btn" type="button" id="btn-rsi-prune" ${(!ov.control_enabled || rsiDisabled || liveStaleCount <= 0) ? "disabled" : ""}>清理过期规则 (${esc(liveStaleCount)})</button>
            <button class="btn primary" type="button" id="btn-run-rsi" ${rsiDisabled ? "disabled" : ""}>立即复盘轨迹 (${esc(activeTenant)})</button>
          </div>
        </div>
        <div class="muted" style="font-size:12px">
          ${lastRsi
            ? `最近复盘（${esc(lastRsi.rsi_run_id)}）：分析 <strong>${esc(lastRsi.trajectories_total || 0)} 条会话轨迹</strong>（留出 ${esc(lastRsi.heldout_trajectories || 0)} 条）· 挖掘候选 ${esc(lastRsi.candidates_mined || 0)} 条 · 通过门禁生成提案 <strong>${esc(lastRsi.proposals_created || 0)} 条</strong> · 过期零命中规则 ${esc((lastRsi.stale_memory_ids || []).length)} 条`
            : "点击右侧按钮离线复盘该租户的多轮 TraceVault 历史轨迹，自动从工具报错→修复闭环与用户纠偏中提炼规则，并经留出集门禁验证后写入上方 Playbook 审核表。"}
        </div>
      </div>`;

    const runRows = (evo.runs || []).map((r) => {
      const pe = r.paired_eval || {};
      const evMode = pe.eval_mode || "";
      const modePill = evMode === "real_paired_replay"
        ? '<span class="pill ok">实机配对回放</span>'
        : evMode === "offline_rehearsal"
        ? '<span class="pill">离线演练</span>'
        : "";
      const gainInfo = pe.recent_heldout_gain && pe.recent_heldout_gain.gain_pct != null
        ? ` · gain ${fmtNum(pe.recent_heldout_gain.gain_pct, 2)}% (SE ${fmtNum(pe.recent_heldout_gain.se_pct, 2)}%)`
        : "";
      const canPromote = r.state === "awaiting_approval" && evMode !== "offline_rehearsal";
      const promoteCell = canPromote
        ? `<button class="btn ok" data-evo-promote="${esc(r.run_id)}">Promote</button>`
        : (r.state === "awaiting_approval" ? '<span class="muted">仅离线演练不可发布</span>' : esc(r.approved_by || "—"));
      return `
      <tr>
        <td class="mono">${esc(r.run_id)}</td>
        <td><span class="pill ${r.tenant_id === "shared" ? "" : "accent"}">${esc(r.tenant_id)}</span> <span class="muted">${esc(r.adapter_scope)}</span></td>
        <td>${esc(r.recipe_id)}</td>
        <td><span class="pill ${pillClass(r.state)}">${esc(r.state)}</span> ${modePill}</td>
        <td>${esc(r.trigger_reason)}${esc(gainInfo)}</td>
        <td>${fmtTokens(r.train_tokens)} tok / ${esc(r.heldout_anchors)} anchors</td>
        <td>${promoteCell}</td>
      </tr>`;
    }).join("");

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
      <div class="card" style="border-color:rgba(88,166,255,.32)">
        <div class="card-head">
          <div>
            <h2>自进化中心（零降智 · 无损提速 + 越用越专业）</h2>
            <div class="muted" style="font-size:12px">1.1T 目标模型权重 100% 冻结（零降智保证）；仅进化无损推测加速 + 会话锁定的专业 Playbook（零 KV 缓存失效）</div>
          </div>
          <div class="chip-row" style="margin:0">
            <select id="sel-evo-family" title="切换模型家族">
              ${families.map((f) => `<option value="${esc(f)}" ${f === activeFamily ? "selected" : ""}>模型: ${esc(f)}${f === evo.active_model_family ? " (当前在线)" : ""}</option>`).join("")}
            </select>
            <select id="sel-evo-tenant" title="切换租户视角">
              ${tenantOpts.map((o) => `<option value="${esc(o.id)}" ${o.id === activeTenant ? "selected" : ""}>租户: ${esc(o.label)}</option>`).join("")}
            </select>
          </div>
        </div>
        <div class="kpi-row" style="margin-bottom:10px">
          <div class="kpi"><div class="label">训练池 (85% · 已脱敏)</div><div class="val">${fmtTokens(trainTok)} / ${fmtTokens(minTokTarget)}</div><div class="sub">${poolPct}% 达标 · ${esc(domainsTxt)}</div></div>
          <div class="kpi"><div class="label">留出评测锁 (15%)</div><div class="val">${fmtTokens(tel.heldout_tokens || 0)} tok</div><div class="sub">64-gram 防泄漏锁开启</div></div>
          <div class="kpi"><div class="label">真实推测步长 τ</div><div class="val">${tel.rolling_tau ? fmtNum(tel.rolling_tau, 2) + "x" : "待采集"}</div><div class="sub">无损加速倍率（100% 等价输出）</div></div>
          <div class="kpi"><div class="label">平均生成速度</div><div class="val">${tel.mean_decode_tok_s ? fmtNum(tel.mean_decode_tok_s, 1) + " tok/s" : "待采集"}</div><div class="sub">样本数: ${esc(tel.total_samples || 0)}</div></div>
          <div class="kpi"><div class="label">专业 Playbook</div><div class="val">${esc(mems.active_count || 0)} 条生效</div><div class="sub">${esc(mems.proposed_count || 0)} 条待审核 · ~${esc(mems.playbook_tokens || 0)} tok</div></div>
        </div>
        <div class="bar-track"><div class="bar-fill ${poolPct >= 100 ? "ok" : "accent"}" style="width:${poolPct}%"></div></div>
      </div>

      <div class="card" style="border-color:rgba(46,204,113,.28)">
        <div class="card-head">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <h2>专业经验 Playbook（租户: <span class="mono">${esc(activeTenant)}</span> · 零 KV 缓存失效）</h2>
            <span class="pill ${memCfg.enabled ? "ok" : ""}">${memCfg.enabled ? "已开启注入" : "已关闭注入"}</span>
            <span class="pill ${memCfg.auto_extract ? "accent" : ""}">${memCfg.auto_extract ? "自动提炼建议: 开" : "自动提炼建议: 关"}</span>
            <span class="pill">版本 v=${esc(mems.playbook_version || "empty")}</span>
          </div>
          <div class="chip-row" style="margin:0">
            <button class="btn ${memCfg.enabled ? "" : "primary"}" id="btn-mem-toggle-enabled">${memCfg.enabled ? "暂停 Playbook" : "启用 Playbook"}</button>
            <button class="btn" id="btn-mem-toggle-extract">${memCfg.auto_extract ? "关闭自动提炼" : "开启自动提炼"}</button>
          </div>
        </div>
        <div class="muted" style="font-size:12px;margin-bottom:10px">
          工作机制：对话首轮将下方“已启用”规则固化进系统提示并锁定版本（重启不丢失），多轮对话期间即使新增/审核规则也<strong>绝不破坏</strong>当前会话 100K+ KV 前缀缓存，下一场新对话自动生效。从对话自动提炼的建议默认进入“待审核”，点一次“批准启用”即永久生效。
        </div>
        ${playbookModeWarning}
        <form id="form-mem-add" class="form-grid" style="margin-bottom:12px">
          <div class="field"><label>类型</label>
            <select name="category">
              <option value="preference" ${state.draftMemory.category === "preference" ? "selected" : ""}>编码偏好 (preference)</option>
              <option value="codebase" ${state.draftMemory.category === "codebase" ? "selected" : ""}>仓库约定 (codebase)</option>
              <option value="workflow" ${state.draftMemory.category === "workflow" ? "selected" : ""}>工作流规范 (workflow)</option>
              <option value="tool_pattern" ${state.draftMemory.category === "tool_pattern" ? "selected" : ""}>工具用法 (tool_pattern)</option>
              <option value="pitfall" ${state.draftMemory.category === "pitfall" ? "selected" : ""}>避坑经验 (pitfall)</option>
            </select>
          </div>
          <div class="field"><label>规则标题</label><input name="title" placeholder="例如：默认使用中文回复、禁止强制 git push" value="${esc(state.draftMemory.title)}" required></div>
          <div class="field span-2"><label>具体规则内容（自动过滤密钥）</label><input name="content" placeholder="例如：所有代码修改后必须运行 pytest，严禁未经批准重启线上服务" value="${esc(state.draftMemory.content)}" required></div>
          <div class="field" style="align-self:end"><button class="btn primary" type="submit">+ 新增专业规则</button></div>
        </form>
        <div class="table-wrap">
          <table>
            <thead><tr><th>状态</th><th>分类</th><th>规则内容</th><th>命中次数</th><th>操作</th></tr></thead>
            <tbody>${memRows || '<tr><td colspan="5" class="muted">暂无专业规则。你可以在上方手动添加，或在对话中说“记住：以后都用 pytest 验证”，系统会自动提炼到此处供你一键审核。</td></tr>'}</tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Multi-Tenant API Token Isolation (${tenants.length} tenants)</h2>
          <span class="pill accent">Shared Frozen Base + Private LoRA Bank (8-25 MB/tenant)</span>
        </div>
        <form id="form-tenant-add" class="form-grid" style="margin-bottom:12px">
          <div class="field"><label>Tenant ID</label><input name="tenant_id" placeholder="zhangsan" value="${esc(state.draftTenant.tenant_id)}" required></div>
          <div class="field"><label>Display Name</label><input name="label" placeholder="Zhang San" value="${esc(state.draftTenant.label)}" required></div>
          <div class="field span-2">
            <label>API Bearer Token (server stores SHA256 only — copy after generating)</label>
            <div class="input-group">
              <input class="mono" type="text" id="input-tenant-token" name="raw_token" placeholder="sk-mirage-..." value="${esc(state.draftTenant.raw_token)}" autocomplete="off" required>
              <button class="btn" type="button" id="btn-gen-token">Generate</button>
              <button class="btn" type="button" id="btn-copy-token">Copy</button>
            </div>
          </div>
          <div class="field"><label>Learning Mode</label>
            <select name="learning_mode">
              <option value="isolated" ${state.draftTenant.learning_mode === "isolated" ? "selected" : ""}>isolated (private LoRA &amp; Playbook)</option>
              <option value="off" ${state.draftTenant.learning_mode === "off" ? "selected" : ""}>off (no capture / no injection)</option>
              <option value="shared" ${state.draftTenant.learning_mode === "shared" ? "selected" : ""}>shared (global pool)</option>
            </select>
          </div>
          <div class="field" style="align-self:end"><button class="btn primary" type="submit">Register Tenant</button></div>
        </form>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Tenant</th><th>Label</th><th>Token SHA</th><th>Mode</th><th>Active LoRA Adapters</th><th>Actions</th></tr></thead>
            <tbody>${tenantRows || '<tr><td colspan="6" class="muted">No tenants registered yet (all unmapped traffic uses shared base)</td></tr>'}</tbody>
          </table>
        </div>
      </div>

      ${rtAdapterCardHtml}
      ${routerCardHtml}
      ${rsiCardHtml}

      <div class="card">
        <div class="card-head">
          <h2>全局闲时无损提速进化策略（Global Drafter Policy · ${esc(activeFamily)}）</h2>
          <div class="chip-row">
            <button class="btn" id="btn-evo-tick">Run Scheduler Tick</button>
            <button class="btn primary" id="btn-evo-trigger">Trigger Full Cycle (${esc(activeTenant)})</button>
          </div>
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
        <div class="table-wrap">
          <table>
            <thead><tr><th>Run ID</th><th>Tenant / Scope</th><th>Recipe</th><th>State</th><th>Trigger</th><th>Data</th><th>Action</th></tr></thead>
            <tbody>${runRows || '<tr><td colspan="7" class="muted">No evolution runs yet</td></tr>'}</tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <div class="card-head"><h2>24h Canary Watchdogs</h2></div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Watchdog</th><th>Tenant</th><th>Recipe</th><th>State</th><th>Active -> Rollback</th><th>Soak Stats</th><th>Action</th></tr></thead>
            <tbody>${wdRows || '<tr><td colspan="7" class="muted">No watchdogs recorded</td></tr>'}</tbody>
          </table>
        </div>
      </div>`;
    bindEvolutionActions();
  }

  function renderOps() {
    const leases = state.leases || { active: null, desired_serving: null, history: [] };
    const de = (state.overview && state.overview.disk_endurance) || null;
    const diskCard = de ? `
      <div class="card">
        <div class="card-head">
          <h2>NVMe Endurance &amp; Disk Write Level</h2>
          <span class="pill ok">level: ${esc(de.level)} (${esc((de.config || {}).est_mb_per_day || "")})</span>
        </div>
        <div class="muted" style="margin-bottom:10px">${esc((de.config || {}).desc || "")}</div>
        <div class="kpi-row" style="margin-bottom:12px">
          <div class="kpi"><div class="label">Process SSD Writes</div><div class="val">${de.process_write_mb != null ? fmtNum(de.process_write_mb, 2) + " MB" : "—"}</div><div class="sub">since miraged start</div></div>
          <div class="kpi"><div class="label">DB + WAL Size</div><div class="val">${fmtNum(de.db_mb, 2)} + ${fmtNum(de.wal_mb, 2)} MB</div><div class="sub">SQLite WAL (temp in RAM)</div></div>
          <div class="kpi"><div class="label">RAM Ring Buffer</div><div class="val">${esc(de.ram_points_buffered || 0)} pts</div><div class="sub">${esc(de.ram_series_count || 0)} series (0 SSD I/O)</div></div>
          <div class="kpi"><div class="label">Batched Flushes</div><div class="val">${esc((de.stats && de.stats.flushes) || 0)}</div><div class="sub">t1: ${esc((de.stats && de.stats.rows_t1) || 0)} · t2: ${esc((de.stats && de.stats.rows_t2) || 0)}</div></div>
        </div>
        <div class="chip-row">
          ${["ram_only", "minimal", "low", "standard"].map((lvl) => {
            const info = (de.levels && de.levels[lvl]) || {};
            return `<button class="btn ${de.level === lvl ? "primary" : ""}" data-disk-level="${esc(lvl)}" title="${esc(info.desc || "")}">${esc(info.label || lvl)}</button>`;
          }).join("")}
        </div>
      </div>` : "";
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
      ${diskCard}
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
        <div class="table-wrap">
          <table>
            <thead><tr><th>Lease ID</th><th>Kind</th><th>Owner</th><th>State</th><th>T_CEIL</th><th>Action / Ended</th></tr></thead>
            <tbody>${lRows || '<tr><td colspan="6" class="muted">No leases recorded</td></tr>'}</tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <div class="card-head"><h2>Audit Ledger</h2></div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Time</th><th>Actor</th><th>Action</th><th>Resource</th><th>Outcome</th></tr></thead>
            <tbody>${aRows || '<tr><td colspan="5" class="muted">No audit entries</td></tr>'}</tbody>
          </table>
        </div>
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
    document.querySelectorAll("#view-overview [data-activate]").forEach((btn) => {
      btn.onclick = () => activateRecipe(btn.dataset.activate);
    });
    const mapBtn = $("#btn-open-alias-map");
    if (mapBtn) mapBtn.onclick = () => switchView("models");
    const evoWarBtn = $("#btn-open-evo-warroom");
    if (evoWarBtn) evoWarBtn.onclick = () => switchView("evolution");
    const kvRestartBtn = $("#btn-kv-maint-restart");
    if (kvRestartBtn) {
      kvRestartBtn.onclick = async () => {
        if (!confirm("确认执行一键维护重启？\n\n系统会自动等待热 KV 缓存写入磁盘 → 平滑重启服务（约 45 秒）→ 重启后自动恢复历史上下文（免重新 Prefill）→ 自动清理废弃缓存。")) return;
        try {
          const res = await apiWrite("POST", "/api/kv-cache/maintenance-restart", { actor: "studio", auto_cleanup: true });
          toast(`已提交维护重启任务 ${res.job.job_id}（完成后自动恢复上下文）`);
          state.selectedJobId = res.job.job_id;
          await refreshAll({ forceRender: true });
        } catch (err) {
          if (String(err.message).includes("in flight")) {
            if (confirm(`${err.message}\n\n当前有请求正在运行中，是否强制中断并维护重启？`)) {
              try {
                const res = await apiWrite("POST", "/api/kv-cache/maintenance-restart", { actor: "studio", auto_cleanup: true, force: true });
                toast(`已强制提交维护重启任务 ${res.job.job_id}`);
                state.selectedJobId = res.job.job_id;
                await refreshAll({ forceRender: true });
              } catch (e2) { toast(`维护重启失败: ${e2.message}`); }
            }
          } else {
            toast(`维护重启失败: ${err.message}`);
          }
        }
      };
    }
    const kvCleanupBtn = $("#btn-kv-cleanup");
    if (kvCleanupBtn) {
      kvCleanupBtn.onclick = async () => {
        const kv = (state.overview && state.overview.kv_cache) || {};
        if (!confirm(`确认清理 4 台主机上共 ${fmtDisk(kv.stale_disk_gib_cluster || 0)} 的历史废弃 KV 缓存？\n\n当前正在使用的 KV 缓存会被严格锁定保护，不会中断线上服务。`)) return;
        kvCleanupBtn.disabled = true;
        try {
          const res = await apiWrite("POST", "/api/kv-cache/cleanup", { actor: "studio" });
          toast(`清理完成：删除 ${res.removed_bindings.length} 个废弃目录，共释放 ${fmtDisk(res.freed_gib || 0)}`);
          await refreshAll({ forceRender: true });
        } catch (e) {
          toast(`清理失败: ${e.message}`);
        } finally {
          kvCleanupBtn.disabled = false;
        }
      };
    }
    const kvRefreshBtn = $("#btn-kv-refresh");
    if (kvRefreshBtn) {
      kvRefreshBtn.onclick = async () => {
        try {
          const res = await apiGet("/api/kv-cache?refresh=1");
          if (state.overview) state.overview.kv_cache = res.kv_cache;
          renderOverview();
          toast("已刷新 KV 缓存状态");
        } catch (e) { toast(`刷新失败: ${e.message}`); }
      };
    }
    document.querySelectorAll("[data-range]").forEach((btn) => {
      btn.onclick = () => {
        state.rangeHours = Number(btn.dataset.range);
        renderOverview();
      };
    });
  }

  function bindModelsActions() {
    document.querySelectorAll("[data-models-tab]").forEach((btn) => {
      btn.onclick = () => {
        state.modelsTab = btn.dataset.modelsTab;
        renderModels();
      };
    });
    const search = $("#input-model-search");
    if (search) {
      search.oninput = () => {
        state.modelSearch = search.value;
        renderModels();
        const next = $("#input-model-search");
        if (next) {
          next.focus();
          next.setSelectionRange(next.value.length, next.value.length);
        }
      };
    }
    document.querySelectorAll("[data-toggle-model]").forEach((btn) => {
      btn.onclick = () => {
        const rid = btn.dataset.toggleModel;
        state.expandedModelId = state.expandedModelId === rid ? null : rid;
        renderModels();
      };
    });
    document.querySelectorAll("#view-models [data-activate]").forEach((btn) => {
      btn.onclick = () => activateRecipe(btn.dataset.activate);
    });
    document.querySelectorAll("[data-copy-alias]").forEach((btn) => {
      btn.onclick = async () => {
        const ok = await copyText(btn.dataset.copyAlias);
        toast(ok ? `Copied alias: ${btn.dataset.copyAlias}` : "Copy failed");
      };
    });
    document.querySelectorAll("[data-alias-select]").forEach((sel) => {
      sel.onchange = () => {
        state.dirtyAliases[sel.dataset.aliasSelect] = sel.value;
      };
    });
    document.querySelectorAll("[data-alias-save]").forEach((btn) => {
      btn.onclick = async () => {
        const alias = btn.dataset.aliasSave;
        const sel = document.querySelector(`[data-alias-select="${CSS.escape(alias)}"]`);
        if (!sel) return;
        try {
          await apiWrite("PUT", `/api/aliases/${encodeURIComponent(alias)}`, { recipe_id: sel.value, actor: "studio", activate: false });
          delete state.dirtyAliases[alias];
          toast(`Mapped ${alias} → ${sel.value}`);
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`Alias save failed: ${e.message}`); }
      };
    });
    document.querySelectorAll("[data-alias-activate]").forEach((btn) => {
      btn.onclick = async () => {
        const alias = btn.dataset.aliasActivate;
        const sel = document.querySelector(`[data-alias-select="${CSS.escape(alias)}"]`);
        if (!sel) return;
        try {
          const res = await apiWrite("PUT", `/api/aliases/${encodeURIComponent(alias)}`, { recipe_id: sel.value, actor: "studio", activate: true });
          delete state.dirtyAliases[alias];
          toast(res.job ? `Mapped ${alias} → ${sel.value} & queued switch (${res.job.job_id})` : `Mapped ${alias} → ${sel.value} (already active)`);
          await refreshAll({ forceRender: true });
        } catch (e) {
          if (String(e.message).includes("in flight")) {
            if (confirm(`${e.message}\nForce switch anyway?`)) {
              const res = await apiWrite("PUT", `/api/aliases/${encodeURIComponent(alias)}`, { recipe_id: sel.value, actor: "studio", activate: true, force: true });
              delete state.dirtyAliases[alias];
              toast(res.job ? `Mapped ${alias} → ${sel.value} & forced switch (${res.job.job_id})` : `Mapped ${alias} → ${sel.value}`);
              await refreshAll({ forceRender: true });
            }
          } else {
            toast(`Map & activate failed: ${e.message}`);
          }
        }
      };
    });
    document.querySelectorAll("[data-alias-del]").forEach((btn) => {
      btn.onclick = async () => {
        const alias = btn.dataset.aliasDel;
        if (!confirm(`Delete model alias "${alias}"?`)) return;
        try {
          await apiWrite("DELETE", `/api/aliases/${encodeURIComponent(alias)}`, { actor: "studio" });
          delete state.dirtyAliases[alias];
          toast(`Deleted alias ${alias}`);
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`Delete failed: ${e.message}`); }
      };
    });
    const addAliasForm = $("#form-add-alias");
    if (addAliasForm) {
      addAliasForm.onsubmit = async (ev) => {
        ev.preventDefault();
        const fd = new FormData(addAliasForm);
        try {
          const aliasVal = String(fd.get("alias") || "").trim();
          await apiWrite("POST", "/api/aliases", {
            alias: aliasVal,
            recipe_id: String(fd.get("recipe_id") || "").trim(),
            description: String(fd.get("description") || "").trim(),
            actor: "studio",
          });
          delete state.dirtyAliases[aliasVal];
          toast(`Saved alias ${aliasVal} → ${fd.get("recipe_id")}`);
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`Alias failed: ${e.message}`); }
      };
    }
    document.querySelectorAll("[data-verify-art]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          await apiWrite("POST", `/api/artifacts/${encodeURIComponent(btn.dataset.verifyArt)}/verify`, { observed_sha256: btn.dataset.sha });
          toast(`Verified ${btn.dataset.verifyArt}`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    });
    const exlLocal = $("#form-exl3-local");
    if (exlLocal) {
      exlLocal.onsubmit = async (ev) => {
        ev.preventDefault();
        const fd = new FormData(exlLocal);
        try {
          const r = await apiWrite("POST", "/api/exl3/inspect", { checkpoint_dir: fd.get("checkpoint_dir") });
          state.exl3InspectResult = r.inspection;
          renderModels();
        } catch (e) { toast(e.message); }
      };
      const packBtn = $("#btn-exl3-pack");
      if (packBtn) {
        packBtn.onclick = async () => {
          const dir = exlLocal.querySelector("input[name='checkpoint_dir']").value.trim();
          if (!dir) { toast("Enter checkpoint directory first"); return; }
          try {
            const r = await apiWrite("POST", "/api/exl3/pack", { checkpoint_dir: dir, actor: "studio" });
            toast(`EXL3 TP4 pack job queued: ${r.job.job_id}`);
            await refreshAll();
          } catch (e) { toast(e.message); }
        };
      }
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
            local_path: fd.get("local_path") || null,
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

  function generateBearerToken() {
    const bytes = new Uint8Array(24);
    if (window.crypto && window.crypto.getRandomValues) {
      window.crypto.getRandomValues(bytes);
    } else {
      for (let i = 0; i < bytes.length; i++) bytes[i] = Math.floor(Math.random() * 256);
    }
    const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    return `sk-mirage-${hex}`;
  }

  async function copyText(text) {
    if (!text) return false;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch (_) {}
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (_) {}
    document.body.removeChild(ta);
    return ok;
  }

  function bindEvolutionActions() {
    const evo = state.evolution || {};
    const activeFamily = evo.model_family || evo.active_model_family || "ergo";
    const activeTenant = evo.tenant_id || "shared";
    const memCfg = (evo.memories && evo.memories.config) || {};

    const famSel = $("#sel-evo-family");
    if (famSel) {
      famSel.onchange = async () => {
        state.evoFamily = famSel.value;
        await refreshAll({ forceRender: true });
      };
    }
    const tenSel = $("#sel-evo-tenant");
    if (tenSel) {
      tenSel.onchange = async () => {
        state.evoTenant = tenSel.value;
        await refreshAll({ forceRender: true });
      };
    }
    const btnMemEn = $("#btn-mem-toggle-enabled");
    if (btnMemEn) {
      btnMemEn.onclick = async () => {
        try {
          await apiWrite("PUT", "/api/memories/config", { tenant_id: activeTenant, enabled: !memCfg.enabled, actor: "studio" });
          toast(!memCfg.enabled ? "已开启专业 Playbook 注入" : "已暂停专业 Playbook 注入");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(e.message); }
      };
    }
    const btnMemEx = $("#btn-mem-toggle-extract");
    if (btnMemEx) {
      btnMemEx.onclick = async () => {
        try {
          await apiWrite("PUT", "/api/memories/config", { tenant_id: activeTenant, auto_extract: !memCfg.auto_extract, actor: "studio" });
          toast(!memCfg.auto_extract ? "已开启自动提炼建议" : "已关闭自动提炼建议");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(e.message); }
      };
    }
    const mform = $("#form-mem-add");
    if (mform) {
      const syncMemDraft = () => {
        state.draftMemory = {
          category: mform.querySelector("[name='category']").value,
          title: mform.querySelector("[name='title']").value,
          content: mform.querySelector("[name='content']").value,
        };
      };
      mform.querySelectorAll("input, select").forEach((el) => {
        el.oninput = syncMemDraft;
        el.onchange = syncMemDraft;
      });
      mform.onsubmit = async (ev) => {
        ev.preventDefault();
        const fd = new FormData(mform);
        try {
          await apiWrite("POST", "/api/memories", {
            tenant_id: activeTenant,
            category: fd.get("category"),
            title: fd.get("title"),
            content: fd.get("content"),
            status: "active",
            actor: "studio",
          });
          state.draftMemory = { category: "preference", title: "", content: "" };
          toast("已添加专业规则（新会话自动生效，不影响当前 KV 缓存）");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(e.message); }
      };
    }
    document.querySelectorAll("[data-mem-status]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          await apiWrite("PUT", `/api/memories/${encodeURIComponent(btn.dataset.memStatus)}`, {
            status: btn.dataset.nextStatus,
            actor: "studio",
          });
          toast(btn.dataset.nextStatus === "active" ? "已批准规则并启用" : "已暂停该规则");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(e.message); }
      };
    });
    document.querySelectorAll("[data-mem-del]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          await apiWrite("DELETE", `/api/memories/${encodeURIComponent(btn.dataset.memDel)}`, { actor: "studio" });
          toast("已删除规则");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(e.message); }
      };
    });
    document.querySelectorAll("[data-rt-unload]").forEach((btn) => {
      btn.onclick = async () => {
        const tid = btn.dataset.rtUnload;
        if (!confirm(`确认将租户 ${tid} 的 DSpark 适配器瞬间回滚至冻结原始基座？`)) return;
        btn.disabled = true;
        try {
          await apiWrite("POST", "/api/evolution/runtime-adapters/unload", { tenant_id: tid, actor: "studio" });
          toast(`已将租户 ${tid} 的 DSpark 适配器瞬间回滚至原始基座`);
          await refreshAll({ forceRender: true });
        } catch (e) {
          toast(e.message);
          btn.disabled = false;
        }
      };
    });
    const planRouterBtn = $("#btn-router-plan");
    if (planRouterBtn) {
      planRouterBtn.onclick = async () => {
        planRouterBtn.disabled = true;
        try {
          const res = await apiGet(`/api/router-stats/plan?model_family=${encodeURIComponent(activeFamily)}`);
          const pl = res.plan || {};
          const hist = (pl.expert_bits && pl.expert_bits.bitwidth_histogram) || {};
          const ml = pl.memory_ledger || {};
          toast(`S3.2 方案就绪：分布 4b:${hist["4"] || 0} / 3b:${hist["3"] || 0} / 2b:${hist["2"] || 0}，预计省 ${fmtNum(ml.est_saved_gib_per_rank || 0, 1)} GiB/卡（${pl.ready_for_repack ? "已收敛" : "冷启动采集中"}）`);
        } catch (e) {
          toast(e.message);
        } finally {
          planRouterBtn.disabled = false;
        }
      };
    }
    const pruneRsiBtn = $("#btn-rsi-prune");
    if (pruneRsiBtn) {
      pruneRsiBtn.onclick = async () => {
        const effScope = (selectedTenantObj && selectedTenantObj.learning_mode === "shared") ? "shared（全局共享池）" : activeTenant;
        if (!confirm(`确认停用 ${effScope} 超过 30 天零命中的过期规则？（可随时重新启用）`)) return;
        pruneRsiBtn.disabled = true;
        try {
          const res = await apiWrite("POST", "/api/evolution/rsi/prune-stale", { tenant_id: activeTenant, min_age_days: 30, actor: "studio" });
          const pr = res.pruned || {};
          toast(`已停用 ${pr.disabled_count || 0} 条过期零命中规则`);
          await refreshAll({ forceRender: true });
        } catch (e) {
          toast(e.message);
        } finally {
          pruneRsiBtn.disabled = false;
        }
      };
    }
    const pollRouterBtn = $("#btn-router-poll");
    if (pollRouterBtn) {
      pollRouterBtn.onclick = async () => {
        pollRouterBtn.disabled = true;
        try {
          const res = await apiWrite("POST", "/api/router-stats/poll", {});
          const st = res.poll || {};
          toast(st.supported ? `热专家遥测采集完成（增量命中 ${st.delta_hits || 0}）` : `引擎暂未返回热专家遥测（${st.error || "非 Ergo 引擎"}）`);
          await refreshAll({ forceRender: true });
        } catch (e) {
          toast(e.message);
        } finally {
          pollRouterBtn.disabled = false;
        }
      };
    }
    const runRsiBtn = $("#btn-run-rsi");
    if (runRsiBtn) {
      runRsiBtn.onclick = async () => {
        runRsiBtn.disabled = true;
        try {
          const res = await apiWrite("POST", "/api/evolution/rsi/run", { tenant_id: activeTenant, actor: "studio" });
          const r = res.rsi || {};
          toast(`轨迹 RSI 复盘完成：分析 ${r.trajectories_total || 0} 条轨迹，新增 ${r.proposals_created || 0} 条门禁通过规则`);
          await refreshAll({ forceRender: true });
        } catch (e) {
          toast(e.message);
        } finally {
          runRsiBtn.disabled = false;
        }
      };
    }
    document.querySelectorAll("[data-tenant-select]").forEach((btn) => {
      btn.onclick = async () => {
        state.evoTenant = btn.dataset.tenantSelect;
        await refreshAll({ forceRender: true });
      };
    });

    const tform = $("#form-tenant-add");
    if (tform) {
      const syncDraft = () => {
        state.draftTenant = {
          tenant_id: tform.querySelector("[name='tenant_id']").value,
          label: tform.querySelector("[name='label']").value,
          raw_token: tform.querySelector("[name='raw_token']").value,
          learning_mode: tform.querySelector("[name='learning_mode']").value,
        };
      };
      tform.querySelectorAll("input, select").forEach((el) => {
        el.oninput = syncDraft;
        el.onchange = syncDraft;
      });
      const genBtn = $("#btn-gen-token");
      if (genBtn) {
        genBtn.onclick = async () => {
          const tok = generateBearerToken();
          const inp = $("#input-tenant-token");
          if (inp) inp.value = tok;
          syncDraft();
          const copied = await copyText(tok);
          toast(copied ? "Generated token & copied to clipboard (save it now — only SHA256 is stored)" : "Generated token — click Copy before registering");
        };
      }
      const copyBtn = $("#btn-copy-token");
      if (copyBtn) {
        copyBtn.onclick = async () => {
          const inp = $("#input-tenant-token");
          const val = inp ? inp.value.trim() : "";
          if (!val) { toast("Generate or enter a token first"); return; }
          const ok = await copyText(val);
          toast(ok ? "Copied Bearer token to clipboard" : "Copy failed — select and copy manually");
        };
      }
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
          state.draftTenant = { tenant_id: "", label: "", raw_token: "", learning_mode: "isolated" };
          toast(`Registered tenant ${fd.get("tenant_id")} (only SHA256 saved)`);
          await refreshAll({ forceRender: true });
        } catch (e) { toast(e.message); }
      };
    }
    document.querySelectorAll("[data-tenant-cycle]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          const tid = btn.dataset.tenantCycle;
          const r = await apiWrite("POST", "/api/evolution/cycle", { force: true, tenant_id: tid, model_family: activeFamily });
          toast(`Started isolated cycle ${r.run.run_id} for ${tid} (${activeFamily})`);
          await refreshAll({ forceRender: true });
        } catch (e) { toast(e.message); }
      };
    });
    document.querySelectorAll("[data-tenant-mode]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          await apiWrite("PUT", `/api/tenants/${encodeURIComponent(btn.dataset.tenantMode)}`, { learning_mode: btn.dataset.nextMode });
          toast(`Tenant ${btn.dataset.tenantMode} -> ${btn.dataset.nextMode}`);
          await refreshAll({ forceRender: true });
        } catch (e) { toast(e.message); }
      };
    });
    document.querySelectorAll("[data-tenant-usage]").forEach((btn) => {
      btn.onclick = async () => {
        state.usageTenant = btn.dataset.tenantUsage;
        state.expandedUsageTenant = btn.dataset.tenantUsage;
        await loadUsage();
        switchView("usage");
      };
    });
    const form = $("#form-evo-policy");
    if (form) {
      form.querySelectorAll("input, select").forEach((el) => {
        el.oninput = () => { state.dirtyEvoPolicy = true; };
        el.onchange = () => { state.dirtyEvoPolicy = true; };
      });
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
          state.dirtyEvoPolicy = false;
          toast("Evolution policy saved");
          await refreshAll({ forceRender: true });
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
          const r = await apiWrite("POST", "/api/evolution/cycle", { force: true, tenant_id: activeTenant, model_family: activeFamily });
          toast(`Started full evolution cycle ${r.run.run_id} (${activeTenant} · ${activeFamily})`);
          await refreshAll({ forceRender: true });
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
    document.querySelectorAll("[data-disk-level]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          const r = await apiWrite("PUT", "/api/settings/disk", { level: btn.dataset.diskLevel, actor: "studio" });
          toast(`Disk write level set to ${r.disk_endurance.level}`);
          await refreshAll();
        } catch (e) { toast(e.message); }
      };
    });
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

  async function loadUsage() {
    try {
      const qs = new URLSearchParams({ hours: String(state.usageHours), limit: "50" });
      if (state.usageTenant) qs.set("tenant_id", state.usageTenant);
      if (state.usageRecipe) qs.set("recipe_id", state.usageRecipe);
      state.usage = await apiGet(`/api/usage?${qs.toString()}`);
    } catch (_) {}
  }

  function switchView(viewName) {
    destroyCharts();
    state.dirtyPricing = false;
    state.dirtyAliases = {};
    state.dirtyEvoPolicy = false;
    document.querySelectorAll("#nav-tabs .tab").forEach((b) => b.classList.toggle("active", b.dataset.view === viewName));
    document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${viewName}`));
    state.view = viewName;
    renderActiveView();
  }

  function renderActiveView() {
    renderHeader();
    if (state.view === "overview") renderOverview();
    else if (state.view === "models") renderModels();
    else if (state.view === "usage") renderUsage();
    else if (state.view === "jobs") renderJobs();
    else if (state.view === "evolution") renderEvolution();
    else if (state.view === "ops") renderOps();
  }

  async function refreshAll(opts = {}) {
    const forceRender = Boolean(opts && opts.forceRender);
    try {
      const uqs = new URLSearchParams({ hours: String(state.usageHours), limit: "50" });
      if (state.usageTenant) uqs.set("tenant_id", state.usageTenant);
      if (state.usageRecipe) uqs.set("recipe_id", state.usageRecipe);
      const eqs = new URLSearchParams();
      if (state.evoFamily) eqs.set("model_family", state.evoFamily);
      if (state.evoTenant) eqs.set("tenant_id", state.evoTenant);
      const evoUrl = eqs.toString() ? `/api/evolution?${eqs.toString()}` : "/api/evolution";
      const [ov, arts, jobs, gates, evo, leases, audit, usage] = await Promise.all([
        apiGet("/api/overview"),
        apiGet("/api/artifacts"),
        apiGet("/api/jobs?limit=50"),
        apiGet("/api/gates?limit=50"),
        apiGet(evoUrl),
        apiGet("/api/leases?limit=30"),
        apiGet("/api/audit?limit=60"),
        apiGet(`/api/usage?${uqs.toString()}`),
      ]);
      state.overview = ov;
      state.artifacts = arts.artifacts || [];
      state.jobs = jobs.jobs || [];
      state.gates = gates.gates || [];
      state.evolution = evo;
      state.leases = leases;
      state.audit = audit.audit || [];
      state.usage = usage;
      if (state.selectedJobId) await loadJobLog();
      renderHeader();
      const hasDirtyView = (
        isUserEditingActiveView() ||
        (state.view === "usage" && state.dirtyPricing) ||
        (state.view === "models" && Object.keys(state.dirtyAliases).length > 0) ||
        (state.view === "evolution" && state.dirtyEvoPolicy)
      );
      if (forceRender || !hasDirtyView) {
        renderActiveView();
      }
    } catch (_) {}
  }

  function connectSSE() {
    const dot = $("#sse-dot");
    const es = new EventSource("/api/events");
    es.onopen = () => { dot.className = "dot ok"; };
    es.onerror = () => { dot.className = "dot err"; };
    const onChange = () => refreshAll();
    [
      "lease.acquired", "lease.released", "lease.changed", "lease.preempting",
      "job.queued", "job.started", "job.finished",
      "gate.recorded", "gate.approved",
      "recipe.updated", "cluster.active_changed", "kv_cache.updated",
      "alias.updated", "alias.deleted", "pricing.updated",
      "tenant.updated", "tenant.adapter_changed",
      "evolution.promoted", "evolution.rolled_back", "evolution.memory_updated", "evolution.adapter_synced",
    ].forEach((t) => es.addEventListener(t, onChange));
  }

  document.querySelectorAll("#nav-tabs .tab").forEach((btn) => {
    btn.onclick = () => switchView(btn.dataset.view);
  });

  refreshAll();
  connectSSE();
  setInterval(refreshAll, 10000);
})();
