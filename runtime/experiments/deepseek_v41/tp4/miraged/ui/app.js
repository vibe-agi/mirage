/* Mirage Studio — Unified Control Plane SPA (ES2020 + vendored uPlot) */
(function () {
  "use strict";

  const state = {
    view: "overview",
    overview: null,
    artifacts: null,
    jobs: null,
    gates: null,
    evolution: null,
    leases: null,
    audit: null,
    tenants: null,
    usage: null,

    // Overview
    rangeHours: 1,
    showAllCharts: false,
    switchInFlight: false,

    // Models
    modelsTab: "installed",
    modelSearch: "",
    expandedModelId: null,
    exl3InspectResult: null,
    exl3EstResult: null,
    dirtyAliases: {},

    // Usage & Keys
    usageTab: "analytics",
    usageHours: 24,
    usageTenant: "",
    usageRecipe: "",
    expandedUsageTenant: null,
    draftTenant: { tenant_id: "", label: "", raw_token: "", learning_mode: "isolated" },
    dirtyPricing: false,

    // Jobs
    jobsFilter: "all",
    selectedJobId: null,
    jobLogText: "",

    // Evolution
    evoTab: "playbook",
    evoFamily: "",
    evoTenant: "",
    draftMemory: { category: "preference", title: "", content: "" },
    routerPlan: null,
    dirtyEvoPolicy: false,

    // UI state
    openDetails: new Set(),
    charts: {},
  };

  const DISK_LEVELS = {
    ram_only: { label: "仅内存", desc: "监控数据全驻内存，几乎零磁盘写入" },
    minimal: { label: "极简", desc: "每 30 分钟仅落盘 5 分钟聚合数据" },
    low: { label: "低写 (推荐)", desc: "每 10 分钟批量落盘聚合数据，兼顾寿命与历史" },
    standard: { label: "标准", desc: "每 60 秒批量落盘原始样本与聚合数据" },
  };

  const HEALTH_LABELS = {
    ok: "健康",
    degraded: "降级",
    starting: "启动中",
    down: "离线",
    stopped: "已停止",
    unknown: "未知",
  };

  const JOB_STATE_LABELS = {
    queued: "排队中",
    waiting_lease: "等待租约",
    running: "执行中",
    succeeded: "已完成",
    failed: "失败",
    cancelled: "已取消",
    preempted: "已抢占",
  };

  const LEASE_STATE_LABELS = {
    active: "持有中",
    preempting: "抢占中",
    released: "已释放",
    expired: "已过期",
    preempted: "已抢占",
  };

  const EVO_STATE_LABELS = {
    pending: "等待中",
    running: "训练中",
    evaluating: "评估中",
    awaiting_approval: "待批准",
    promoted: "已发布",
    rejected: "未通过",
    failed: "失败",
    preempted: "已暂停",
  };

  const WD_STATE_LABELS = {
    soaking: "灰度观察中",
    passed: "已通过",
    rolled_back: "已回滚",
    aborted: "已中止",
  };

  const ACCEPT_LABELS = {
    verified: "已校验",
    unverified: "未校验",
    invalidated: "已失效",
  };

  const MEM_CAT_LABELS = {
    preference: "编码偏好",
    codebase: "仓库约定",
    workflow: "工作流",
    tool_pattern: "工具用法",
    pitfall: "避坑经验",
  };

  const LEARN_MODE_LABELS = {
    isolated: "独立隔离",
    shared: "共享池",
    off: "已关闭",
  };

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
  const fmtCtx = (n) => {
    if (!n) return "—";
    if (n >= 1048576) return Math.round(n / 1048576) + "M";
    if (n >= 1024) return Math.round(n / 1024) + "K";
    return String(n);
  };
  const isInstalledRecipe = (r) => r && r.status !== "archived" && r.status !== "draft";

  function labelOf(map, key, fallback = "—") {
    if (key == null || key === "") return fallback;
    return map[String(key).toLowerCase()] || String(key);
  }

  function pillClass(status) {
    const s = String(status || "").toLowerCase();
    if (["ok", "active", "verified", "succeeded", "keep", "pass", "passed", "promoted"].includes(s)) return "ok";
    if (["queued", "waiting_lease", "running", "starting", "soaking", "preempting", "awaiting_approval", "staging", "evaluating", "degraded"].includes(s)) return "warn";
    if (["failed", "fail", "invalidated", "rolled_back", "aborted", "crit", "expired", "preempted", "rejected", "down", "error"].includes(s)) return "err";
    return "";
  }

  function destroyCharts(prefix = "") {
    for (const key of Object.keys(state.charts)) {
      if (prefix && !key.startsWith(prefix)) continue;
      try { state.charts[key].destroy(); } catch (_) {}
      delete state.charts[key];
    }
  }

  function resizeCharts() {
    for (const [sel, chart] of Object.entries(state.charts)) {
      const el = $(sel);
      if (!el || !el.clientWidth) continue;
      try {
        const h = chart.height || 190;
        chart.setSize({ width: Math.max(260, el.clientWidth - 4), height: h });
      } catch (_) {}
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

  function toast(msg, level = "info") {
    const el = $("#toast");
    if (!el) return;
    el.textContent = msg;
    el.className = `toast ${level === "info" ? "" : level}`.trim();
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.add("hidden"), level === "err" ? 5500 : 4000);
  }

  async function withBusy(btn, busyLabel, fn) {
    if (btn && btn.dataset.busy === "1") return;
    const prevHtml = btn ? btn.innerHTML : "";
    const prevDisabled = btn ? btn.disabled : false;
    const prevMinWidth = btn ? btn.style.minWidth : "";
    if (btn) {
      btn.dataset.busy = "1";
      btn.disabled = true;
      if (busyLabel) {
        const w = btn.getBoundingClientRect().width;
        if (w > 0) btn.style.minWidth = `${Math.ceil(w)}px`;
        btn.textContent = busyLabel;
      }
    }
    try {
      return await fn();
    } finally {
      if (btn && btn.isConnected) {
        delete btn.dataset.busy;
        btn.disabled = prevDisabled;
        btn.style.minWidth = prevMinWidth;
        if (busyLabel) btn.innerHTML = prevHtml;
      }
    }
  }

  function bindCollapsibles(root) {
    if (!root) return;
    root.querySelectorAll("details.collapsible[id]").forEach((det) => {
      det.addEventListener("toggle", () => {
        if (det.open) state.openDetails.add(det.id);
        else state.openDetails.delete(det.id);
      });
    });
  }

  function openAttr(id) {
    return state.openDetails.has(id) ? "open" : "";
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

  // ==================== Header ====================

  function renderHeader() {
    const ov = state.overview;
    if (!ov) return;
    const cluster = ov.cluster || { name: "Mirage", hosts: [] };
    const h = ov.health || {};
    $("#cluster-name").textContent = `${cluster.name} · ${(cluster.hosts || []).length} 节点`;

    const pa = $("#pill-active");
    if (ov.active_recipe_id) {
      pa.textContent = `运行中: ${ov.active_recipe_id}`;
      pa.className = `pill ${h.status === "ok" ? "ok" : "warn"}`;
    } else {
      pa.textContent = "未启动";
      pa.className = "pill";
    }

    const pl = $("#pill-lease");
    if (ov.lease) {
      pl.textContent = `租约: ${ov.lease.kind} (${labelOf(LEASE_STATE_LABELS, ov.lease.state)})`;
      pl.className = `pill ${ov.lease.state === "preempting" ? "warn" : "accent"}`;
    } else {
      pl.textContent = "";
      pl.className = "pill hidden";
    }

    const pw = $("#pill-wd");
    const wds = (ov.evolution && ov.evolution.active_watchdogs) || [];
    if (wds.length) {
      pw.textContent = `灰度监控: ${wds[0].recipe_id}`;
      pw.className = "pill warn";
    } else {
      pw.textContent = "";
      pw.className = "pill hidden";
    }

    const banner = $("#alert-banner");
    if (ov.alerts && ov.alerts.length) {
      banner.classList.remove("hidden");
      banner.innerHTML = ov.alerts.map((a) => `<span><strong>[${esc(String(a.severity || "warn").toUpperCase())}]</strong> ${esc(a.what)}</span>`).join("");
    } else {
      banner.classList.add("hidden");
      banner.innerHTML = "";
    }
  }

  const CANONICAL_BASE_ALIASES = new Set(["deepseek-v4.1-flash", "ergo", "glm-5.3-flash", "kimi-k3.1-pro"]);

  function pickSingleAliasForRecipe(aliases, recipeId, preferredAlias) {
    if (!recipeId) return null;
    const matches = (aliases || []).filter((al) => al.recipe_id === recipeId).map((al) => al.alias).sort();
    if (!matches.length) return null;
    if (preferredAlias && matches.includes(preferredAlias)) return preferredAlias;
    return matches.find((a) => CANONICAL_BASE_ALIASES.has(a)) || matches[0];
  }

  // ==================== Overview ====================

  function renderOverview() {
    const ov = state.overview;
    if (!ov) return;
    const h = ov.health || {};
    const u24 = ov.usage_24h || {};
    const uAll = ov.usage_all_time || {};
    const kv = ov.kv_cache || {};
    const activeJobs = ov.active_jobs || [];
    const desired = ov.desired_serving ? ov.desired_serving.recipe_id : null;
    const switchJob = activeJobs.find((j) => j.kind === "recipe_switch") || null;
    const kvRestartJob = activeJobs.find((j) => j.kind === "kv_maintenance_restart") || null;
    const transitionJob = switchJob || kvRestartJob;
    const transitionBusy = Boolean(transitionJob);
    const switchingRecipeId = switchJob
      ? (switchJob.recipe_id || (switchJob.payload && switchJob.payload.recipe_id) || null)
      : null;

    const recipeById = new Map((ov.recipes || []).map((r) => [r.recipe_id, r]));
    const baseAliases = (ov.model_aliases || [])
      .filter((al) => {
        const target = recipeById.get(al.recipe_id);
        return target && isInstalledRecipe(target);
      })
      .sort((a, b) => a.alias.localeCompare(b.alias));
    const selectedAlias = pickSingleAliasForRecipe(baseAliases, ov.active_recipe_id, ov.active_alias);
    const switchingAlias = pickSingleAliasForRecipe(
      baseAliases,
      switchingRecipeId,
      switchJob && switchJob.payload ? switchJob.payload.alias : null
    );
    const renderQuickBtn = ({ rid, titleName, subText, target, isActive, isSwitching, isSharedRunning, isAlias }) => {
      const admitted = !(target && target.admission && target.admission.admitted === false);
      const cls = [
        "quick-btn",
        isSwitching ? "is-switching" : isActive ? "is-active" : "",
        !admitted ? "is-blocked" : "",
      ].filter(Boolean).join(" ");
      const disabled = isActive || isSwitching || transitionBusy || !ov.control_enabled || !admitted;
      const tipLines = [titleName !== rid ? `${titleName} → ${rid}` : rid];
      if (target && target.label && target.label !== titleName) tipLines.push(target.label);
      if (isSwitching) tipLines.push("状态: 切换中");
      else if (isActive) tipLines.push("状态: 运行中");
      else if (isSharedRunning) tipLines.push(`状态: 已映射（与 ${selectedAlias || "当前项"} 共用运行中的 ${rid}，点击仅切换选中，不重启服务）`);
      else if (!admitted) tipLines.push("超出单卡内存上限，暂不可切换");
      else if (transitionBusy) tipLines.push("当前有切换或重启任务进行中");
      else if (!ov.control_enabled) tipLines.push("当前为只读模式");
      const dotHtml = isSwitching
        ? `<span class="qb-dot warn" aria-hidden="true"></span>`
        : isActive
          ? `<span class="qb-dot ok" aria-hidden="true"></span>`
          : "";
      const tagHtml = isSwitching
        ? `<span class="qb-tag warn">切换中…</span>`
        : isActive
          ? `<span class="qb-tag ok">运行中</span>`
          : "";
      return `<button class="${cls}" type="button" data-activate="${esc(rid)}" data-alias="${isAlias ? esc(titleName) : ""}" data-label="${esc(titleName)}" title="${tipLines.map(esc).join("&#10;")}" ${isActive && !isSwitching ? 'aria-current="true"' : ""} ${disabled ? "disabled" : ""}><span class="qb-head">${dotHtml}<span class="qb-name">${esc(titleName)}</span>${tagHtml}</span><span class="qb-sub">${esc(subText)}</span></button>`;
    };
    const quickListHtml = baseAliases.length
      ? baseAliases.map((al) => {
          const isSwitching = Boolean(switchingAlias && al.alias === switchingAlias);
          const isActive = Boolean(selectedAlias && al.alias === selectedAlias);
          const isSharedRunning = Boolean(!isActive && !isSwitching && (al.is_active || al.recipe_id === ov.active_recipe_id));
          return renderQuickBtn({
            rid: al.recipe_id,
            titleName: al.alias,
            subText: al.recipe_id,
            target: recipeById.get(al.recipe_id),
            isActive,
            isSwitching,
            isSharedRunning,
            isAlias: true,
          });
        }).join("")
      : (ov.recipes || []).filter(isInstalledRecipe).map((r) => renderQuickBtn({
          rid: r.recipe_id,
          titleName: r.label || r.recipe_id,
          subText: r.recipe_id,
          target: r,
          isActive: r.recipe_id === ov.active_recipe_id,
          isSwitching: Boolean(switchingRecipeId && r.recipe_id === switchingRecipeId),
          isSharedRunning: false,
          isAlias: false,
        })).join("") || `<span class="muted" style="align-self:center;font-size:12px">暂无可用模型</span>`;
    const quickActionsHtml = `
      ${transitionJob ? `<button class="btn btn-sm warn" type="button" id="btn-view-transition-job" data-job-id="${esc(transitionJob.job_id)}">查看进度</button>` : ""}
      <button class="btn btn-sm ghost" type="button" id="btn-open-alias-map">管理映射</button>`;

    const kvStatusPill = kv.enabled
      ? (kv.pending > 0 ? `<span class="pill warn">落盘中 (${esc(kv.pending)})</span>` : `<span class="pill ok">已开启</span>`)
      : `<span class="pill">未开启</span>`;
    const kvInfoText = kv.enabled
      ? `已存 <strong>${esc(kv.entries || 0)} 条</strong> · <strong>${fmtNum(kv.used_gib || 0, 2)} GiB</strong>${kv.adopted > 0 ? ` · 已恢复 ${esc(kv.adopted)} 条` : ""}`
      : (kv.total_disk_gib_cluster > 0 ? `未启用 · 其他配方缓存 ${fmtDisk(kv.total_disk_gib_cluster)}` : "未启用");
    const showCleanup = Number(kv.stale_count || 0) > 0 && Number(kv.stale_disk_gib_cluster || 0) > 0;
    const kvStripHtml = (kv.enabled || kv.total_disk_gib_cluster > 0 || ov.active_recipe_id) ? `
      <div class="kv-strip">
        <div class="kv-strip-info">
          <span>KV 持久化</span>
          ${kvStatusPill}
          <span>${kvInfoText}</span>
        </div>
        <div class="kv-strip-actions">
          <button class="btn btn-sm" type="button" id="btn-kv-maint-restart" ${!ov.control_enabled || !ov.active_recipe_id || !kv.ready_for_restart || transitionBusy ? "disabled" : ""}>${kvRestartJob ? "重启中…" : "保留上下文重启"}</button>
          ${showCleanup ? `<button class="btn btn-sm warn" type="button" id="btn-kv-cleanup" ${!ov.control_enabled || !kv.can_cleanup_stale || transitionBusy ? "disabled" : ""}>清理无索引缓存 (${fmtDisk(kv.stale_disk_gib_cluster)})</button>` : ""}
          <button class="btn btn-sm" type="button" id="btn-kv-refresh">刷新</button>
        </div>
      </div>` : "";

    const hostCards = (ov.hosts || []).map((node) => {
      const gpu = node.gpu || {};
      const staleGov = Number(node.governor?.age_s || 0) + Number(node.age_s || 0) > 120;
      const gov = staleGov || !node.online ? {} : node.governor || {};
      const cpu = node.cpu || {};
      const mem = node.mem || {};
      const disk = node.disk || {};
      const temps = node.temps || {};
      const memUsed = mem.used_gib || 0;
      const memTot = mem.total_gib || 128;
      const memPct = Math.min(100, (memUsed / memTot) * 100);
      const memCls = memPct > 90 ? "err" : memPct > 80 ? "warn" : "ok";
      const diskPct = disk.root_used_pct != null ? Math.min(100, disk.root_used_pct) : 0;
      const diskCls = diskPct > 88 ? "err" : diskPct > 75 ? "warn" : "ok";
      const alertChips = [];
      if (node.gpu_lock && node.gpu_lock.locked) {
        alertChips.push(`<span class="pill warn">gpu.lock 已锁定</span>`);
      }
      const zones = gov.hottest || [];
      const zoneLabels = { TS0E: "CPU", TS1E: "CPU", TS0P: "CPU", TS1P: "CPU", TSOC: "SoC", TGPU: "GPU", TUNC: "Uncore" };
      const sources = [...new Set(zones.map(z => zoneLabels[z] || "其他"))];
      if (zones.length) {
        const label = sources.length <= 2 ? sources.join(" / ") : `${zones.length} 个热区`;
        alertChips.push(`<span class="pill" title="${esc(zones.join(" / "))}">最高温 · ${esc(label)}</span>`);
      }
      const peak = gov.board_c ?? temps.board_max_c;
      if (staleGov && node.online) {
        alertChips.push('<span class="pill warn">温控数据过期</span>');
      } else if (gov.dry_run) {
        alertChips.push('<span class="pill">温控模拟</span>');
      } else if (gov.lock_ok === false) {
        alertChips.push('<span class="pill err">锁频失败</span>');
      } else if (gov.cap_mhz > 0 && Number(gov.cap_mhz) < Number(gov.ceil_mhz)) {
        const label = gov.hold_s > 0 ? "保护中" : gov.trial_active ? "试升" : "温控上限";
        const tip = gov.reason ? `上次调整 · ${gov.reason}` : "";
        alertChips.push(`<span class="pill warn" title="${esc(tip)}">${label} ${fmtNum(gov.cap_mhz, 0)} MHz</span>`);
      }
      if (gov.zones_complete === false) {
        alertChips.push('<span class="pill warn">热区读数不全</span>');
      }
      return `
        <div class="card">
          <div class="card-head" style="margin-bottom:8px">
            <span class="mono"><strong>${esc(node.host)}</strong> <span class="muted">R${esc(node.rank)}</span></span>
            <span class="pill ${node.online ? "ok" : "err"}">${node.online ? "在线" : "离线"}</span>
          </div>
          <div class="node-metrics">
            <div class="node-metric"><div class="nm-label">CPU 峰值 / SoC</div><div class="nm-val">${fmtNum(gov.cpu_c)}° / ${fmtNum(gov.soc_c)}°C</div></div>
            <div class="node-metric"><div class="nm-label">GPU / GPU 热点</div><div class="nm-val">${fmtNum(gpu.temp_c, 0)}° / ${fmtNum(gov.gpu_hotspot_c)}°C</div></div>
            <div class="node-metric"><div class="nm-label">最高热区</div><div class="nm-val">${fmtNum(peak)}°C</div></div>
            <div class="node-metric"><div class="nm-label">SM 频率</div><div class="nm-val">${fmtNum(gpu.sm_mhz, 0)} MHz</div></div>
            <div class="node-metric"><div class="nm-label">GPU 功耗</div><div class="nm-val">${fmtNum(gpu.power_w, 0)} W</div></div>
            <div class="node-metric"><div class="nm-label">CPU 负载</div><div class="nm-val">${fmtNum(cpu.util_pct, 0)}% · ${fmtNum(cpu.load1, 2)}</div></div>
          </div>
          <div class="bar-block">
            <div class="bar-head"><span>内存</span><span class="mono">可用 ${fmtNum(mem.available_gib, 1)} / ${fmtNum(memTot, 0)} GiB (${memPct.toFixed(0)}%)</span></div>
            <div class="bar-track"><div class="bar-fill ${memCls}" style="width:${memPct.toFixed(0)}%"></div></div>
          </div>
          <div class="bar-block">
            <div class="bar-head"><span>NVMe</span><span class="mono">${disk.root_used_pct != null ? `可用 ${fmtDisk(disk.root_free_gib)} / ${fmtDisk(disk.root_total_gib)} (${diskPct.toFixed(0)}%)` : "—"}</span></div>
            <div class="bar-track"><div class="bar-fill ${diskCls}" style="width:${diskPct.toFixed(0)}%"></div></div>
          </div>
          ${alertChips.length ? `<div class="chip-row" style="margin-top:8px">${alertChips.join("")}</div>` : ""}
        </div>`;
    }).join("");

    const activeCount = Number(h.active || 0);
    const queuedCount = Number(h.queued || 0);
    const activityPill = activeCount > 0
      ? `<span class="pill accent">处理中 ${activeCount}${queuedCount > 0 ? ` · 排队 ${queuedCount}` : ""}</span>`
      : `<span class="pill">空闲 ${fmtNum(ov.idle_minutes, 1)} 分钟</span>`;

    const chartCards = [
      { id: "chart-temp", title: "GPU 温度 (°C)" },
      { id: "chart-board", title: "最高热区温度 (°C)" },
      { id: "chart-mem", title: "可用内存 (GiB)" },
      { id: "chart-power", title: "GPU 功耗 (W)" },
      ...(state.showAllCharts ? [
        { id: "chart-sm", title: "GPU SM 频率 (MHz)" },
        { id: "chart-cap", title: "温控频率上限 (MHz)" },
        { id: "chart-cpu", title: "CPU 利用率 (%)" },
        { id: "chart-cpufreq", title: "CPU 平均频率 (MHz)" },
      ] : []),
    ];

    destroyCharts("#chart-");
    $("#view-overview").innerHTML = `
      <div class="card">
        <div class="card-head">
          <div class="card-head-left">
            <h2>服务控制</h2>
            <span class="pill ${pillClass(h.status)}">${esc(labelOf(HEALTH_LABELS, h.status, "未知"))}</span>
            ${activityPill}
            ${desired && desired !== ov.active_recipe_id ? `<span class="pill">期望版本: ${esc(desired)}</span>` : ""}
          </div>
          <span class="muted mono">${ov.gateway && ov.gateway.enabled ? `网关 ${esc(ov.gateway.listen)}` : "直连模式"}</span>
        </div>
        <div class="kpi-row">
          <div class="kpi">
            <div class="label">当前模型</div>
            <div class="val" title="${esc(h.model || ov.active_recipe_id || "未启动")}">${esc(h.model || ov.active_recipe_id || "未启动")}</div>
            <div class="sub">${esc(ov.active_recipe_id || "未激活版本")}</div>
          </div>
          <div class="kpi">
            <div class="label">解码速度</div>
            <div class="val">${fmtNum(u24.avg_decode_tok_s ?? h.last_decode_tok_s, 1)} <span style="font-size:12px">tok/s</span></div>
            <div class="sub">${h.spec_tau && h.spec_tau > 0 ? `推测步长 τ ${fmtNum(h.spec_tau, 2)}` : `活跃 ${activeCount} · 排队 ${queuedCount}`}</div>
          </div>
          <div class="kpi">
            <div class="label">24h Token / 命中率</div>
            <div class="val">${fmtTokens(u24.total_tokens || 0)}</div>
            <div class="sub">${esc(u24.requests || 0)} 次请求 · 缓存 ${fmtNum(u24.cache_hit_pct || 0, 1)}%</div>
          </div>
          <div class="kpi kpi-ok">
            <div class="label">累计节省 API</div>
            <div class="val val-ok">${fmtUsd(uAll.saved_usd || 0)}</div>
            <div class="sub">约 ${fmtCny(uAll.saved_cny || 0)} · 24h ${fmtUsd(u24.saved_usd || 0)}</div>
          </div>
          <div class="kpi">
            <div class="label">活跃任务</div>
            <div class="val">${activeJobs.length}</div>
            <div class="sub">${activeJobs.length ? esc(activeJobs[0].title || "执行中") : "队列空闲"}</div>
          </div>
        </div>
        <div class="quick-switch">
          <span class="quick-switch-label">快速切换</span>
          <div class="quick-switch-list">${quickListHtml}</div>
          <div class="quick-switch-actions">${quickActionsHtml}</div>
        </div>
        ${kvStripHtml}
      </div>

      <div class="grid-4">${hostCards}</div>

      <div class="card">
        <div class="card-head">
          <h2>实时监控</h2>
          <div class="chip-row">
            ${[0.25, 1, 6, 24].map((hr) => `<button class="btn btn-sm ${state.rangeHours === hr ? "primary" : ""}" type="button" data-range="${hr}">${hr < 1 ? "15m" : hr + "h"}</button>`).join("")}
            <button class="btn btn-sm" type="button" id="btn-toggle-charts">${state.showAllCharts ? "仅看核心 4 项" : "展开全部 8 项"}</button>
          </div>
        </div>
        <div class="grid-2">
          ${chartCards.map((c) => `<div><div class="chart-title">${esc(c.title)}</div><div id="${esc(c.id)}" class="chart-wrap"></div></div>`).join("")}
        </div>
      </div>
    `;
    bindOverviewActions();
    refreshCharts();
  }

  async function refreshCharts() {
    if (state.view !== "overview" || !state.overview || typeof uPlot === "undefined") return;
    const hosts = (state.overview.cluster && state.overview.cluster.hosts) || [];
    if (!hosts.length) return;
    const now = Date.now() / 1000;
    const from = now - state.rangeHours * 3600;
    const chartDefs = [
      ["#chart-temp", "gpu/temp_c", "°C"],
      ["#chart-board", "governor/board_c", "°C"],
      ["#chart-mem", "mem/available_gib", " GiB"],
      ["#chart-power", "gpu/power_w", " W"],
      ...(state.showAllCharts ? [
        ["#chart-sm", "gpu/sm_mhz", " MHz"],
        ["#chart-cap", "governor/cap_mhz", " MHz"],
        ["#chart-cpu", "cpu/util_pct", "%"],
        ["#chart-cpufreq", "cpu/freq_avg_mhz", " MHz"],
      ] : []),
    ];
    const allNames = [];
    for (const [, metric] of chartDefs) for (const h of hosts) allNames.push(`${h}/${metric}`);
    try {
      const data = await apiGet(`/api/telemetry/series?names=${encodeURIComponent(allNames.join(","))}&from=${from}&to=${now}&points=240`);
      for (const [sel, metric, unit] of chartDefs) {
        drawChart(sel, hosts, hosts.map((h) => `${h}/${metric}`), data.series || {}, unit);
      }
    } catch (_) {}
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
      el.innerHTML = `<div class="muted" style="padding:36px 8px">等待监控采样…</div>`;
      return;
    }
    const maps = names.map((n) => new Map((seriesMap[n] || []).map((pt) => [Math.round(pt[0]), pt[1]])));
    const ys = maps.map((m) => xs.map((t) => (m.has(t) ? m.get(t) : null)));
    el.innerHTML = "";
    state.charts[sel] = new uPlot({
      width: Math.max(260, el.clientWidth - 4),
      height: 188,
      scales: { x: { time: true } },
      axes: [
        { stroke: "#8b99b2", grid: { stroke: "#1c2434" } },
        { stroke: "#8b99b2", grid: { stroke: "#1c2434" }, values: (_, vals) => vals.map((v) => `${v}${unit}`) },
      ],
      series: [{ label: "时间" }].concat(labels.map((l, i) => ({ label: l, stroke: colors[i % colors.length], width: 2 }))),
    }, [xs, ...ys], el);
  }

  // ==================== Models ====================

  function buildInstalledModelRows(ov, artById) {
    const installed = (ov.recipes || []).filter(isInstalledRecipe);
    const available = (ov.hosts || []).filter(h => h.online && h.mem).map(h => h.mem.available_gib).filter(Number.isFinite);
    const q = (state.modelSearch || "").trim().toLowerCase();
    const filtered = installed.filter((r) => {
      if (!q) return true;
      return (
        String(r.label || "").toLowerCase().includes(q) ||
        String(r.recipe_id || "").toLowerCase().includes(q) ||
        String(r.served_model || "").toLowerCase().includes(q) ||
        String(r.model_family || "").toLowerCase().includes(q) ||
        String((r.runtime_profile || {}).format || "").toLowerCase().includes(q)
      );
    });

    const html = filtered.map((r) => {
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
            <div class="mono sub-text">${esc(r.served_model)} · ${esc(r.recipe_id)}</div>
          </td>
          <td>
            <span class="pill accent">${esc(String(rp.format || "fp8").toUpperCase())}</span>
            <span class="pill">${fmtCtx(rp.max_context)} ctx · ${esc(rp.slots || 1)} 槽位</span>
          </td>
          <td style="min-width:190px">
            <div class="mono">预计 ${fmtNum(r0.used_gib, 1)} / ${fmtNum(r0.host_ram_gib, 0)} GiB</div>
            ${isAct && available.length === live.of && live.of > 0 ? `<div class="sub-text">当前最少可用 ${fmtNum(Math.min(...available), 2)} GiB</div>` : `<div class="sub-text">预计最少可用 ${fmtNum(adm.min_headroom_gib, 1)} GiB</div>`}
            <div class="bar-track"><div class="bar-fill ${adm.admitted ? "ok" : "err"}" style="width:${pct.toFixed(0)}%"></div></div>
          </td>
          <td>
            <span class="pill ${live.full ? "ok" : ""}">${live.full ? "运行中" : live.running ? "部分运行" : "已停止"} ${Number(live.running || 0)}/${Number(live.of || 0)}</span>
          </td>
          <td style="white-space:nowrap">
            <button class="btn btn-sm" type="button" data-activate="${esc(r.recipe_id)}" ${isAct || !ov.control_enabled ? "disabled" : ""}>${isAct ? "运行中" : "切换上线"}</button>
            <button class="btn btn-sm" type="button" data-toggle-model="${esc(r.recipe_id)}">${expanded ? "收起" : "详情"}</button>
          </td>
        </tr>
        ${expanded ? `
          <tr class="detail-row">
            <td colspan="5">
              <div class="detail-grid">
                <div>
                  <div class="muted">基础权重</div>
                  <div class="mono">${esc(baseArt ? baseArt.name : r.base_artifact_id)}</div>
                  <div class="mono sub-text">${esc(baseArt ? `${baseArt.source_uri} (${fmtGib(baseArt.size_bytes)})` : "")}</div>
                </div>
                <div>
                  <div class="muted">补丁与草稿模型</div>
                  <div class="mono">补丁: ${esc(ovArt ? ovArt.name : "无")}</div>
                  <div class="mono">草稿: ${esc(drArt ? drArt.name : "无")}</div>
                </div>
                <div>
                  <div class="muted">单卡内存明细 (Rank 0)</div>
                  <div class="mono">权重 ${fmtNum(r0.weights_gib, 1)} · KV ${fmtNum(r0.kv_gib, 1)} · 草稿 ${fmtNum(r0.drafter_gib, 1)} · 工作区 ${fmtNum(r0.workspace_gib, 1)} · 系统 ${fmtNum(r0.os_baseline_gib, 1)} GiB</div>
                  <div style="margin-top:4px"><span class="pill ${adm.admitted ? "ok" : "err"}">${adm.admitted ? "内存校验通过" : "超出单卡上限"}</span></div>
                </div>
              </div>
            </td>
          </tr>` : ""}`;
    }).join("");

    return { count: filtered.length, html: html || '<tr><td colspan="5" class="muted">未找到匹配的模型</td></tr>' };
  }

  function updateInstalledModelRows() {
    const ov = state.overview;
    if (!ov) return;
    const tbody = $("#models-installed-tbody");
    const countEl = $("#models-installed-count");
    if (!tbody) return;
    const artById = Object.fromEntries((state.artifacts || []).map((a) => [a.artifact_id, a]));
    const { count, html } = buildInstalledModelRows(ov, artById);
    tbody.innerHTML = html;
    if (countEl) countEl.textContent = String(count);
  }

  function renderModels() {
    const ov = state.overview;
    if (!ov) return;
    const installedRecipes = (ov.recipes || []).filter(isInstalledRecipe);
    const aliases = ov.model_aliases || [];
    const artifacts = state.artifacts || [];
    const artById = Object.fromEntries(artifacts.map((a) => [a.artifact_id, a]));

    const freeList = (ov.hosts || []).map((n) => (n.disk || {}).root_free_gib).filter((v) => v != null);
    const minFree = freeList.length ? Math.min(...freeList) : null;

    const subBar = `
      <div class="subtabs">
        <div class="subtab-group">
          <button class="subtab ${state.modelsTab === "installed" ? "active" : ""}" type="button" data-models-tab="installed">已安装 (${installedRecipes.length})</button>
          <button class="subtab ${state.modelsTab === "download" ? "active" : ""}" type="button" data-models-tab="download">下载与 EXL3</button>
          <button class="subtab ${state.modelsTab === "artifacts" ? "active" : ""}" type="button" data-models-tab="artifacts">制品台账 (${artifacts.length})</button>
        </div>
        <div class="chip-row">
          <span class="pill ${minFree != null && minFree < 250 ? "warn" : "ok"}">最小剩余磁盘: ${fmtDisk(minFree)}</span>
          ${state.modelsTab !== "download" ? `<button class="btn btn-sm primary" type="button" data-models-tab="download">+ 下载 / 导入</button>` : ""}
        </div>
      </div>`;

    let bodyHtml = "";

    if (state.modelsTab === "installed") {
      const selectedAlias = pickSingleAliasForRecipe(aliases, ov.active_recipe_id, ov.active_alias);
      const aliasRows = aliases.map((al) => {
        const selectedRid = state.dirtyAliases[al.alias] || al.recipe_id;
        const isSelected = Boolean(selectedAlias && al.alias === selectedAlias);
        const isSharedRunning = Boolean(al.is_active && !isSelected);
        const statusTitle = isSelected
          ? `当前选中；目标版本 ${al.recipe_id} 正在运行，客户端可直接调用`
          : isSharedRunning
            ? `目标版本 ${al.recipe_id} 正在运行（与 ${selectedAlias || "当前项"} 共用），网关仍可调用；点击「切换上线」仅切换当前选中项，不重启`
            : `目标版本 ${al.recipe_id} 当前未运行，调用将返回 404`;
        const opts = installedRecipes.map((r) => {
          const rp = r.runtime_profile || {};
          return `<option value="${esc(r.recipe_id)}" ${r.recipe_id === selectedRid ? "selected" : ""}>${esc(r.recipe_id)} — ${esc(r.label)} (${fmtCtx(rp.max_context)} ctx)</option>`;
        }).join("");
        return `
          <tr>
            <td style="min-width:190px">
              <div style="display:flex;align-items:center;gap:6px">
                <strong class="mono">${esc(al.alias)}</strong>
                <button class="btn btn-sm" type="button" data-copy-alias="${esc(al.alias)}">复制</button>
              </div>
              ${al.description ? `<div class="sub-text">${esc(al.description)}</div>` : ""}
            </td>
            <td style="min-width:260px;max-width:440px">
              <select class="filter-select" data-alias-select="${esc(al.alias)}" style="width:100%">${opts}</select>
              <div class="mono sub-text" title="${esc(al.served_model || "")}">${esc(al.served_model || "—")}</div>
            </td>
            <td style="white-space:nowrap">
              <span class="pill ${isSelected ? "ok" : ""}" title="${esc(statusTitle)}">${isSelected ? "运行中" : "已映射"}</span>
              ${isSharedRunning ? `<div class="sub-text" title="${esc(statusTitle)}">共用当前实例</div>` : ""}
            </td>
            <td style="white-space:nowrap">
              <button class="btn btn-sm" type="button" data-alias-save="${esc(al.alias)}">保存</button>
              <button class="btn btn-sm" type="button" data-alias-activate="${esc(al.alias)}" ${!ov.control_enabled ? "disabled" : ""}>切换上线</button>
              <button class="btn btn-sm" type="button" data-alias-del="${esc(al.alias)}" title="删除别名">×</button>
            </td>
          </tr>`;
      }).join("");

      const addAliasOpts = installedRecipes.map((r) => `<option value="${esc(r.recipe_id)}">${esc(r.recipe_id)} — ${esc(r.label)}</option>`).join("");
      const { count: filteredCount, html: installedRowsHtml } = buildInstalledModelRows(ov, artById);

      bodyHtml = `
        <div class="card">
          <div class="card-head">
            <h2>模型别名路由</h2>
            <span class="muted">客户端固定调用别名，在此切换后端版本</span>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>客户端别名</th><th>绑定版本</th><th>状态</th><th>操作</th></tr></thead>
              <tbody>${aliasRows || '<tr><td colspan="4" class="muted">暂未配置模型别名</td></tr>'}</tbody>
            </table>
          </div>
          <details class="collapsible" id="det-add-alias" ${openAttr("det-add-alias")}>
            <summary>+ 新增别名</summary>
            <div class="collapsible-body">
              <form id="form-add-alias" class="form-grid">
                <div class="field"><label>客户端别名</label><input name="alias" placeholder="例如 ergo" required></div>
                <div class="field span-2"><label>绑定版本</label><select name="recipe_id">${addAliasOpts}</select></div>
                <div class="field"><label>备注 (可选)</label><input name="description" placeholder="说明用途"></div>
                <div class="field" style="align-self:end"><button class="btn primary" type="submit">保存别名</button></div>
              </form>
            </div>
          </details>
        </div>

        <div class="card">
          <div class="card-head">
            <h2>已安装模型 (<span id="models-installed-count">${filteredCount}</span>)</h2>
            <input id="input-model-search" class="search-input" type="search" placeholder="搜索模型名称、ID 或精度…" value="${esc(state.modelSearch)}">
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>模型</th><th>精度与上下文</th><th>单卡内存 (Rank 0)</th><th>状态</th><th>操作</th></tr></thead>
              <tbody id="models-installed-tbody">${installedRowsHtml}</tbody>
            </table>
          </div>
        </div>`;
    } else if (state.modelsTab === "download") {
      const insp = state.exl3InspectResult;
      const est = state.exl3EstResult;
      const diskNodes = (ov.hosts || []).map((n) => {
        const d = n.disk || {};
        const pct = d.root_used_pct != null ? Math.min(100, d.root_used_pct) : 0;
        const cls = pct > 88 ? "err" : pct > 75 ? "warn" : "ok";
        return `
          <div class="kpi">
            <div class="label">${esc(n.host)} (R${esc(n.rank)}) NVMe</div>
            <div class="val" style="font-size:15px">${fmtDisk(d.root_free_gib)} <span class="muted" style="font-size:12px">/ ${fmtDisk(d.root_total_gib)}</span></div>
            <div class="bar-track"><div class="bar-fill ${cls}" style="width:${pct.toFixed(0)}%"></div></div>
          </div>`;
      }).join("");

      bodyHtml = `
        <div class="card">
          <div class="card-head">
            <h2>集群 NVMe 磁盘余量</h2>
            <span class="pill ${minFree != null && minFree < 250 ? "warn" : "ok"}">可安全下载空间: ${fmtDisk(minFree)}</span>
          </div>
          <div class="kpi-row">${diskNodes}</div>
        </div>

        <div class="card">
          <div class="card-head">
            <h2>从 HuggingFace 下载或注册模型</h2>
          </div>
          <form id="form-download">
            <div class="form-grid">
              <div class="field"><label>HuggingFace 仓库</label><input name="source_uri" placeholder="hf://org/model-repo" required></div>
              <div class="field"><label>分支 / Revision</label><input name="revision" value="main"></div>
              <div class="field"><label>模型类型</label>
                <select name="artifact_kind">
                  <option value="base_weights">完整权重 (FP8 / BF16 / NVFP4)</option>
                  <option value="exl3_weights">EXL3 量化权重</option>
                  <option value="overlay">权重补丁 (Overlay)</option>
                  <option value="drafter">推测草稿模型 (Drafter)</option>
                </select>
              </div>
              <div class="field"><label>本地路径 (实际下载时必填)</label><input name="local_path" placeholder="/srv/mirage/models/..."></div>
              <div class="field"><label>显示名称 (可选)</label><input name="name" placeholder="留空则使用仓库名"></div>
            </div>
            <div class="check-row">
              <label class="check-label">
                <input type="checkbox" name="dry_run" checked>
                <span>仅预检注册 (dry-run)</span>
                <span class="muted" style="font-size:11.5px">（取消勾选将执行实际下载）</span>
              </label>
              <button class="btn primary" type="submit">提交任务</button>
            </div>
          </form>
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="card-head">
              <h2>本地 EXL3 目录检查与打包</h2>
              <span class="pill accent">仅读文件头</span>
            </div>
            <form id="form-exl3-local" class="form-grid">
              <div class="field span-2"><label>本地权重目录</label><input name="checkpoint_dir" placeholder="/srv/mirage/models/my-exl3-model" required></div>
              <div class="field" style="align-self:end;display:flex;gap:6px">
                <button class="btn" type="submit">检查</button>
                <button class="btn primary" type="button" id="btn-exl3-pack">打包 TP4</button>
              </div>
            </form>
            ${insp ? `
              <div class="chip-row" style="margin-top:10px">
                <span class="pill ${insp.alignment_ok ? "ok" : "err"}">${insp.alignment_ok ? "Hadamard-128 对齐正常" : "对齐异常"}</span>
                <span class="pill accent">${esc(insp.primary_codebook)} · ${fmtNum(insp.avg_exl3_bpw, 2)} bpw</span>
                <span class="pill">${esc(insp.exl3_layer_count)} 层 · ${fmtNum(insp.total_weight_gib, 1)} GiB</span>
              </div>` : ""}
          </div>

          <div class="card">
            <div class="card-head">
              <h2>EXL3 容量估算</h2>
              <span class="pill">4× 128 GiB</span>
            </div>
            <form id="form-exl3-est" class="form-grid">
              <div class="field"><label>总参数 (B)</label><input type="number" step="10" name="total_params_b" value="1100"></div>
              <div class="field"><label>激活参数 (B)</label><input type="number" step="1" name="active_params_b" value="55"></div>
              <div class="field"><label>专家位宽 (bpw)</label><input type="number" step="0.05" name="expert_bpw" value="3.08"></div>
              <div class="field"><label>单卡 KV (GiB)</label><input type="number" step="1" name="kv_per_rank_gib" value="6"></div>
              <div class="field" style="align-self:end"><button class="btn primary" type="submit">估算容量</button></div>
            </form>
            ${est ? `
              <div class="chip-row" style="margin-top:10px">
                <span class="pill ${est.admitted ? "ok" : "err"}">${est.admitted ? "内存校验通过" : "超出单卡上限"}</span>
                <span class="pill">权重 ${fmtNum(est.weights_per_rank_gib, 1)} GiB/卡</span>
                <span class="pill">Rank 0: ${fmtNum(est.rank0_used_gib, 1)} / 128 GiB</span>
                <span class="pill accent">约 ${fmtNum(est.est_decode_tok_s, 1)} tok/s</span>
              </div>` : ""}
          </div>
        </div>`;
    } else {
      const artRows = artifacts.map((a) => `
        <tr>
          <td class="mono">${esc(a.artifact_id)}</td>
          <td><span class="pill">${esc(a.kind)}</span></td>
          <td>${esc(a.name)}<div class="mono sub-text">${esc(a.source_uri)}</div></td>
          <td class="mono">${esc(String(a.sha256 || "").slice(0, 14))}…</td>
          <td class="num">${fmtGib(a.size_bytes)}</td>
          <td><span class="pill ${pillClass(a.acceptance_status)}">${esc(labelOf(ACCEPT_LABELS, a.acceptance_status))}</span></td>
          <td><button class="btn btn-sm" type="button" data-verify-art="${esc(a.artifact_id)}" data-sha="${esc(a.sha256)}">校验</button></td>
        </tr>`).join("");
      bodyHtml = `
        <div class="card">
          <div class="card-head">
            <h2>制品台账 (${artifacts.length})</h2>
            <span class="muted">SHA256 校验与验收记录</span>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>ID</th><th>类型</th><th>名称与来源</th><th>SHA256</th><th class="num">大小</th><th>验收状态</th><th>操作</th></tr></thead>
              <tbody>${artRows || '<tr><td colspan="7" class="muted">暂无制品记录</td></tr>'}</tbody>
            </table>
          </div>
        </div>`;
    }

    const viewEl = $("#view-models");
    viewEl.innerHTML = subBar + bodyHtml;
    bindCollapsibles(viewEl);
    bindModelsActions();
  }

  // ==================== Usage & Keys ====================

  function renderUsage() {
    const ov = state.overview || {};
    const u = state.usage;
    const gw = (u && u.gateway) || ov.gateway || {};
    const tenantsList = state.tenants || ov.tenants || [];

    const gwBar = `
      <div class="card">
        <div class="gw-bar">
          <div class="card-head-left">
            <h2>API 网关</h2>
            <span class="pill ${gw.enabled ? "ok" : "warn"}">${gw.enabled ? "在线" : "未启用"}</span>
          </div>
          <div class="gw-endpoints">
            ${gw.enabled ? `
              <span class="code-pill">OpenAI <strong>${esc(gw.openai_base_url)}</strong> <button class="btn btn-sm" type="button" data-copy-url="${esc(gw.openai_base_url)}">复制</button></span>
              <span class="code-pill">Anthropic <strong>${esc(gw.anthropic_base_url)}</strong> <button class="btn btn-sm" type="button" data-copy-url="${esc(gw.anthropic_base_url)}">复制</button></span>` : `<span class="muted">网关未开启</span>`}
          </div>
        </div>
      </div>`;

    const subBar = `
      <div class="subtabs">
        <div class="subtab-group">
          <button class="subtab ${state.usageTab === "analytics" ? "active" : ""}" type="button" data-usage-tab="analytics">用量分析</button>
          <button class="subtab ${state.usageTab === "tenants" ? "active" : ""}" type="button" data-usage-tab="tenants">API 密钥与租户 (${tenantsList.length})</button>
          <button class="subtab ${state.usageTab === "pricing" ? "active" : ""}" type="button" data-usage-tab="pricing">计费基准</button>
        </div>
      </div>`;

    let bodyHtml = "";
    destroyCharts("#chart-usage-");

    if (state.usageTab === "analytics") {
      if (!u) {
        bodyHtml = `<div class="card loading-card"><span class="muted">正在加载用量数据…</span></div>`;
      } else {
        const s = u.summary || {};
        const byTenant = u.by_tenant || [];
        const byModel = u.by_model || [];
        const inFlight = u.in_flight || [];
        const recent = u.recent_requests || [];
        const allRecipes = (ov.recipes || []).filter(isInstalledRecipe);
        const knownTenants = Array.from(new Set([
          ...tenantsList.map((t) => t.tenant_id),
          ...byTenant.map((t) => t.tenant_id),
        ])).sort();
        const okPct = s.requests ? (100 - (s.error_rate_pct || 0)).toFixed(1) + "%" : "—";
        const winLabel = state.usageHours <= 0 ? "全部" : (state.usageHours >= 24 ? (state.usageHours / 24) + "d" : state.usageHours + "h");

        const inFlightHtml = inFlight.length ? `
          <div class="card" style="border-color:rgba(76,154,255,.4)">
            <div class="card-head" style="margin-bottom:8px">
              <h2>进行中请求 (${inFlight.length})</h2>
              <span class="pill accent">实时流式</span>
            </div>
            <div class="chip-row">
              ${inFlight.map((r) => `<span class="pill accent">${esc(r.tenant_label || r.tenant_id)} · ${esc(r.model)} · ${fmtNum(r.elapsed_s, 1)}s</span>`).join("")}
            </div>
          </div>` : "";

        const tenantRows = byTenant.map((t) => {
          const exp = state.expandedUsageTenant === t.tenant_id;
          const subRows = (t.models || []).map((m) => `
            <tr>
              <td class="mono">${esc(m.recipe_id)} <span class="muted">(${esc(m.model)})</span></td>
              <td class="num">${esc(m.requests)}${m.error_rate_pct > 0 ? `<div class="sub-text val-err">${fmtNum(m.error_rate_pct, 1)}% 失败</div>` : ""}</td>
              <td class="num"><strong>${fmtTokens(m.total_tokens)}</strong><div class="sub-text">入 ${fmtTokens(m.prompt_tokens)} · 出 ${fmtTokens(m.generated_tokens)}</div></td>
              <td class="num">${fmtNum(m.cache_hit_pct, 1)}%<div class="sub-text">${fmtTokens(m.cached_tokens)}</div></td>
              <td class="num"><strong class="val-ok">${fmtUsd(m.saved_usd)}</strong><div class="sub-text">${fmtCny(m.saved_cny)}</div></td>
              <td class="num">${fmtNum(m.avg_decode_tok_s, 1)} t/s<div class="sub-text">Prefill ${fmtNum(m.avg_prefill_tok_s, 0)}</div></td>
              <td class="num">${fmtMs(m.p50_ttft_ms)}<div class="sub-text">TPOT ${m.avg_tpot_ms != null ? fmtNum(m.avg_tpot_ms, 1) + " ms" : "—"}</div></td>
            </tr>`).join("");

          return `
            <tr class="clickable-row" data-usage-expand="${esc(t.tenant_id)}">
              <td>
                <span class="expand-caret">${exp ? "▾" : "▸"}</span>
                <strong>${esc(t.label)}</strong>
                <span class="mono muted" style="margin-left:5px">${esc(t.tenant_id)}</span>
                ${t.in_flight > 0 ? `<span class="pill accent" style="margin-left:5px">${t.in_flight} 在线</span>` : ""}
              </td>
              <td class="num"><strong>${esc(t.requests)}</strong>${t.error_requests ? `<div class="sub-text val-err">${t.error_requests} 失败</div>` : ""}</td>
              <td class="num"><strong>${fmtTokens(t.total_tokens)}</strong><div class="sub-text">入 ${fmtTokens(t.prompt_tokens)} · 出 ${fmtTokens(t.generated_tokens)}</div></td>
              <td class="num">${fmtNum(t.cache_hit_pct, 1)}%<div class="sub-text">${fmtTokens(t.cached_tokens)}</div></td>
              <td class="num"><strong class="val-ok">${fmtUsd(t.saved_usd)}</strong><div class="sub-text">约 ${fmtCny(t.saved_cny)}</div></td>
              <td class="num"><strong>${fmtNum(t.avg_decode_tok_s, 1)}</strong> t/s<div class="sub-text">TTFT ${fmtMs(t.p50_ttft_ms)}</div></td>
              <td class="num mono muted">${fmtTs(t.last_active_ts)}</td>
            </tr>
            ${exp ? `
              <tr class="usage-subrow">
                <td colspan="7">
                  <div class="muted" style="margin-bottom:6px"><strong>${esc(t.label)}</strong> 按模型明细</div>
                  ${subRows ? `
                    <table>
                      <thead><tr><th>模型</th><th class="num">请求数</th><th class="num">Token</th><th class="num">缓存命中</th><th class="num">节省 API</th><th class="num">解码 / Prefill</th><th class="num">TTFT / TPOT</th></tr></thead>
                      <tbody>${subRows}</tbody>
                    </table>` : `<div class="muted">该时段暂无请求</div>`}
                </td>
              </tr>` : ""}`;
        }).join("");

        const modelRows = byModel.map((m) => `
          <tr>
            <td><strong>${esc(m.recipe_label || m.recipe_id)}</strong><div class="mono sub-text">${esc(m.recipe_id)} · ${esc(m.model)}</div></td>
            <td class="num">${esc(m.requests)}${m.error_rate_pct > 0 ? `<div class="sub-text val-err">${fmtNum(m.error_rate_pct, 1)}% 失败</div>` : ""}</td>
            <td class="num"><strong>${fmtTokens(m.total_tokens)}</strong><div class="sub-text">入 ${fmtTokens(m.prompt_tokens)} · 出 ${fmtTokens(m.generated_tokens)}</div></td>
            <td class="num"><span class="pill ${m.cache_hit_pct >= 50 ? "ok" : ""}">${fmtNum(m.cache_hit_pct, 1)}%</span></td>
            <td class="num"><strong class="val-ok">${fmtUsd(m.saved_usd)}</strong><div class="sub-text">约 ${fmtCny(m.saved_cny)}</div></td>
            <td class="num"><strong>${fmtNum(m.avg_decode_tok_s, 1)}</strong> t/s<div class="sub-text">Prefill ${fmtNum(m.avg_prefill_tok_s, 0)}</div></td>
            <td class="num">${fmtMs(m.p50_ttft_ms)}<div class="sub-text">P95 ${fmtMs(m.p95_ttft_ms)} · TPOT ${m.avg_tpot_ms != null ? fmtNum(m.avg_tpot_ms, 1) + " ms" : "—"}</div></td>
          </tr>`).join("");

        const reqRows = recent.map((r) => {
          const hitPct = r.prompt_tokens > 0 ? (100.0 * (r.cached_tokens || 0) / r.prompt_tokens) : 0;
          const status = ({
            loop_guard: "重复已中止", loop_fallback: "重试已拒绝", reasoning_limit: "思考耗尽额度",
            client_abort: "客户端断开", upstream_error: "上游错误",
          })[r.status] || r.status;
          const estimated = r.status === "loop_guard" && r.error_msg?.includes("estimated_tokens");
          const interrupted = r.status === "client_abort" || r.status === "upstream_error";
          const noInput = r.status === "loop_fallback" ? "未进入推理" : interrupted && !r.prompt_tokens ? "未回报" : "";
          const output = interrupted && !r.generated_tokens ? "未回报" : (estimated ? "约 " : "") + fmtTokens(r.generated_tokens);
          return `
            <tr>
              <td class="mono muted">${fmtTs(r.ts)}</td>
              <td><strong>${esc(r.tenant_label || r.tenant_id)}</strong><div class="mono sub-text">${esc(r.recipe_id)} · ${r.stream ? "SSE" : "JSON"}</div></td>
              <td><span class="pill ${r.status === "ok" ? "ok" : "err"}">${r.status === "ok" ? "成功" : esc(status)}</span></td>
              <td class="num">${noInput || `${fmtTokens(r.prompt_tokens)}<div class="sub-text">命中 ${fmtTokens(r.cached_tokens)} (${hitPct.toFixed(1)}%) · 重算 ${fmtTokens(r.prompt_tokens - r.cached_tokens)}</div>`}</td>
              <td class="num"><strong>${output}</strong></td>
              <td class="num val-ok"><strong>${interrupted && !r.generated_tokens ? "—" : fmtUsd(r.saved_usd)}</strong></td>
              <td class="num">${r.decode_tok_s != null ? `<strong>${fmtNum(r.decode_tok_s, 1)}</strong> t/s` : "—"}<div class="sub-text">TTFT ${r.ttft_s != null ? fmtMs(r.ttft_s * 1000) : "—"} · ${r.total_s != null ? fmtNum(r.total_s, 2) + "s" : "—"}</div></td>
            </tr>`;
        }).join("");

        bodyHtml = `
          ${inFlightHtml}
          <div class="card">
            <div class="card-head">
              <h2>用量与性能概览 (${esc(winLabel)})</h2>
              <div class="chip-row">
                ${[1, 6, 24, 168, 720, 0].map((hr) => `<button class="btn btn-sm ${state.usageHours === hr ? "primary" : ""}" type="button" data-usage-hours="${hr}">${hr === 0 ? "全部" : (hr >= 24 ? (hr / 24) + "d" : hr + "h")}</button>`).join("")}
                <select id="sel-usage-tenant" class="filter-select">
                  <option value="">全部租户</option>
                  ${knownTenants.map((tid) => `<option value="${esc(tid)}" ${state.usageTenant === tid ? "selected" : ""}>${esc(tid)}</option>`).join("")}
                </select>
                <select id="sel-usage-recipe" class="filter-select">
                  <option value="">全部模型</option>
                  ${allRecipes.map((r) => `<option value="${esc(r.recipe_id)}" ${state.usageRecipe === r.recipe_id ? "selected" : ""}>${esc(r.recipe_id)}</option>`).join("")}
                </select>
              </div>
            </div>
            <div class="kpi-row">
              <div class="kpi kpi-ok">
                <div class="label">节省 API 费用</div>
                <div class="val val-ok">${fmtUsd(s.saved_usd || 0)}</div>
                <div class="sub">约 ${fmtCny(s.saved_cny || 0)} · 缓存省 ${fmtUsd(s.cache_saved_usd || 0)}</div>
              </div>
              <div class="kpi">
                <div class="label">总 Token</div>
                <div class="val">${fmtTokens(s.total_tokens || 0)}</div>
                <div class="sub">入 ${fmtTokens(s.prompt_tokens || 0)} · 出 ${fmtTokens(s.generated_tokens || 0)}</div>
              </div>
              <div class="kpi">
                <div class="label">请求数</div>
                <div class="val">${esc(s.requests || 0)}</div>
                <div class="sub">成功率 ${okPct} · 失败 ${esc(s.error_requests || 0)}</div>
              </div>
              <div class="kpi">
                <div class="label">KV 缓存命中率</div>
                <div class="val">${fmtNum(s.cache_hit_pct || 0, 1)}%</div>
                <div class="sub">复用 ${fmtTokens(s.cached_tokens || 0)}</div>
              </div>
              <div class="kpi">
                <div class="label">解码速度 P50</div>
                <div class="val">${fmtNum(s.p50_decode_tok_s, 1)} <span style="font-size:12px">tok/s</span></div>
                <div class="sub" title="按成功请求的输出 token 数除以总耗时，取中位数">含首字等待 ${fmtNum(s.p50_end_to_end_tok_s, 1)} tok/s</div>
              </div>
              <div class="kpi">
                <div class="label">首字延迟 P50</div>
                <div class="val">${fmtMs(s.p50_ttft_ms)}</div>
                <div class="sub">P95 ${fmtMs(s.p95_ttft_ms)} · TPOT ${s.avg_tpot_ms != null ? fmtNum(s.avg_tpot_ms, 1) + " ms" : "—"}</div>
              </div>
            </div>
          </div>

          <div class="card">
            <div class="card-head">
              <h2>吞吐与延迟趋势</h2>
              <span class="muted">分桶粒度: ${u.bucket_s >= 3600 ? (u.bucket_s / 3600) + "h" : (u.bucket_s / 60) + "m"}</span>
            </div>
            <div class="grid-2">
              <div><div class="chart-title">Token 吞吐 (输入 / 缓存 / 输出)</div><div id="chart-usage-tokens" class="chart-wrap"></div></div>
              <div><div class="chart-title">解码速度 (tok/s)</div><div id="chart-usage-decode" class="chart-wrap"></div></div>
              <div><div class="chart-title">首字延迟 TTFT (ms)</div><div id="chart-usage-ttft" class="chart-wrap"></div></div>
              <div><div class="chart-title">Prefill 吞吐 (tok/s)</div><div id="chart-usage-prefill" class="chart-wrap"></div></div>
            </div>
          </div>

          <div class="card">
            <div class="card-head">
              <h2>按租户统计 (${byTenant.length})</h2>
              <span class="muted">点击行展开按模型明细</span>
            </div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>租户</th><th class="num">请求数</th><th class="num">Token</th><th class="num">缓存命中</th><th class="num">节省 API</th><th class="num">解码 / TTFT</th><th class="num">最近活跃</th></tr></thead>
                <tbody>${tenantRows || '<tr><td colspan="7" class="muted">该时段暂无网关流量</td></tr>'}</tbody>
              </table>
            </div>
          </div>

          <div class="card">
            <div class="card-head">
              <h2>按模型统计 (${byModel.length})</h2>
            </div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>模型</th><th class="num">请求数</th><th class="num">Token</th><th class="num">缓存命中</th><th class="num">等效 API 费用</th><th class="num">解码 / Prefill</th><th class="num">TTFT / TPOT</th></tr></thead>
                <tbody>${modelRows || '<tr><td colspan="7" class="muted">该时段暂无模型流量</td></tr>'}</tbody>
              </table>
            </div>
          </div>

          <div class="card">
            <div class="card-head">
              <h2>最近请求 (${recent.length})</h2>
            </div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>时间</th><th>租户 / 模型</th><th>状态</th><th class="num">输入 (缓存)</th><th class="num">输出</th><th class="num">等效费用</th><th class="num">速度 / 耗时</th></tr></thead>
                <tbody>${reqRows || '<tr><td colspan="7" class="muted">暂无请求记录</td></tr>'}</tbody>
              </table>
            </div>
          </div>`;
      }
    } else if (state.usageTab === "tenants") {
      const tenantRows = tenantsList.map((t) => {
        const nextMode = t.learning_mode === "off" ? "isolated" : t.learning_mode === "isolated" ? "shared" : "off";
        const nextLabel = nextMode === "isolated" ? "切隔离" : nextMode === "shared" ? "切共享" : "停用学习";
        return `
          <tr>
            <td class="mono"><strong>${esc(t.tenant_id)}</strong></td>
            <td>${esc(t.label)}</td>
            <td class="mono muted">${esc(t.token_fingerprint)}…</td>
            <td><span class="pill ${t.learning_mode === "isolated" ? "accent" : t.learning_mode === "shared" ? "ok" : ""}">${esc(labelOf(LEARN_MODE_LABELS, t.learning_mode))}</span></td>
            <td style="white-space:nowrap">
              <button class="btn btn-sm" type="button" data-tenant-usage="${esc(t.tenant_id)}">用量</button>
              <button class="btn btn-sm" type="button" data-tenant-evo="${esc(t.tenant_id)}">自进化</button>
              <button class="btn btn-sm" type="button" data-tenant-mode="${esc(t.tenant_id)}" data-next-mode="${esc(nextMode)}">${esc(nextLabel)}</button>
            </td>
          </tr>`;
      }).join("");

      bodyHtml = `
        <div class="card">
          <div class="card-head">
            <h2>新建租户与 API 密钥</h2>
            <span class="muted">服务端仅保存 SHA256 指纹，请及时复制保存</span>
          </div>
          <form id="form-tenant-add" class="form-grid">
            <div class="field"><label>租户 ID</label><input name="tenant_id" placeholder="例如 alice" value="${esc(state.draftTenant.tenant_id)}" required></div>
            <div class="field"><label>显示名称</label><input name="label" placeholder="例如 Alice" value="${esc(state.draftTenant.label)}" required></div>
            <div class="field span-2">
              <label>API Bearer 密钥</label>
              <div class="input-group">
                <input class="mono" type="text" id="input-tenant-token" name="raw_token" placeholder="sk-mirage-..." value="${esc(state.draftTenant.raw_token)}" autocomplete="off" required>
                <button class="btn" type="button" id="btn-gen-token">生成密钥</button>
                <button class="btn" type="button" id="btn-copy-token">复制</button>
              </div>
            </div>
            <div class="field"><label>学习模式</label>
              <select name="learning_mode">
                <option value="isolated" ${state.draftTenant.learning_mode === "isolated" ? "selected" : ""}>独立隔离 (isolated)</option>
                <option value="shared" ${state.draftTenant.learning_mode === "shared" ? "selected" : ""}>共享池 (shared)</option>
                <option value="off" ${state.draftTenant.learning_mode === "off" ? "selected" : ""}>关闭采集 (off)</option>
              </select>
            </div>
            <div class="field" style="align-self:end"><button class="btn primary" type="submit">创建租户</button></div>
          </form>
        </div>

        <div class="card">
          <div class="card-head">
            <h2>已注册租户 (${tenantsList.length})</h2>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>租户</th><th>名称</th><th>指纹</th><th>学习模式</th><th>操作</th></tr></thead>
              <tbody>${tenantRows || '<tr><td colspan="5" class="muted">暂未注册租户，未认证流量默认归入 shared</td></tr>'}</tbody>
            </table>
          </div>
        </div>`;
    } else {
      const pricingMap = ov.pricing || (u && u.pricing) || {};
      const cnyRate = ov.cny_rate || (u && u.cny_rate) || 7.25;
      const pricingRows = Object.entries(pricingMap).map(([key, p]) => `
        <tr>
          <td class="mono"><strong>${esc(key)}</strong><div class="sub-text">${esc(p.label || "")}</div></td>
          <td class="muted">${esc(p.source || p.provider || "—")}</td>
          <td class="num"><input type="number" step="0.001" min="0" class="num-input" data-price-key="${esc(key)}" data-price-field="input_usd_per_m" value="${esc(p.input_usd_per_m)}"></td>
          <td class="num"><input type="number" step="0.001" min="0" class="num-input" data-price-key="${esc(key)}" data-price-field="cached_input_usd_per_m" value="${esc(p.cached_input_usd_per_m)}"></td>
          <td class="num"><input type="number" step="0.001" min="0" class="num-input" data-price-key="${esc(key)}" data-price-field="output_usd_per_m" value="${esc(p.output_usd_per_m)}"></td>
        </tr>`).join("");

      bodyHtml = `
        <div class="card">
          <div class="card-head">
            <h2>官方 API 参考单价 (USD / 1M Tokens)</h2>
            <div class="chip-row">
              <label class="muted" style="font-size:12px">USD/CNY <input id="input-cny-rate" type="number" step="0.01" min="0.1" class="num-input" style="width:76px;margin-left:4px" value="${esc(cnyRate)}"></label>
              <button class="btn primary" type="button" id="btn-save-pricing">保存</button>
              <button class="btn" type="button" id="btn-reset-pricing">恢复默认</button>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>模型键</th><th>参考来源</th><th class="num">输入 ($/1M)</th><th class="num">缓存输入 ($/1M)</th><th class="num">输出 ($/1M)</th></tr></thead>
              <tbody>${pricingRows || '<tr><td colspan="5" class="muted">暂无计费配置</td></tr>'}</tbody>
            </table>
          </div>
        </div>`;
    }

    $("#view-usage").innerHTML = gwBar + subBar + bodyHtml;
    bindUsageActions();
    if (state.usageTab === "analytics" && u) {
      drawUsageCharts(u.timeseries || []);
    }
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
        el.innerHTML = `<div class="muted" style="padding:36px 8px">需至少 2 个有流量时段以绘制趋势…</div>`;
        return;
      }
      const xs = tsRows.map((r) => Number(r.ts));
      const ys = seriesDefs.map((d) => tsRows.map((r) => (r[d.key] == null ? null : Number(r[d.key]))));
      if (ys.every((arr) => arr.every((v) => v == null))) {
        el.innerHTML = `<div class="muted" style="padding:36px 8px">暂无采样数据…</div>`;
        return;
      }
      el.innerHTML = "";
      state.charts[sel] = new uPlot({
        width: Math.max(260, el.clientWidth - 4),
        height: 188,
        scales: { x: { time: true } },
        axes: [
          { stroke: "#8b99b2", grid: { stroke: "#1c2434" } },
          { stroke: "#8b99b2", grid: { stroke: "#1c2434" }, values: (_, vals) => vals.map((v) => `${v}${unit}`) },
        ],
        series: [{ label: "时间" }].concat(seriesDefs.map((d) => ({ label: d.label, stroke: d.color, width: 2 }))),
      }, [xs, ...ys], el);
    };

    renderOne("#chart-usage-tokens", [
      { key: "prompt_tokens", label: "输入", color: "#4c9aff" },
      { key: "cached_tokens", label: "缓存", color: "#2ecc71" },
      { key: "generated_tokens", label: "输出", color: "#f1c40f" },
    ], "");
    renderOne("#chart-usage-decode", [{ key: "avg_decode_tok_s", label: "Decode", color: "#2ecc71" }], " t/s");
    renderOne("#chart-usage-ttft", [{ key: "avg_ttft_ms", label: "TTFT", color: "#ff5c6c" }], " ms");
    renderOne("#chart-usage-prefill", [{ key: "avg_prefill_tok_s", label: "Prefill", color: "#4c9aff" }], " t/s");
  }

  // ==================== Jobs ====================

  function renderJobs() {
    if (state.jobs === null) {
      $("#view-jobs").innerHTML = `<div class="card loading-card"><span class="muted">正在加载任务与门禁记录…</span></div>`;
      return;
    }
    const allJobs = state.jobs || [];
    const activeStates = new Set(["queued", "waiting_lease", "running"]);
    const failedStates = new Set(["failed", "cancelled", "preempted"]);
    const activeCnt = allJobs.filter((j) => activeStates.has(j.state)).length;
    const failedCnt = allJobs.filter((j) => failedStates.has(j.state)).length;

    const filteredJobs = allJobs.filter((j) => {
      if (state.jobsFilter === "active") return activeStates.has(j.state);
      if (state.jobsFilter === "failed") return failedStates.has(j.state);
      return true;
    });

    const jobRows = filteredJobs.map((j) => `
      <tr>
        <td class="mono">${esc(j.job_id)}</td>
        <td><span class="pill">${esc(j.kind)}</span></td>
        <td>${esc(j.title)}<div class="sub-text">${esc(j.current_step || j.error || "")}</div></td>
        <td><span class="pill ${pillClass(j.state)}">${esc(labelOf(JOB_STATE_LABELS, j.state))}</span></td>
        <td class="mono">${j.requires_gpu ? "GPU" : "CPU"} · P${esc(j.priority)}</td>
        <td class="num">${fmtNum(j.progress_pct, 0)}%</td>
        <td style="white-space:nowrap">
          <button class="btn btn-sm" type="button" data-job-log="${esc(j.job_id)}">日志</button>
          ${activeStates.has(j.state) ? `<button class="btn btn-sm danger" type="button" data-job-cancel="${esc(j.job_id)}">取消</button>` : ""}
        </td>
      </tr>`).join("");

    const gates = state.gates || [];
    const gateRows = gates.map((g) => `
      <tr>
        <td class="mono">${esc(g.gate_id)}</td>
        <td>${esc(g.recipe_id)} · <span class="pill">${esc(g.gate_suite)}</span></td>
        <td><span class="pill ${pillClass(g.verdict)}">${esc(g.verdict)}</span></td>
        <td>
          <span class="pill ${g.clock_valid && g.twin_verified ? "ok" : "warn"}">${g.clock_valid ? "时钟正常" : "时钟异常"} · ${g.twin_verified ? "孪生一致" : "未校验孪生"}</span>
        </td>
        <td>${esc(g.approved_by || "待审批")}</td>
        <td>${!g.approved_by && ["KEEP", "PASS"].includes(g.verdict) ? `<button class="btn btn-sm ok" type="button" data-gate-approve="${esc(g.gate_id)}">批准</button>` : "—"}</td>
      </tr>`).join("");

    $("#view-jobs").innerHTML = `
      <div class="card">
        <div class="card-head">
          <h2>任务队列 (${filteredJobs.length})</h2>
          <div class="chip-row">
            <button class="btn btn-sm ${state.jobsFilter === "all" ? "primary" : ""}" type="button" data-jobs-filter="all">全部 (${allJobs.length})</button>
            <button class="btn btn-sm ${state.jobsFilter === "active" ? "primary" : ""}" type="button" data-jobs-filter="active">进行中 (${activeCnt})</button>
            <button class="btn btn-sm ${state.jobsFilter === "failed" ? "primary" : ""}" type="button" data-jobs-filter="failed">失败 (${failedCnt})</button>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>任务 ID</th><th>类型</th><th>内容</th><th>状态</th><th>资源</th><th class="num">进度</th><th>操作</th></tr></thead>
            <tbody>${jobRows || '<tr><td colspan="7" class="muted">暂无匹配任务</td></tr>'}</tbody>
          </table>
        </div>
      </div>

      ${state.selectedJobId ? `
        <div class="card">
          <div class="card-head">
            <h3>任务日志: <span class="mono">${esc(state.selectedJobId)}</span></h3>
            <div class="chip-row">
              <button class="btn btn-sm" type="button" id="btn-refresh-log">刷新</button>
              <button class="btn btn-sm" type="button" id="btn-close-log">关闭</button>
            </div>
          </div>
          <div class="log-box">${esc(state.jobLogText || "(暂无日志)")}</div>
        </div>` : ""}

      <div class="card">
        <div class="card-head"><h2>门禁验证记录 (${gates.length})</h2></div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>记录 ID</th><th>模型 / 套件</th><th>结论</th><th>环境校验</th><th>审批状态</th><th>操作</th></tr></thead>
            <tbody>${gateRows || '<tr><td colspan="6" class="muted">暂无门禁记录</td></tr>'}</tbody>
          </table>
        </div>
      </div>`;
    bindJobsActions();
  }

  // ==================== Evolution ====================

  function renderEvolution() {
    const ov = state.overview || {};
    const evo = state.evolution;
    if (!evo) {
      $("#view-evolution").innerHTML = `<div class="card loading-card"><span class="muted">正在加载自进化状态…</span></div>`;
      return;
    }
    const p = evo.policy || {};
    const tel = evo.telemetry || {};
    const mems = evo.memories || { config: {}, memories: [], active_count: 0, proposed_count: 0, playbook_tokens: 0, playbook_version: "empty" };
    const memCfg = mems.config || {};
    const tenants = evo.tenants || [];
    const activeFamily = evo.model_family || evo.active_model_family || "ergo";
    const activeTenant = evo.tenant_id || "shared";
    const selectedTenantObj = tenants.find((t) => t.tenant_id === activeTenant) || null;
    const selectedTenantMode = selectedTenantObj ? selectedTenantObj.learning_mode : "shared";
    const families = (evo.model_families && evo.model_families.length) ? evo.model_families : [activeFamily];
    const tenantOpts = [
      { id: "shared", label: "shared (共享池)" },
      ...tenants.map((t) => ({ id: t.tenant_id, label: `${t.tenant_id} (${t.label} · ${labelOf(LEARN_MODE_LABELS, t.learning_mode)})` })),
    ];

    const contextBar = `
      <div class="card">
        <div class="context-bar">
          <div class="chip-row">
            <label class="muted" style="font-size:12px">模型家族</label>
            <select id="sel-evo-family" class="filter-select">
              ${families.map((f) => `<option value="${esc(f)}" ${f === activeFamily ? "selected" : ""}>${esc(f)}${f === evo.active_model_family ? " (在线)" : ""}</option>`).join("")}
            </select>
            <label class="muted" style="font-size:12px;margin-left:6px">租户</label>
            <select id="sel-evo-tenant" class="filter-select">
              ${tenantOpts.map((o) => `<option value="${esc(o.id)}" ${o.id === activeTenant ? "selected" : ""}>${esc(o.label)}</option>`).join("")}
            </select>
          </div>
          <button class="btn btn-sm" type="button" id="btn-evo-manage-tenants">管理密钥与租户 →</button>
        </div>
      </div>`;

    const subBar = `
      <div class="subtabs">
        <div class="subtab-group">
          <button class="subtab ${state.evoTab === "playbook" ? "active" : ""}" type="button" data-evo-tab="playbook">经验库 Playbook (${mems.active_count || 0})</button>
          <button class="subtab ${state.evoTab === "accel" ? "active" : ""}" type="button" data-evo-tab="accel">无损加速</button>
          <button class="subtab ${state.evoTab === "moe" ? "active" : ""}" type="button" data-evo-tab="moe">MoE 混合精度</button>
        </div>
      </div>`;

    let bodyHtml = "";

    if (state.evoTab === "playbook") {
      const rsiRuns = evo.rsi_runs || [];
      const lastRsi = rsiRuns[0] || null;
      const liveStaleCount = Number(evo.stale_memories_count || 0);
      const rsiDisabled = Boolean(selectedTenantObj && (selectedTenantObj.learning_mode === "off" || selectedTenantObj.status !== "active"));

      const modeNotice = (activeTenant !== "shared" && selectedTenantMode === "off")
        ? `<div class="notice-line">当前租户处于关闭采集 (off) 模式，不会记录对话也不会注入 Playbook。</div>`
        : (activeTenant !== "shared" && selectedTenantMode === "shared")
        ? `<div class="notice-line">当前租户处于共享池 (shared) 模式，对话实际使用 shared 公共经验库。</div>`
        : "";

      const lastRsiLine = lastRsi
        ? `<div class="meta-line">最近复盘 (<code>${esc(lastRsi.rsi_run_id)}</code>)：分析 <strong>${esc(lastRsi.trajectories_total || 0)}</strong> 条对话 · 生成提案 <strong>${esc(lastRsi.proposals_created || 0)}</strong> 条 · 过期 ${esc((lastRsi.stale_memory_ids || []).length)} 条</div>`
        : `<div class="meta-line">尚未执行历史对话复盘。</div>`;

      const memRows = (mems.memories || []).map((m) => `
        <tr>
          <td><span class="pill ${m.status === "active" ? "ok" : m.status === "proposed" ? "warn" : ""}">${m.status === "active" ? "生效中" : m.status === "proposed" ? "待审核" : "已停用"}</span></td>
          <td><span class="pill">${esc(labelOf(MEM_CAT_LABELS, m.category))}</span></td>
          <td><strong>${esc(m.title)}</strong><div class="sub-text" style="white-space:pre-wrap">${esc(m.content)}</div></td>
          <td class="num">${esc(m.hits || 0)}</td>
          <td style="white-space:nowrap">
            ${m.status !== "active" ? `<button class="btn btn-sm ok" type="button" data-mem-status="${esc(m.memory_id)}" data-next-status="active">批准</button>` : `<button class="btn btn-sm" type="button" data-mem-status="${esc(m.memory_id)}" data-next-status="disabled">暂停</button>`}
            <button class="btn btn-sm danger" type="button" data-mem-del="${esc(m.memory_id)}">删除</button>
          </td>
        </tr>`).join("");

      bodyHtml = `
        <div class="card">
          <div class="card-head">
            <div class="card-head-left">
              <h2>经验库 Playbook</h2>
              <span class="pill ${memCfg.enabled ? "ok" : ""}">${memCfg.enabled ? "已开启" : "已暂停"}</span>
              <span class="pill ${memCfg.auto_extract ? "accent" : ""}">${memCfg.auto_extract ? "自动提炼: 开" : "自动提炼: 关"}</span>
              <span class="pill">v=${esc(mems.playbook_version || "empty")} · ~${esc(mems.playbook_tokens || 0)} tok</span>
            </div>
            <div class="chip-row">
              <button class="btn btn-sm ${memCfg.enabled ? "" : "primary"}" type="button" id="btn-mem-toggle-enabled">${memCfg.enabled ? "暂停" : "启用"}</button>
              <button class="btn btn-sm" type="button" id="btn-mem-toggle-extract">${memCfg.auto_extract ? "关闭自动提炼" : "开启自动提炼"}</button>
              <button class="btn btn-sm primary" type="button" id="btn-run-rsi" ${rsiDisabled ? "disabled" : ""}>复盘历史对话</button>
              <button class="btn btn-sm" type="button" id="btn-rsi-prune" ${(!ov.control_enabled || rsiDisabled || liveStaleCount <= 0) ? "disabled" : ""}>清理过期 (${esc(liveStaleCount)})</button>
            </div>
          </div>
          ${modeNotice}
          ${lastRsiLine}
          <details class="collapsible" id="det-add-memory" ${openAttr("det-add-memory")} style="margin-bottom:12px">
            <summary>+ 手动添加规则</summary>
            <div class="collapsible-body">
              <form id="form-mem-add" class="form-grid">
                <div class="field"><label>分类</label>
                  <select name="category">
                    <option value="preference" ${state.draftMemory.category === "preference" ? "selected" : ""}>编码偏好</option>
                    <option value="codebase" ${state.draftMemory.category === "codebase" ? "selected" : ""}>仓库约定</option>
                    <option value="workflow" ${state.draftMemory.category === "workflow" ? "selected" : ""}>工作流</option>
                    <option value="tool_pattern" ${state.draftMemory.category === "tool_pattern" ? "selected" : ""}>工具用法</option>
                    <option value="pitfall" ${state.draftMemory.category === "pitfall" ? "selected" : ""}>避坑经验</option>
                  </select>
                </div>
                <div class="field"><label>标题</label><input name="title" placeholder="例如：默认运行 pytest" value="${esc(state.draftMemory.title)}" required></div>
                <div class="field span-2"><label>规则内容</label><input name="content" placeholder="输入具体约定，自动脱敏密钥" value="${esc(state.draftMemory.content)}" required></div>
                <div class="field" style="align-self:end"><button class="btn primary" type="submit">添加规则</button></div>
              </form>
            </div>
          </details>
          <div class="table-wrap">
            <table>
              <thead><tr><th>状态</th><th>分类</th><th>规则内容</th><th class="num">命中</th><th>操作</th></tr></thead>
              <tbody>${memRows || '<tr><td colspan="5" class="muted">暂无规则，可手动添加或通过复盘历史对话提炼</td></tr>'}</tbody>
            </table>
          </div>
        </div>`;
    } else if (state.evoTab === "accel") {
      const minTokTarget = activeTenant === "shared"
        ? Math.max(1, Number(p.min_new_train_tokens || 200000))
        : Math.max(1, Number(p.tenant_lora_min_train_tokens || 60000));
      const trainTok = Number(tel.train_tokens || 0);
      const poolPct = Math.min(100, Math.round((trainTok / minTokTarget) * 100));
      const domainsTxt = Object.entries(tel.by_domain || {})
        .map(([k, v]) => `${k}:${fmtTokens((v && v.generated_tokens) || 0)}`)
        .join(" · ") || "暂无样本";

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
            <td class="mono"><strong>${esc(tid)}</strong> ${isGpuActive ? '<span class="pill ok">GPU 生效</span>' : ""} ${isEvalTenant ? '<span class="pill warn">评测中</span>' : ""}</td>
            <td class="mono">${esc(inf.adapter_id || "—")}</td>
            <td class="num">${fmtNum((inf.bytes || 0) / 1048576, 2)} MiB</td>
            <td class="mono">w1:${esc(inf.w1_rows || 0)} · w2:${esc(inf.w2_rows || 0)}${hasConf ? " · conf" : ""}</td>
            <td class="mono muted">${esc(String(inf.sha256 || "").slice(0, 12))}…</td>
            <td>${isEvalTenant ? '<span class="muted">自动卸载</span>' : `<button class="btn btn-sm danger" type="button" data-rt-unload="${esc(tid)}">回滚基座</button>`}</td>
          </tr>`;
      }).join("");

      const runRows = (evo.runs || []).map((r) => {
        const pe = r.paired_eval || {};
        const evMode = pe.eval_mode || "";
        const modePill = evMode === "real_paired_replay"
          ? '<span class="pill ok">实机回放</span>'
          : evMode === "offline_rehearsal"
          ? '<span class="pill">离线演练</span>'
          : "";
        const gainInfo = pe.recent_heldout_gain && pe.recent_heldout_gain.gain_pct != null
          ? ` · 收益 ${fmtNum(pe.recent_heldout_gain.gain_pct, 2)}% (±${fmtNum(pe.recent_heldout_gain.se_pct, 2)}%)`
          : "";
        const canPromote = r.state === "awaiting_approval" && evMode !== "offline_rehearsal";
        const promoteCell = canPromote
          ? `<button class="btn btn-sm ok" type="button" data-evo-promote="${esc(r.run_id)}">发布</button>`
          : (r.state === "awaiting_approval" ? '<span class="muted">离线演练</span>' : esc(r.approved_by || "—"));
        return `
          <tr>
            <td class="mono">${esc(r.run_id)}</td>
            <td><span class="pill ${r.tenant_id === "shared" ? "" : "accent"}">${esc(r.tenant_id)}</span> <span class="muted">${esc(r.adapter_scope || "")}</span></td>
            <td class="mono">${esc(r.recipe_id)}</td>
            <td><span class="pill ${pillClass(r.state)}">${esc(labelOf(EVO_STATE_LABELS, r.state))}</span> ${modePill}</td>
            <td>${esc(r.trigger_reason)}${esc(gainInfo)}</td>
            <td class="num">${fmtTokens(r.train_tokens)} / ${esc(r.heldout_anchors || 0)}</td>
            <td>${promoteCell}</td>
          </tr>`;
      }).join("");

      const watchdogs = evo.watchdogs || [];
      const wdRows = watchdogs.map((w) => `
        <tr>
          <td class="mono">${esc(w.watchdog_id)}</td>
          <td><span class="pill ${w.tenant_id === "shared" ? "" : "accent"}">${esc(w.tenant_id)}</span></td>
          <td class="mono">${esc(w.recipe_id)}</td>
          <td><span class="pill ${pillClass(w.state)}">${esc(labelOf(WD_STATE_LABELS, w.state))}</span></td>
          <td class="mono">${esc(w.active_drafter_id)} → ${esc(w.rollback_drafter_id || "base")}</td>
          <td class="num">τ ${fmtNum(w.baseline_tau, 2)} · ${(w.samples || []).length} 样本</td>
          <td>${w.state === "soaking" ? `<button class="btn btn-sm danger" type="button" data-wd-rollback="${esc(w.watchdog_id)}">回滚</button>` : esc(w.reason || "—")}</td>
        </tr>`).join("");

      const rtCard = (activeFamily === "ergo" || rtLoadedEntries.length > 0) ? `
        <div class="card">
          <div class="card-head">
            <div class="card-head-left">
              <h2>运行时适配器</h2>
              <span class="pill ${rtAdapters.supported ? "ok" : ""}">${rtAdapters.supported ? "热切换就绪" : "未就绪"}</span>
              <span class="pill ${rtAdapters.active_gpu_tenant ? "accent" : ""}">GPU: ${esc(rtAdapters.active_gpu_tenant || "基座")}</span>
            </div>
            <div class="chip-row">
              <span class="pill">切换 ${esc(rtAdapters.swap_count || 0)} 次</span>
              <span class="pill">均耗 ${fmtNum(rtAdapters.swap_avg_us || 0, 1)} μs</span>
            </div>
          </div>
          ${(!rtAdapters.supported && rtAdapters.error) ? `<div class="notice-line">引擎状态：${esc(rtAdapters.error)}</div>` : ""}
          <div class="table-wrap">
            <table>
              <thead><tr><th>租户</th><th>适配器 ID</th><th class="num">体积</th><th>覆盖范围</th><th>SHA256</th><th>操作</th></tr></thead>
              <tbody>${rtAdapterRows || '<tr><td colspan="6" class="muted">当前均运行在基座模型上</td></tr>'}</tbody>
            </table>
          </div>
        </div>` : "";

      bodyHtml = `
        <div class="card">
          <div class="card-head">
            <div class="card-head-left">
              <h2>无损推测加速 (${esc(activeFamily)})</h2>
              <span class="pill ${p.enabled ? "ok" : ""}">${p.enabled ? "自动调度: 开" : "自动调度: 关"}</span>
            </div>
            <button class="btn btn-sm primary" type="button" id="btn-evo-trigger">手动触发周期</button>
          </div>
          <div class="kpi-row">
            <div class="kpi">
              <div class="label">训练池 (85%)</div>
              <div class="val">${fmtTokens(trainTok)} / ${fmtTokens(minTokTarget)}</div>
              <div class="sub">${poolPct}% 达标 · ${esc(domainsTxt)}</div>
            </div>
            <div class="kpi">
              <div class="label">留出评测集 (15%)</div>
              <div class="val">${fmtTokens(tel.heldout_tokens || 0)} tok</div>
              <div class="sub">隔离验证集</div>
            </div>
            <div class="kpi">
              <div class="label">推测步长 τ</div>
              <div class="val">${tel.rolling_tau ? fmtNum(tel.rolling_tau, 2) + "x" : "待采集"}</div>
              <div class="sub">样本 ${esc(tel.total_samples || 0)} 条</div>
            </div>
            <div class="kpi">
              <div class="label">平均解码速度</div>
              <div class="val">${tel.mean_decode_tok_s ? fmtNum(tel.mean_decode_tok_s, 1) + " tok/s" : "待采集"}</div>
              <div class="sub">租户 ${esc(activeTenant)}</div>
            </div>
          </div>
          <div class="bar-track" style="margin-top:10px"><div class="bar-fill ${poolPct >= 100 ? "ok" : ""}" style="width:${poolPct}%"></div></div>
          <details class="collapsible" id="det-evo-policy" ${openAttr("det-evo-policy")}>
            <summary>高级调度参数</summary>
            <div class="collapsible-body">
              <form id="form-evo-policy" class="form-grid">
                <div class="field"><label>自动闲时调度</label>
                  <select name="enabled"><option value="false" ${!p.enabled ? "selected" : ""}>关闭</option><option value="true" ${p.enabled ? "selected" : ""}>开启</option></select>
                </div>
                <div class="field"><label>发布前人工审批</label>
                  <select name="require_manual_approval"><option value="true" ${p.require_manual_approval ? "selected" : ""}>需要审批</option><option value="false" ${!p.require_manual_approval ? "selected" : ""}>自动灰度</option></select>
                </div>
                <div class="field"><label>最小空闲 (分钟)</label><input type="number" step="1" name="min_idle_minutes" value="${esc(p.min_idle_minutes)}"></div>
                <div class="field"><label>租户最小训练 Token</label><input type="number" step="10000" name="tenant_lora_min_train_tokens" value="${esc(p.tenant_lora_min_train_tokens || 60000)}"></div>
                <div class="field"><label>最小净收益 (%)</label><input type="number" step="0.5" name="min_net_gain_pct" value="${esc(p.min_net_gain_pct)}"></div>
                <div class="field"><label>最大通用回退 (%)</label><input type="number" step="0.2" name="max_general_drop_pct" value="${esc(p.max_general_drop_pct)}"></div>
                <div class="field span-full" style="display:flex;gap:8px;justify-content:flex-end">
                  <button class="btn" type="button" id="btn-evo-tick">执行调度检查</button>
                  <button class="btn primary" type="submit">保存参数</button>
                </div>
              </form>
            </div>
          </details>
        </div>

        ${rtCard}

        <div class="card">
          <div class="card-head"><h2>训练记录 (${(evo.runs || []).length})</h2></div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>记录 ID</th><th>租户 / 范围</th><th>版本</th><th>状态</th><th>触发与收益</th><th class="num">Token / 锚点</th><th>操作</th></tr></thead>
              <tbody>${runRows || '<tr><td colspan="7" class="muted">暂无训练记录</td></tr>'}</tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <div class="card-head"><h2>灰度看门狗 (${watchdogs.length})</h2></div>
          ${watchdogs.length ? `
            <div class="table-wrap">
              <table>
                <thead><tr><th>监控 ID</th><th>租户</th><th>版本</th><th>状态</th><th>生效 → 回滚</th><th class="num">基线 / 样本</th><th>操作</th></tr></thead>
                <tbody>${wdRows}</tbody>
              </table>
            </div>` : `<div class="muted">当前无灰度监控任务</div>`}
        </div>`;
    } else {
      const rstats = evo.router_stats || {};
      const rTiers = rstats.tiers || {};
      const rMem = rstats.memory_ledger || {};
      const rStatusPill = rstats.drift_alert
        ? '<span class="pill warn">分布漂移 · 建议重打包</span>'
        : rstats.ready_for_repack
        ? '<span class="pill ok">分布已收敛</span>'
        : `<span class="pill">采集中 (${fmtNum(rstats.token_progress_pct || 0, 1)}%)</span>`;

      const plan = (state.routerPlan && state.routerPlan.model_family === activeFamily) ? state.routerPlan : null;
      let planHtml = "";
      if (plan) {
        const eb = plan.expert_bits || {};
        const hist = eb.bitwidth_histogram || {};
        const ml = plan.memory_ledger || {};
        const c4 = Number(hist["4"] || 0);
        const c3 = Number(hist["3"] || 0);
        const c2 = Number(hist["2"] || 0);
        const cTot = Math.max(1, c4 + c3 + c2);
        const summaryObj = {
          model_family: plan.model_family,
          ready_for_repack: plan.ready_for_repack,
          observed_tokens: plan.observed_tokens,
          top20_jaccard: plan.top20_jaccard,
          num_moe_layers: eb.num_moe_layers,
          num_experts: eb.num_experts,
          bitwidth_histogram: hist,
          memory_ledger: ml,
        };
        planHtml = `
          <div class="card plan-preview">
            <div class="card-head">
              <div class="card-head-left">
                <h3>位宽分配方案预览</h3>
                <span class="pill ${plan.ready_for_repack ? "ok" : "warn"}">${plan.ready_for_repack ? "已收敛可重打包" : "冷启动预览"}</span>
              </div>
              <div class="chip-row">
                <button class="btn btn-sm" type="button" id="btn-copy-router-plan">复制 JSON</button>
                <button class="btn btn-sm" type="button" id="btn-close-router-plan">关闭</button>
              </div>
            </div>
            <div class="kpi-row">
              <div class="kpi"><div class="label">4-bit 热专家</div><div class="val">${c4}</div><div class="sub">占比 ${(100 * c4 / cTot).toFixed(1)}%</div></div>
              <div class="kpi"><div class="label">3-bit 温专家</div><div class="val">${c3}</div><div class="sub">占比 ${(100 * c3 / cTot).toFixed(1)}%</div></div>
              <div class="kpi"><div class="label">2-bit 冷专家</div><div class="val">${c2}</div><div class="sub">占比 ${(100 * c2 / cTot).toFixed(1)}%</div></div>
              <div class="kpi kpi-ok"><div class="label">目标位宽 / 省内存</div><div class="val val-ok">${fmtNum(ml.proposed_routed_bpw, 2)} bpw</div><div class="sub">原 ${fmtNum(ml.base_routed_bpw, 2)} bpw · 省 ${fmtNum(ml.est_saved_gib_per_rank || 0, 1)} GiB/卡</div></div>
            </div>
            <details class="collapsible" id="det-router-plan-json" ${openAttr("det-router-plan-json")}>
              <summary>方案参数摘要 (${esc(eb.num_moe_layers || 0)} 层 × ${esc(eb.num_experts || 0)} 专家)</summary>
              <div class="collapsible-body">
                <div class="log-box">${esc(JSON.stringify(summaryObj, null, 2))}</div>
              </div>
            </details>
          </div>`;
      }

      bodyHtml = `
        <div class="card">
          <div class="card-head">
            <div class="card-head-left">
              <h2>MoE 混合精度分析 (${esc(activeFamily)})</h2>
              ${rStatusPill}
            </div>
            <div class="chip-row">
              <button class="btn btn-sm" type="button" id="btn-router-poll">立即采集</button>
              <button class="btn btn-sm primary" type="button" id="btn-router-plan" ${!(rstats.windows > 0) ? "disabled" : ""}>预览位宽方案</button>
            </div>
          </div>
          ${(activeFamily !== "ergo" && !(rstats.windows > 0))
            ? `<div class="muted">当前模型家族暂无 MoE 路由统计数据，可切换至支持路由遥测的 MoE 模型查看。</div>`
            : `<div class="kpi-row">
                <div class="kpi">
                  <div class="label">已观测 Tokens</div>
                  <div class="val">${fmtTokens(rstats.observed_tokens || 0)}</div>
                  <div class="sub">目标 ${fmtTokens(rstats.min_tokens_threshold || 10000000)} · ${esc(rstats.windows || 0)} 窗口</div>
                </div>
                <div class="kpi">
                  <div class="label">Top-20% 收敛度</div>
                  <div class="val">${rstats.top20_jaccard != null ? fmtNum(rstats.top20_jaccard * 100, 1) + "%" : "待 2 窗口"}</div>
                  <div class="sub">目标 ≥ ${fmtNum((rstats.jaccard_threshold || 0.9) * 100, 0)}%</div>
                </div>
                <div class="kpi">
                  <div class="label">热 / 温 / 冷占比</div>
                  <div class="val">${rTiers.tier_a_hot ? `${fmtNum(rTiers.tier_a_hot.traffic_share_pct, 1)}% / ${fmtNum(rTiers.tier_b_warm.traffic_share_pct, 1)}% / ${fmtNum(rTiers.tier_c_cold.traffic_share_pct, 1)}%` : "—"}</div>
                  <div class="sub">4b (20%) · 3b (30%) · 2b (50%)</div>
                </div>
                <div class="kpi ${rMem.est_saved_gib_per_rank ? "kpi-ok" : ""}">
                  <div class="label">预计省内存</div>
                  <div class="val ${rMem.est_saved_gib_per_rank ? "val-ok" : ""}">${rMem.est_saved_gib_per_rank != null ? `-${fmtNum(rMem.est_saved_gib_per_rank, 1)} GiB/卡` : "—"}</div>
                  <div class="sub">${rMem.est_saved_gib_cluster != null ? `集群 -${fmtNum(rMem.est_saved_gib_cluster, 1)} GiB · 并发 ${esc(rMem.est_unlocked_concurrency || 6)}+` : "采集中，保持原位宽"}</div>
                </div>
              </div>`}
        </div>
        ${planHtml}`;
    }

    const viewEl = $("#view-evolution");
    viewEl.innerHTML = contextBar + subBar + bodyHtml;
    bindCollapsibles(viewEl);
    bindEvolutionActions();
  }

  // ==================== Ops ====================

  function renderOps() {
    if (state.leases === null && state.audit === null && !state.overview) {
      $("#view-ops").innerHTML = `<div class="card loading-card"><span class="muted">正在加载运维数据…</span></div>`;
      return;
    }
    const leases = state.leases || { active: null, desired_serving: null, history: [] };
    const de = (state.overview && state.overview.disk_endurance) || null;

    const curDiskMeta = de ? (DISK_LEVELS[de.level] || { label: de.level, desc: "" }) : null;
    const diskCard = de ? `
      <div class="card">
        <div class="card-head">
          <div class="card-head-left">
            <h2>NVMe 写入策略</h2>
            <span class="pill">${esc(curDiskMeta.label)}${de.process_write_mb_per_day != null ? ` · 启动以来折合 ${fmtNum(de.process_write_mb_per_day, 1)} MB/天` : ""}</span>
          </div>
          <div class="chip-row">
            ${["ram_only", "minimal", "low", "standard"].map((lvl) => {
              const meta = DISK_LEVELS[lvl];
              return `<button class="btn btn-sm ${de.level === lvl ? "primary" : ""}" type="button" data-disk-level="${esc(lvl)}" title="${esc(meta.desc)}">${esc(meta.label)}</button>`;
            }).join("")}
          </div>
        </div>
        <div class="meta-line">${esc(curDiskMeta.desc)}</div>
        <div class="kpi-row">
          <div class="kpi"><div class="label">进程累计写入</div><div class="val">${de.process_write_mb != null ? fmtNum(de.process_write_mb, 2) + " MB" : "—"}</div><div class="sub">自 miraged 启动</div></div>
          <div class="kpi"><div class="label">数据库 / WAL</div><div class="val">${fmtNum(de.db_mb, 2)} + ${fmtNum(de.wal_mb, 2)} MB</div><div class="sub">SQLite WAL</div></div>
          <div class="kpi"><div class="label">内存环形缓冲</div><div class="val">${esc(de.ram_points_buffered || 0)} 点</div><div class="sub">${esc(de.ram_series_count || 0)} 条曲线</div></div>
          <div class="kpi"><div class="label">批量落盘次数</div><div class="val">${esc((de.stats && de.stats.flushes) || 0)}</div><div class="sub">1m: ${esc((de.stats && de.stats.rows_t1) || 0)} · 5m: ${esc((de.stats && de.stats.rows_t2) || 0)}</div></div>
        </div>
      </div>` : "";

    const activeLease = leases.active;
    const leaseStatusPill = activeLease
      ? `<span class="pill ${activeLease.state === "preempting" ? "warn" : "accent"}">${esc(activeLease.kind)} · ${esc(activeLease.owner)}</span>`
      : `<span class="pill ok">空闲</span>`;

    const lRows = (leases.history || []).map((l) => `
      <tr>
        <td class="mono">${esc(l.lease_id)}</td>
        <td><span class="pill">${esc(l.kind)} (P${esc(l.priority)})</span></td>
        <td>${esc(l.owner)}</td>
        <td><span class="pill ${pillClass(l.state)}">${esc(labelOf(LEASE_STATE_LABELS, l.state))}</span></td>
        <td class="mono">${l.t_ceil_mhz ? `${l.t_ceil_mhz} MHz (${l.t_ceil_restored ? "已恢复" : "生效中"})` : "默认"}</td>
        <td>${["active", "preempting"].includes(l.state) ? `<button class="btn btn-sm danger" type="button" data-lease-release="${esc(l.lease_id)}">释放</button>` : `<span class="mono muted">${fmtTs(l.released_ts)}</span>`}</td>
      </tr>`).join("");

    const aRows = (state.audit || []).slice(0, 40).map((a) => `
      <tr>
        <td class="mono muted">${fmtTs(a.ts)}</td>
        <td>${esc(a.actor)}</td>
        <td class="mono">${esc(a.action)}</td>
        <td class="mono">${esc(a.resource_kind)}:${esc(a.resource_id)}</td>
        <td><span class="pill ${pillClass(a.outcome)}">${esc(a.outcome)}</span></td>
      </tr>`).join("");

    const viewEl = $("#view-ops");
    viewEl.innerHTML = `
      ${diskCard}
      <div class="card">
        <div class="card-head">
          <div class="card-head-left">
            <h2>GPU 租约管理</h2>
            ${leaseStatusPill}
          </div>
        </div>
        <details class="collapsible" id="det-manual-lease" ${openAttr("det-manual-lease")} style="margin-bottom:12px">
          <summary>手动申请租约（高级）</summary>
          <div class="collapsible-body">
            <form id="form-lease" class="form-grid">
              <div class="field"><label>类型</label>
                <select name="kind">
                  <option value="GATE_WINDOW">GATE_WINDOW (P60)</option>
                  <option value="OPERATOR_SWITCH">OPERATOR_SWITCH (P80)</option>
                  <option value="PACK_BUILD">PACK_BUILD (P40)</option>
                  <option value="IDLE_EVOLUTION">IDLE_EVOLUTION (P20)</option>
                </select>
              </div>
              <div class="field"><label>持有者</label><input name="owner" value="operator" required></div>
              <div class="field"><label>原因</label><input name="reason" value="手动维护" required></div>
              <div class="field"><label>温控上限 MHz (2000-2418)</label><input name="t_ceil_mhz" type="number" min="2000" max="2418" placeholder="可选"></div>
              <div class="field" style="align-self:end"><button class="btn primary" type="submit">申请租约</button></div>
            </form>
          </div>
        </details>
        <div class="table-wrap">
          <table>
            <thead><tr><th>租约 ID</th><th>类型</th><th>持有者</th><th>状态</th><th>温控上限</th><th>操作 / 结束时间</th></tr></thead>
            <tbody>${lRows || '<tr><td colspan="6" class="muted">暂无租约记录</td></tr>'}</tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head"><h2>操作审计日志</h2></div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>时间</th><th>操作者</th><th>动作</th><th>资源</th><th>结果</th></tr></thead>
            <tbody>${aRows || '<tr><td colspan="5" class="muted">暂无审计记录</td></tr>'}</tbody>
          </table>
        </div>
      </div>`;
    bindCollapsibles(viewEl);
    bindOpsActions();
  }

  // ==================== Actions ====================

  async function activateRecipe(rid, btn, displayLabel, aliasName) {
    if (!rid || state.switchInFlight) return;
    const ov = state.overview || {};
    if ((ov.active_jobs || []).some((j) => j.kind === "recipe_switch" || j.kind === "kv_maintenance_restart")) {
      toast("当前已有模型切换或重启任务进行中", "warn");
      return;
    }
    const alias = String(aliasName || "").trim();
    const isSameRunningAlias = Boolean(alias && rid === ov.active_recipe_id);
    if (!isSameRunningAlias) {
      const target = (ov.recipes || []).find((r) => r.recipe_id === rid);
      if (target && target.admission && target.admission.admitted === false) {
        toast("该配方超出单卡内存上限，暂不可切换", "err");
        return;
      }
      const typical = target && target.deploy && Number(target.deploy.typical_start_s);
      const eta = Number.isFinite(typical) && typical > 0 ? `约 ${Math.round(typical)} 秒` : "约 45–90 秒";
      const name = displayLabel && displayLabel !== rid ? `${displayLabel} (${rid})` : rid;
      if (!confirm(`确认切换到模型 ${name}？切换期间服务预计中断 ${eta}。`)) return;
    }

    const isQuick = Boolean(btn && btn.classList.contains("quick-btn"));
    const prevHtml = isQuick ? btn.innerHTML : "";
    const prevMinW = isQuick ? btn.style.minWidth : "";
    const siblings = isQuick
      ? Array.from(document.querySelectorAll("#view-overview .quick-btn")).filter((b) => b !== btn)
      : [];
    const prevSiblingDisabled = new Map(siblings.map((b) => [b, b.disabled]));
    if (isQuick) {
      const w = btn.getBoundingClientRect().width;
      if (w > 0) btn.style.minWidth = `${Math.ceil(w)}px`;
      btn.classList.add("is-switching");
      const sub = btn.querySelector(".qb-sub");
      if (sub) sub.textContent = isSameRunningAlias ? "正在切换选中…" : "正在提交切换…";
      siblings.forEach((b) => { b.disabled = true; });
    }
    state.switchInFlight = true;
    try {
      await withBusy(btn, isQuick ? null : "切换中…", async () => {
        try {
          if (isSameRunningAlias) {
            const res = await apiWrite("PUT", `/api/aliases/${encodeURIComponent(alias)}`, { recipe_id: rid, actor: "studio", activate: true });
            toast(res.job ? `已提交切换任务 ${res.job.job_id}` : `已切换为 ${alias}（共用当前运行中的 ${rid}，无需重启）`, "ok");
            if (res.job) state.selectedJobId = res.job.job_id;
            await refreshAll({ forceRender: true });
            return;
          }
          const body = alias ? { actor: "studio", alias } : { actor: "studio" };
          const res = await apiWrite("POST", `/api/recipes/${encodeURIComponent(rid)}/activate`, body);
          toast(`已提交切换任务 ${res.job.job_id}`, "ok");
          state.selectedJobId = res.job.job_id;
          await refreshAll({ forceRender: true });
        } catch (err) {
          if (String(err.message).includes("in flight")) {
            if (confirm("当前有请求正在处理中，是否强制切换模型？")) {
              try {
                const res = isSameRunningAlias
                  ? await apiWrite("PUT", `/api/aliases/${encodeURIComponent(alias)}`, { recipe_id: rid, actor: "studio", activate: true, force: true })
                  : await apiWrite("POST", `/api/recipes/${encodeURIComponent(rid)}/activate`, alias ? { actor: "studio", alias, force: true } : { actor: "studio", force: true });
                toast(res.job ? `已强制提交切换任务 ${res.job.job_id}` : `已切换为 ${alias}（无需重启）`, "warn");
                if (res.job) state.selectedJobId = res.job.job_id;
                await refreshAll({ forceRender: true });
              } catch (e2) { toast(`切换失败: ${e2.message}`, "err"); }
            }
          } else {
            toast(`切换失败: ${err.message}`, "err");
          }
        }
      });
    } finally {
      state.switchInFlight = false;
      if (isQuick) {
        siblings.forEach((b) => {
          if (b.isConnected) b.disabled = Boolean(prevSiblingDisabled.get(b));
        });
        if (btn.isConnected) {
          btn.classList.remove("is-switching");
          btn.style.minWidth = prevMinW;
          btn.innerHTML = prevHtml;
        }
      }
    }
  }

  function bindOverviewActions() {
    document.querySelectorAll("#view-overview [data-activate]").forEach((btn) => {
      btn.onclick = () => {
        if (btn.disabled || btn.classList.contains("is-active")) return;
        activateRecipe(btn.dataset.activate, btn, btn.dataset.label || "", btn.dataset.alias || "");
      };
    });
    const viewJobBtn = $("#btn-view-transition-job");
    if (viewJobBtn) {
      viewJobBtn.onclick = () => {
        if (viewJobBtn.dataset.jobId) state.selectedJobId = viewJobBtn.dataset.jobId;
        switchView("jobs");
      };
    }
    const mapBtn = $("#btn-open-alias-map");
    if (mapBtn) {
      mapBtn.onclick = () => {
        state.modelsTab = "installed";
        switchView("models");
        window.scrollTo({ top: 0, behavior: "smooth" });
      };
    }
    const kvRestartBtn = $("#btn-kv-maint-restart");
    if (kvRestartBtn) {
      kvRestartBtn.onclick = () => withBusy(kvRestartBtn, "提交中…", async () => {
        if (!confirm("确认保留上下文重启当前服务？预计中断约 45 秒。")) return;
        try {
          const res = await apiWrite("POST", "/api/kv-cache/maintenance-restart", { actor: "studio" });
          toast(`已提交重启任务 ${res.job.job_id}`, "ok");
          state.selectedJobId = res.job.job_id;
          await refreshAll({ forceRender: true });
        } catch (err) {
          if (String(err.message).includes("in flight")) {
            if (confirm("当前有请求正在处理中，是否强制中断并重启？")) {
              try {
                const res = await apiWrite("POST", "/api/kv-cache/maintenance-restart", { actor: "studio", force: true });
                toast(`已强制提交重启任务 ${res.job.job_id}`, "warn");
                state.selectedJobId = res.job.job_id;
                await refreshAll({ forceRender: true });
              } catch (e2) { toast(`重启失败: ${e2.message}`, "err"); }
            }
          } else {
            toast(`重启失败: ${err.message}`, "err");
          }
        }
      });
    }
    const kvCleanupBtn = $("#btn-kv-cleanup");
    if (kvCleanupBtn) {
      kvCleanupBtn.onclick = () => withBusy(kvCleanupBtn, "清理中…", async () => {
        const kv = (state.overview && state.overview.kv_cache) || {};
        if (!confirm(`确认清理 ${fmtDisk(kv.stale_disk_gib_cluster || 0)} 无索引缓存？当前配方和已有索引的缓存会保留。`)) return;
        try {
          const res = await apiWrite("POST", "/api/kv-cache/cleanup", { actor: "studio" });
          toast(`已清理 ${(res.removed_bindings || []).length} 个旧目录，释放 ${fmtDisk(res.freed_gib || 0)}`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`清理失败: ${e.message}`, "err"); }
      });
    }
    const kvRefreshBtn = $("#btn-kv-refresh");
    if (kvRefreshBtn) {
      kvRefreshBtn.onclick = () => withBusy(kvRefreshBtn, "刷新中…", async () => {
        try {
          const res = await apiGet("/api/kv-cache?refresh=1");
          if (state.overview) state.overview.kv_cache = res.kv_cache;
          renderOverview();
          toast("已刷新 KV 缓存状态", "ok");
        } catch (e) { toast(`刷新失败: ${e.message}`, "err"); }
      });
    }
    document.querySelectorAll("[data-range]").forEach((btn) => {
      btn.onclick = () => {
        state.rangeHours = Number(btn.dataset.range);
        renderOverview();
      };
    });
    const toggleChartsBtn = $("#btn-toggle-charts");
    if (toggleChartsBtn) {
      toggleChartsBtn.onclick = () => {
        state.showAllCharts = !state.showAllCharts;
        renderOverview();
      };
    }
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
      let composing = false;
      search.addEventListener("compositionstart", () => { composing = true; });
      search.addEventListener("compositionend", () => {
        composing = false;
        state.modelSearch = search.value;
        updateInstalledModelRows();
      });
      search.addEventListener("input", () => {
        if (composing) return;
        state.modelSearch = search.value;
        updateInstalledModelRows();
      });
    }

    const installedTbody = $("#models-installed-tbody");
    if (installedTbody) {
      installedTbody.onclick = (ev) => {
        const toggleBtn = ev.target.closest("[data-toggle-model]");
        if (toggleBtn) {
          const rid = toggleBtn.dataset.toggleModel;
          state.expandedModelId = state.expandedModelId === rid ? null : rid;
          updateInstalledModelRows();
          return;
        }
        const actBtn = ev.target.closest("[data-activate]");
        if (actBtn && !actBtn.disabled) {
          activateRecipe(actBtn.dataset.activate, actBtn);
        }
      };
    }

    document.querySelectorAll("[data-copy-alias]").forEach((btn) => {
      btn.onclick = async () => {
        const ok = await copyText(btn.dataset.copyAlias);
        toast(ok ? `已复制别名: ${btn.dataset.copyAlias}` : "复制失败", ok ? "ok" : "err");
      };
    });
    document.querySelectorAll("[data-alias-select]").forEach((sel) => {
      sel.onchange = () => { state.dirtyAliases[sel.dataset.aliasSelect] = sel.value; };
    });
    document.querySelectorAll("[data-alias-save]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "保存中…", async () => {
        const alias = btn.dataset.aliasSave;
        const sel = document.querySelector(`[data-alias-select="${CSS.escape(alias)}"]`);
        if (!sel) return;
        try {
          await apiWrite("PUT", `/api/aliases/${encodeURIComponent(alias)}`, { recipe_id: sel.value, actor: "studio", activate: false });
          delete state.dirtyAliases[alias];
          toast(`已更新映射 ${alias} → ${sel.value}`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`保存失败: ${e.message}`, "err"); }
      });
    });
    document.querySelectorAll("[data-alias-activate]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "切换中…", async () => {
        const alias = btn.dataset.aliasActivate;
        const sel = document.querySelector(`[data-alias-select="${CSS.escape(alias)}"]`);
        if (!sel) return;
        try {
          const res = await apiWrite("PUT", `/api/aliases/${encodeURIComponent(alias)}`, { recipe_id: sel.value, actor: "studio", activate: true });
          delete state.dirtyAliases[alias];
          toast(res.job ? `已映射并提交切换 (${res.job.job_id})` : `已切换为 ${alias} → ${sel.value}（目标已在线，无需重启）`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) {
          if (String(e.message).includes("in flight")) {
            if (confirm("当前有请求正在处理中，是否强制切换？")) {
              try {
                const res = await apiWrite("PUT", `/api/aliases/${encodeURIComponent(alias)}`, { recipe_id: sel.value, actor: "studio", activate: true, force: true });
                delete state.dirtyAliases[alias];
                toast(res.job ? `已强制提交切换 (${res.job.job_id})` : `已映射 ${alias} → ${sel.value}`, "warn");
                await refreshAll({ forceRender: true });
              } catch (e2) { toast(`切换失败: ${e2.message}`, "err"); }
            }
          } else {
            toast(`切换失败: ${e.message}`, "err");
          }
        }
      });
    });
    document.querySelectorAll("[data-alias-del]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "…", async () => {
        const alias = btn.dataset.aliasDel;
        if (!confirm(`确认删除别名 "${alias}"？`)) return;
        try {
          await apiWrite("DELETE", `/api/aliases/${encodeURIComponent(alias)}`, { actor: "studio" });
          delete state.dirtyAliases[alias];
          toast(`已删除别名 ${alias}`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`删除失败: ${e.message}`, "err"); }
      });
    });

    const addAliasForm = $("#form-add-alias");
    if (addAliasForm) {
      addAliasForm.onsubmit = async (ev) => {
        ev.preventDefault();
        const btn = addAliasForm.querySelector("[type='submit']");
        await withBusy(btn, "保存中…", async () => {
          const fd = new FormData(addAliasForm);
          const aliasVal = String(fd.get("alias") || "").trim();
          try {
            await apiWrite("POST", "/api/aliases", {
              alias: aliasVal,
              recipe_id: String(fd.get("recipe_id") || "").trim(),
              description: String(fd.get("description") || "").trim(),
              actor: "studio",
            });
            delete state.dirtyAliases[aliasVal];
            state.openDetails.delete("det-add-alias");
            toast(`已保存别名 ${aliasVal}`, "ok");
            await refreshAll({ forceRender: true });
          } catch (e) { toast(`保存失败: ${e.message}`, "err"); }
        });
      };
    }

    document.querySelectorAll("[data-verify-art]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "校验中…", async () => {
        try {
          await apiWrite("POST", `/api/artifacts/${encodeURIComponent(btn.dataset.verifyArt)}/verify`, { observed_sha256: btn.dataset.sha });
          toast(`校验通过: ${btn.dataset.verifyArt}`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`校验失败: ${e.message}`, "err"); }
      });
    });

    const exlLocal = $("#form-exl3-local");
    if (exlLocal) {
      exlLocal.onsubmit = async (ev) => {
        ev.preventDefault();
        const btn = exlLocal.querySelector("[type='submit']");
        await withBusy(btn, "检查中…", async () => {
          const fd = new FormData(exlLocal);
          try {
            const r = await apiWrite("POST", "/api/exl3/inspect", { checkpoint_dir: fd.get("checkpoint_dir") });
            state.exl3InspectResult = r.inspection;
            renderModels();
          } catch (e) { toast(e.message, "err"); }
        });
      };
      const packBtn = $("#btn-exl3-pack");
      if (packBtn) {
        packBtn.onclick = () => withBusy(packBtn, "提交中…", async () => {
          const dir = exlLocal.querySelector("input[name='checkpoint_dir']").value.trim();
          if (!dir) { toast("请先填写本地权重目录", "warn"); return; }
          try {
            const r = await apiWrite("POST", "/api/exl3/pack", { checkpoint_dir: dir, actor: "studio" });
            toast(`已提交 TP4 打包任务: ${r.job.job_id}`, "ok");
            await refreshAll({ forceRender: true });
          } catch (e) { toast(e.message, "err"); }
        });
      }
    }

    const exlForm = $("#form-exl3-est");
    if (exlForm) {
      exlForm.onsubmit = async (ev) => {
        ev.preventDefault();
        const btn = exlForm.querySelector("[type='submit']");
        await withBusy(btn, "估算中…", async () => {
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
          } catch (e) { toast(e.message, "err"); }
        });
      };
    }

    const dlForm = $("#form-download");
    if (dlForm) {
      dlForm.onsubmit = async (ev) => {
        ev.preventDefault();
        const btn = dlForm.querySelector("[type='submit']");
        const fd = new FormData(dlForm);
        const dryRun = Boolean(dlForm.querySelector("input[name='dry_run']") && dlForm.querySelector("input[name='dry_run']").checked);
        const localPath = String(fd.get("local_path") || "").trim();
        if (!dryRun && !localPath) {
          toast("实际下载需要填写本地路径", "warn");
          return;
        }
        await withBusy(btn, "提交中…", async () => {
          try {
            const r = await apiWrite("POST", "/api/artifacts/download", {
              source_uri: fd.get("source_uri"),
              revision: fd.get("revision"),
              artifact_kind: fd.get("artifact_kind"),
              local_path: localPath || null,
              name: String(fd.get("name") || "").trim() || fd.get("source_uri"),
              dry_run: dryRun,
            });
            toast(dryRun ? `已提交预检注册任务: ${r.job.job_id}` : `已提交下载任务: ${r.job.job_id}`, "ok");
            await refreshAll({ forceRender: true });
          } catch (e) { toast(`提交失败: ${e.message}`, "err"); }
        });
      };
    }
  }

  function bindUsageActions() {
    document.querySelectorAll("[data-copy-url]").forEach((btn) => {
      btn.onclick = async () => {
        const ok = await copyText(btn.dataset.copyUrl);
        toast(ok ? `已复制 ${btn.dataset.copyUrl}` : "复制失败", ok ? "ok" : "err");
      };
    });
    document.querySelectorAll("[data-usage-tab]").forEach((btn) => {
      btn.onclick = async () => {
        state.usageTab = btn.dataset.usageTab;
        if (state.usageTab === "analytics" && !state.usage) {
          await loadUsage();
        } else if (state.usageTab === "tenants" && !state.tenants) {
          await loadTenants();
        }
        renderUsage();
      };
    });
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

    // Tenants tab actions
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
          toast(copied ? "已生成并复制密钥（请及时保存）" : "已生成密钥，请点击复制保存", "ok");
        };
      }
      const copyBtn = $("#btn-copy-token");
      if (copyBtn) {
        copyBtn.onclick = async () => {
          const inp = $("#input-tenant-token");
          const val = inp ? inp.value.trim() : "";
          if (!val) { toast("请先生成或输入密钥", "warn"); return; }
          const ok = await copyText(val);
          toast(ok ? "已复制 API 密钥" : "复制失败", ok ? "ok" : "err");
        };
      }
      tform.onsubmit = async (ev) => {
        ev.preventDefault();
        const btn = tform.querySelector("[type='submit']");
        await withBusy(btn, "创建中…", async () => {
          const fd = new FormData(tform);
          try {
            await apiWrite("POST", "/api/tenants", {
              tenant_id: fd.get("tenant_id"),
              label: fd.get("label"),
              raw_token: fd.get("raw_token"),
              learning_mode: fd.get("learning_mode"),
            });
            state.draftTenant = { tenant_id: "", label: "", raw_token: "", learning_mode: "isolated" };
            toast(`已创建租户 ${fd.get("tenant_id")}`, "ok");
            await refreshAll({ forceRender: true });
          } catch (e) { toast(`创建失败: ${e.message}`, "err"); }
        });
      };
    }
    document.querySelectorAll("[data-tenant-usage]").forEach((btn) => {
      btn.onclick = async () => {
        state.usageTenant = btn.dataset.tenantUsage;
        state.expandedUsageTenant = btn.dataset.tenantUsage;
        state.usageTab = "analytics";
        await loadUsage();
        renderUsage();
      };
    });
    document.querySelectorAll("[data-tenant-evo]").forEach((btn) => {
      btn.onclick = () => {
        state.evoTenant = btn.dataset.tenantEvo;
        switchView("evolution");
      };
    });
    document.querySelectorAll("[data-tenant-mode]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "切换中…", async () => {
        try {
          await apiWrite("PUT", `/api/tenants/${encodeURIComponent(btn.dataset.tenantMode)}`, { learning_mode: btn.dataset.nextMode });
          toast(`已将 ${btn.dataset.tenantMode} 切换为 ${labelOf(LEARN_MODE_LABELS, btn.dataset.nextMode)}`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`切换失败: ${e.message}`, "err"); }
      });
    });

    // Pricing tab actions
    document.querySelectorAll("[data-price-key]").forEach((inp) => {
      inp.oninput = () => { state.dirtyPricing = true; };
    });
    const cnyInput = $("#input-cny-rate");
    if (cnyInput) cnyInput.oninput = () => { state.dirtyPricing = true; };

    const savePriceBtn = $("#btn-save-pricing");
    if (savePriceBtn) {
      savePriceBtn.onclick = () => withBusy(savePriceBtn, "保存中…", async () => {
        const updates = {};
        let invalidMsg = null;
        document.querySelectorAll("[data-price-key]").forEach((inp) => {
          if (invalidMsg) return;
          const k = inp.dataset.priceKey;
          const f = inp.dataset.priceField;
          const raw = String(inp.value == null ? "" : inp.value).trim();
          const num = Number(raw);
          if (raw === "" || !Number.isFinite(num) || num < 0) {
            invalidMsg = `${k} 单价无效，请输入 ≥ 0 的数字`;
            return;
          }
          updates[k] = updates[k] || {};
          updates[k][f] = num;
        });
        if (invalidMsg) { toast(invalidMsg, "warn"); return; }
        const cnyInp = $("#input-cny-rate");
        let cny = undefined;
        if (cnyInp) {
          const rawCny = String(cnyInp.value == null ? "" : cnyInp.value).trim();
          cny = Number(rawCny);
          if (rawCny === "" || !Number.isFinite(cny) || cny <= 0 || cny > 1000) {
            toast("汇率无效，请输入 0 到 1000 之间的数字", "warn");
            return;
          }
        }
        try {
          await apiWrite("PUT", "/api/pricing", { pricing: updates, cny_rate: cny, actor: "studio" });
          state.dirtyPricing = false;
          state.usage = null;
          toast("已保存计费基准", "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`保存失败: ${e.message}`, "err"); }
      });
    }
    const resetPriceBtn = $("#btn-reset-pricing");
    if (resetPriceBtn) {
      resetPriceBtn.onclick = () => withBusy(resetPriceBtn, "重置中…", async () => {
        if (!confirm("确认将所有单价恢复为官方默认值？")) return;
        try {
          await apiWrite("POST", "/api/pricing/reset", { actor: "studio" });
          state.dirtyPricing = false;
          state.usage = null;
          toast("已恢复默认计费基准", "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`恢复失败: ${e.message}`, "err"); }
      });
    }
  }

  function bindJobsActions() {
    document.querySelectorAll("[data-jobs-filter]").forEach((btn) => {
      btn.onclick = () => {
        state.jobsFilter = btn.dataset.jobsFilter;
        renderJobs();
      };
    });
    document.querySelectorAll("[data-job-log]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "加载…", async () => {
        state.selectedJobId = btn.dataset.jobLog;
        await loadJobLog();
        renderJobs();
      });
    });
    document.querySelectorAll("[data-job-cancel]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "取消中…", async () => {
        if (!confirm(`确认取消任务 ${btn.dataset.jobCancel}？`)) return;
        try {
          await apiWrite("POST", `/api/jobs/${encodeURIComponent(btn.dataset.jobCancel)}/cancel`, {});
          toast(`已取消任务 ${btn.dataset.jobCancel}`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`取消失败: ${e.message}`, "err"); }
      });
    });
    document.querySelectorAll("[data-gate-approve]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "批准中…", async () => {
        try {
          await apiWrite("POST", `/api/gates/${encodeURIComponent(btn.dataset.gateApprove)}/approve`, { actor: "operator" });
          toast(`已批准门禁 ${btn.dataset.gateApprove}`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`批准失败: ${e.message}`, "err"); }
      });
    });
    const refBtn = $("#btn-refresh-log");
    if (refBtn) {
      refBtn.onclick = () => withBusy(refBtn, "刷新中…", async () => {
        await loadJobLog();
        renderJobs();
      });
    }
    const closeBtn = $("#btn-close-log");
    if (closeBtn) {
      closeBtn.onclick = () => {
        state.selectedJobId = null;
        state.jobLogText = "";
        renderJobs();
      };
    }
  }

  function bindEvolutionActions() {
    const evo = state.evolution || {};
    const activeFamily = evo.model_family || evo.active_model_family || "ergo";
    const activeTenant = evo.tenant_id || "shared";
    const memCfg = (evo.memories && evo.memories.config) || {};
    const tenants = evo.tenants || [];
    const selectedTenantObj = tenants.find((t) => t.tenant_id === activeTenant) || null;

    document.querySelectorAll("[data-evo-tab]").forEach((btn) => {
      btn.onclick = () => {
        state.evoTab = btn.dataset.evoTab;
        renderEvolution();
      };
    });

    const manageBtn = $("#btn-evo-manage-tenants");
    if (manageBtn) {
      manageBtn.onclick = () => {
        state.usageTab = "tenants";
        switchView("usage");
      };
    }

    const famSel = $("#sel-evo-family");
    if (famSel) {
      famSel.onchange = async () => {
        state.evoFamily = famSel.value;
        state.routerPlan = null;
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

    // Playbook + RSI
    const btnMemEn = $("#btn-mem-toggle-enabled");
    if (btnMemEn) {
      btnMemEn.onclick = () => withBusy(btnMemEn, "处理中…", async () => {
        try {
          await apiWrite("PUT", "/api/memories/config", { tenant_id: activeTenant, enabled: !memCfg.enabled, actor: "studio" });
          toast(!memCfg.enabled ? "已启用 Playbook" : "已暂停 Playbook", "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(e.message, "err"); }
      });
    }
    const btnMemEx = $("#btn-mem-toggle-extract");
    if (btnMemEx) {
      btnMemEx.onclick = () => withBusy(btnMemEx, "处理中…", async () => {
        try {
          await apiWrite("PUT", "/api/memories/config", { tenant_id: activeTenant, auto_extract: !memCfg.auto_extract, actor: "studio" });
          toast(!memCfg.auto_extract ? "已开启自动提炼" : "已关闭自动提炼", "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(e.message, "err"); }
      });
    }
    const runRsiBtn = $("#btn-run-rsi");
    if (runRsiBtn) {
      runRsiBtn.onclick = () => withBusy(runRsiBtn, "复盘中…", async () => {
        try {
          const res = await apiWrite("POST", "/api/evolution/rsi/run", { tenant_id: activeTenant, actor: "studio" });
          const r = res.rsi || {};
          toast(`复盘完成：分析 ${r.trajectories_total || 0} 条对话，新增 ${r.proposals_created || 0} 条待审规则`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`复盘失败: ${e.message}`, "err"); }
      });
    }
    const pruneRsiBtn = $("#btn-rsi-prune");
    if (pruneRsiBtn) {
      pruneRsiBtn.onclick = () => withBusy(pruneRsiBtn, "清理中…", async () => {
        const effScope = (selectedTenantObj && selectedTenantObj.learning_mode === "shared") ? "shared" : activeTenant;
        if (!confirm(`确认停用 ${effScope} 超过 30 天未命中的规则？`)) return;
        try {
          const res = await apiWrite("POST", "/api/evolution/rsi/prune-stale", { tenant_id: activeTenant, min_age_days: 30, actor: "studio" });
          const pr = res.pruned || {};
          toast(`已停用 ${pr.disabled_count || 0} 条过期规则`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`清理失败: ${e.message}`, "err"); }
      });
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
        const btn = mform.querySelector("[type='submit']");
        await withBusy(btn, "添加中…", async () => {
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
            state.openDetails.delete("det-add-memory");
            toast("已添加规则，新会话自动生效", "ok");
            await refreshAll({ forceRender: true });
          } catch (e) { toast(`添加失败: ${e.message}`, "err"); }
        });
      };
    }

    document.querySelectorAll("[data-mem-status]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "处理中…", async () => {
        try {
          await apiWrite("PUT", `/api/memories/${encodeURIComponent(btn.dataset.memStatus)}`, {
            status: btn.dataset.nextStatus,
            actor: "studio",
          });
          toast(btn.dataset.nextStatus === "active" ? "已批准并启用规则" : "已暂停规则", "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(e.message, "err"); }
      });
    });
    document.querySelectorAll("[data-mem-del]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "删除中…", async () => {
        if (!confirm("确认删除该条规则？")) return;
        try {
          await apiWrite("DELETE", `/api/memories/${encodeURIComponent(btn.dataset.memDel)}`, { actor: "studio" });
          toast("已删除规则", "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(e.message, "err"); }
      });
    });

    // Lossless Accel
    document.querySelectorAll("[data-rt-unload]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "回滚中…", async () => {
        const tid = btn.dataset.rtUnload;
        if (!confirm(`确认将租户 ${tid} 的适配器回滚至基座？`)) return;
        try {
          await apiWrite("POST", "/api/evolution/runtime-adapters/unload", { tenant_id: tid, actor: "studio" });
          toast(`已将租户 ${tid} 回滚至基座`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`回滚失败: ${e.message}`, "err"); }
      });
    });

    const pform = $("#form-evo-policy");
    if (pform) {
      pform.querySelectorAll("input, select").forEach((el) => {
        el.oninput = () => { state.dirtyEvoPolicy = true; };
        el.onchange = () => { state.dirtyEvoPolicy = true; };
      });
      pform.onsubmit = async (ev) => {
        ev.preventDefault();
        const btn = pform.querySelector("[type='submit']");
        await withBusy(btn, "保存中…", async () => {
          const fd = new FormData(pform);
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
            toast("已保存调度参数", "ok");
            await refreshAll({ forceRender: true });
          } catch (e) { toast(`保存失败: ${e.message}`, "err"); }
        });
      };
    }

    const tickBtn = $("#btn-evo-tick");
    if (tickBtn) {
      tickBtn.onclick = () => withBusy(tickBtn, "检查中…", async () => {
        try {
          const r = await apiWrite("POST", "/api/evolution/tick", {});
          toast(`调度检查完成：触发 ${(r.actions || []).length} 项动作`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(e.message, "err"); }
      });
    }
    const trigBtn = $("#btn-evo-trigger");
    if (trigBtn) {
      trigBtn.onclick = () => withBusy(trigBtn, "提交中…", async () => {
        try {
          const r = await apiWrite("POST", "/api/evolution/cycle", { force: true, tenant_id: activeTenant, model_family: activeFamily });
          toast(`已启动训练周期 ${r.run.run_id}`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`启动失败: ${e.message}`, "err"); }
      });
    }
    document.querySelectorAll("[data-evo-promote]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "发布中…", async () => {
        if (!confirm(`确认发布训练记录 ${btn.dataset.evoPromote}？`)) return;
        try {
          await apiWrite("POST", `/api/evolution/runs/${encodeURIComponent(btn.dataset.evoPromote)}/promote`, { actor: "operator" });
          toast(`已发布 ${btn.dataset.evoPromote}`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`发布失败: ${e.message}`, "err"); }
      });
    });
    document.querySelectorAll("[data-wd-rollback]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "回滚中…", async () => {
        if (!confirm(`确认回滚灰度监控 ${btn.dataset.wdRollback}？`)) return;
        try {
          await apiWrite("POST", `/api/evolution/watchdogs/${encodeURIComponent(btn.dataset.wdRollback)}/rollback`, { reason: "manual studio rollback" });
          toast(`已回滚 ${btn.dataset.wdRollback}`, "warn");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`回滚失败: ${e.message}`, "err"); }
      });
    });

    // MoE Mixed-Precision
    const pollRouterBtn = $("#btn-router-poll");
    if (pollRouterBtn) {
      pollRouterBtn.onclick = () => withBusy(pollRouterBtn, "采集中…", async () => {
        try {
          const res = await apiWrite("POST", "/api/router-stats/poll", {});
          const st = res.poll || {};
          toast(st.supported ? `采集完成（增量命中 ${st.delta_hits || 0}）` : `引擎未返回路由统计 (${st.error || "不支持"})`, st.supported ? "ok" : "warn");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`采集失败: ${e.message}`, "err"); }
      });
    }
    const planRouterBtn = $("#btn-router-plan");
    if (planRouterBtn) {
      planRouterBtn.onclick = () => withBusy(planRouterBtn, "生成中…", async () => {
        try {
          const res = await apiGet(`/api/router-stats/plan?model_family=${encodeURIComponent(activeFamily)}`);
          state.routerPlan = res.plan || null;
          renderEvolution();
          toast("位宽方案预览已生成", "ok");
        } catch (e) { toast(`生成失败: ${e.message}`, "err"); }
      });
    }
    const closePlanBtn = $("#btn-close-router-plan");
    if (closePlanBtn) {
      closePlanBtn.onclick = () => {
        state.routerPlan = null;
        renderEvolution();
      };
    }
    const copyPlanBtn = $("#btn-copy-router-plan");
    if (copyPlanBtn) {
      copyPlanBtn.onclick = async () => {
        if (!state.routerPlan) return;
        const payload = state.routerPlan.expert_bits || state.routerPlan;
        const ok = await copyText(JSON.stringify(payload, null, 2));
        toast(ok ? "已复制位宽方案 JSON" : "复制失败", ok ? "ok" : "err");
      };
    }
  }

  function bindOpsActions() {
    document.querySelectorAll("[data-disk-level]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "设置中…", async () => {
        try {
          const r = await apiWrite("PUT", "/api/settings/disk", { level: btn.dataset.diskLevel, actor: "studio" });
          const lvl = r.disk_endurance.level;
          toast(`写入策略已切换为 ${(DISK_LEVELS[lvl] && DISK_LEVELS[lvl].label) || lvl}`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`设置失败: ${e.message}`, "err"); }
      });
    });
    const form = $("#form-lease");
    if (form) {
      form.onsubmit = async (ev) => {
        ev.preventDefault();
        const btn = form.querySelector("[type='submit']");
        await withBusy(btn, "申请中…", async () => {
          const fd = new FormData(form);
          const body = { kind: fd.get("kind"), owner: fd.get("owner"), reason: fd.get("reason") };
          if (fd.get("t_ceil_mhz")) body.t_ceil_mhz = Number(fd.get("t_ceil_mhz"));
          try {
            const r = await apiWrite("POST", "/api/leases/acquire", body);
            state.openDetails.delete("det-manual-lease");
            toast(`已获取租约 ${r.lease.lease_id}`, "ok");
            await refreshAll({ forceRender: true });
          } catch (e) { toast(`申请失败: ${e.message}`, "err"); }
        });
      };
    }
    document.querySelectorAll("[data-lease-release]").forEach((btn) => {
      btn.onclick = () => withBusy(btn, "释放中…", async () => {
        if (!confirm(`确认强制释放租约 ${btn.dataset.leaseRelease}？`)) return;
        try {
          await apiWrite("POST", `/api/leases/${encodeURIComponent(btn.dataset.leaseRelease)}/release`, { force: true });
          toast(`已释放租约 ${btn.dataset.leaseRelease}`, "ok");
          await refreshAll({ forceRender: true });
        } catch (e) { toast(`释放失败: ${e.message}`, "err"); }
      });
    });
  }

  // ==================== Data Fetching & Routing ====================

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

  async function loadTenants() {
    try {
      const r = await apiGet("/api/tenants");
      state.tenants = r.tenants || [];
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
    refreshAll({ forceRender: true });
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
    const activeView = state.view;
    try {
      const reqs = [apiGet("/api/overview")];
      const tags = ["overview"];

      if (activeView === "models") {
        reqs.push(apiGet("/api/artifacts"));
        tags.push("artifacts");
      } else if (activeView === "usage") {
        if (state.usageTab === "analytics") {
          const uqs = new URLSearchParams({ hours: String(state.usageHours), limit: "50" });
          if (state.usageTenant) uqs.set("tenant_id", state.usageTenant);
          if (state.usageRecipe) uqs.set("recipe_id", state.usageRecipe);
          reqs.push(apiGet(`/api/usage?${uqs.toString()}`));
          tags.push("usage");
        } else if (state.usageTab === "tenants") {
          reqs.push(apiGet("/api/tenants"));
          tags.push("tenants");
        }
      } else if (activeView === "jobs") {
        reqs.push(apiGet("/api/jobs?limit=50"), apiGet("/api/gates?limit=50"));
        tags.push("jobs", "gates");
      } else if (activeView === "evolution") {
        const eqs = new URLSearchParams();
        if (state.evoFamily) eqs.set("model_family", state.evoFamily);
        if (state.evoTenant) eqs.set("tenant_id", state.evoTenant);
        reqs.push(apiGet(eqs.toString() ? `/api/evolution?${eqs.toString()}` : "/api/evolution"));
        tags.push("evolution");
      } else if (activeView === "ops") {
        reqs.push(apiGet("/api/leases?limit=30"), apiGet("/api/audit?limit=60"));
        tags.push("leases", "audit");
      }

      const results = await Promise.all(reqs);
      results.forEach((res, i) => {
        const tag = tags[i];
        if (tag === "overview") {
          state.overview = res;
          if (Array.isArray(res.tenants)) state.tenants = res.tenants;
        } else if (tag === "artifacts") state.artifacts = res.artifacts || [];
        else if (tag === "usage") state.usage = res;
        else if (tag === "tenants") state.tenants = res.tenants || [];
        else if (tag === "jobs") state.jobs = res.jobs || [];
        else if (tag === "gates") state.gates = res.gates || [];
        else if (tag === "evolution") state.evolution = res;
        else if (tag === "leases") state.leases = res;
        else if (tag === "audit") state.audit = res.audit || [];
      });

      if (activeView === "jobs" && state.selectedJobId) {
        await loadJobLog();
      }
      renderHeader();

      if (state.view !== activeView) return;
      const hasDirtyView = (
        isUserEditingActiveView() ||
        Boolean(state.switchInFlight) ||
        Boolean($(`#view-${state.view} [data-busy="1"]`)) ||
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
    es.onopen = () => {
      dot.className = "dot ok";
      dot.title = "实时推送已连接";
    };
    es.onerror = () => {
      dot.className = "dot err";
      dot.title = "实时推送断开，正在重连";
    };
    let sseTimer = null;
    const onChange = () => {
      clearTimeout(sseTimer);
      sseTimer = setTimeout(() => refreshAll(), 250);
    };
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

  // ==================== Bootstrap ====================

  const toastEl = $("#toast");
  if (toastEl) {
    toastEl.onclick = () => {
      clearTimeout(toast._t);
      toastEl.classList.add("hidden");
    };
  }

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(resizeCharts, 200);
  });

  document.querySelectorAll("#nav-tabs .tab").forEach((btn) => {
    btn.onclick = () => switchView(btn.dataset.view);
  });

  refreshAll({ forceRender: true });
  connectSSE();
  setInterval(() => refreshAll(), 10000);
})();
