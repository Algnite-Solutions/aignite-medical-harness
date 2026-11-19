"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const ACTIVE = new Set(["preparing", "running", "cancelling", "finishing"]);
  const STATUS = {preparing: "准备中", running: "搜索中", cancelling: "停止中", finishing: "保存与空闲恢复", cancelled: "已停止", completed: "已完成", failed: "未完成", interrupted: "已中断"};
  const state = {config: null, cases: [], current: null, caseToken: 0, loading: false, submitting: false,
    run: null, active: null, events: [], seen: new Set(), checkpoints: new Map(), evaluations: new Map(),
    samples: new Map(), steps: new Map(), actions: new Map(), fullEvaluations: new Map(), fetchingEvaluations: new Set(), toolResults: new Map(), fetchingToolResults: new Set(), sequence: 0, selected: null, tab: "actions", initial: false,
    pollToken: 0, timer: null, lastSync: null, stage: "等待开始", requests: 0, modelPending: new Set(), followTarget: null, networkError: false, actionStep: 1};
  const el = (tag, cls = "", text = null) => { const n = document.createElement(tag); n.className = cls; if (text != null) n.textContent = String(text); return n; };
  const pretty = value => typeof value === "string" ? value : JSON.stringify(value, null, 2);
  const numeric = value => Number.isFinite(value) ? value.toFixed(3) : "—";
  const timeText = seconds => seconds < 60 ? `${Math.floor(seconds)}s` : seconds < 3600 ? `${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s` : `${Math.floor(seconds / 3600)}h ${Math.floor(seconds % 3600 / 60)}m`;
  function notice(text, failed = false) { $("notice").hidden = !text; $("notice-text").textContent = text; $("notice").classList.toggle("error", failed); }
  async function api(path, payload) {
    const controller = new AbortController(); const timer = setTimeout(() => controller.abort(), payload ? 60000 : 25000);
    try {
      const response = await fetch(path, {cache: "no-store", signal: controller.signal,
        ...(payload === undefined ? {} : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)})});
      const value = await response.json();
      if (!response.ok) throw new Error(value.error || `HTTP ${response.status}`);
      return value;
    } catch (error) { if (error.name === "AbortError") throw new Error("本地请求超时，请重新同步。"); throw error; }
    finally { clearTimeout(timer); }
  }
  function setupControls() {
    $("setup").disabled = !state.config;
    $("start").disabled = !state.current || state.loading || state.submitting || !!state.active;
    $("start").textContent = state.submitting ? "正在提交…" : state.loading ? "正在读取病例…" : state.active ? "搜索正在后台执行…" : "开始搜索 ↗";
    $("previous-case").disabled = state.loading || !state.current || state.current.number <= 1;
    $("next-case").disabled = state.loading || !state.current || state.current.number >= state.cases.length;
    const depth = Number($("depth").value);
    const selected = state.config?.metrics.find(m => m.id === $("metric").value);
    $("metric-description").textContent = depth === 0 ? "depth=0 为普通工具 Agent，不进行候选搜索与 metric 评分。" : selected?.description || "";
    $("depth-type").textContent = depth === 0 ? "普通 Agent" : depth === 1 ? "一步贪心" : `${depth} 步后选择`;
    $("depth-description").textContent = depth === 0 ? "直接执行 Agent，直到回答或用完步数。" : `每个候选最多前进 ${depth} 步，再比较末端分数；选中路径整段提交。提前作答时路径缩短。`;
    document.querySelectorAll("[data-depth]").forEach(n => n.classList.toggle("active", Number(n.dataset.depth) === depth));
    const candidates = Number($("candidates").value), samples = Number($("eval-samples").value);
    const paths = depth > 1 ? Number($("rollouts").value) : 1;
    $("budget-summary").textContent = `${candidates} 候选 · 每末端 ${samples} 个方案`;
    if (!state.run) $("run-caption").textContent = depth === 0 ? "新搜索 · 普通工具 Agent · 不进行评分采样" : `新搜索 · ${selected?.label || "请选择 Metric"} · depth ${depth} · ${candidates} 候选 × 每状态 ${samples} 个评分方案`;
    $("scoring-cost").textContent = depth === 0 ? "普通 Agent 不生成评分方案。" : `起始状态单独采样 ${samples} 个方案；每轮最多 ${candidates} × ${paths} × ${samples} = ${candidates * paths * samples} 次完整方案评分，另加 Agent 与工具请求。提前结束可能减少；Oracle 终态直接评分实际答案。`;
    $("semantic-floor-field").hidden = $("metric").value !== "semantic_concentration";
    $("setup-note").textContent = state.run?.batch_progress || (state.loading ? "正在读取选中病例的本地记录…" : state.active ? "当前运行使用启动时的配置；可浏览其他病例与调整下次配置。" : "Agent 通过本地 FHIR 工具完成任务；POST 为官方模拟环境。");
    $("stop").disabled = !state.run || state.run.read_only || !ACTIVE.has(state.run.status) || ["cancelling", "finishing"].includes(state.run.status);
    $("view-active").hidden = !state.active || state.run?.id === state.active;
    $("export").hidden = !state.run || ACTIVE.has(state.run.status);
    if (state.run) $("export").href = `/api/medagentbench-search/search/runs/${encodeURIComponent(state.run.id)}/export`;
  }
  function caseOptions() {
    const query = $("case-search").value.trim().toLowerCase();
    const rows = state.cases.filter(c => !query || `${c.number} ${c.id} ${c.title} ${c.search_text || ""}`.toLowerCase().includes(query));
    const options = rows.map(c => { const n = el("option", "", `${String(c.number).padStart(3, "0")} · ${c.title}`); n.value = c.id; n.selected = c.id === state.current?.id; return n; });
    if (!rows.some(c => c.id === state.current?.id)) { const n = el("option", "", rows.length ? "选择搜索结果…" : "没有匹配病例"); n.value = ""; n.selected = true; options.unshift(n); }
    $("case-select").replaceChildren(...options);
  }
  async function selectCase(id) {
    if (!id) return;
    const token = ++state.caseToken; state.loading = true; setupControls();
    try {
      const c = await api(`/api/medagentbench-search/search/cases/${encodeURIComponent(id)}`);
      if (token !== state.caseToken) return;
      state.current = c; $("clinical-history").textContent = c.clinical_history || "未提供病史。";
      $("case-position").textContent = `${c.number} / ${state.cases.length}`;
      $("image-count").textContent = "FHIR 环境";
      $("case-images").replaceChildren(...c.images.map((image, index) => {
        const button = el("button"); button.type = "button"; button.title = `放大 image-${index + 1}`;
        const picture = el("img"); picture.src = image.url; picture.alt = `image-${index + 1}`; picture.loading = "lazy"; button.append(picture);
        button.addEventListener("click", () => { $("full-image").src = image.url; $("image-viewer").showModal(); }); return button;
      }));
      $("question").value = c.instruction;
      caseOptions();
    } catch (error) { if (token === state.caseToken) { state.current = null; notice(`病例加载失败：${error.message}`, true); } }
    finally { if (token === state.caseToken) { state.loading = false; setupControls(); } }
  }
  function readConfig() {
    const value = {case_id: state.current.id, metric: $("metric").value, model: $("model").value,
      system: $("system").value, question: $("question").value, instruction: $("instruction").value,
      tools: [...document.querySelectorAll("#tools input:checked")].map(n => n.value)};
    for (const key of ["depth", "candidates", "rollouts", "eval_samples", "max_steps", "max_inflight", "max_api_calls", "semantic_similarity_floor"]) {
      const input = $(key.replaceAll("_", "-"));
      if (!input.checkValidity()) throw new Error(`请填写有效的 ${key}。`);
      value[key] = Number(input.value);
    }
    return value;
  }
  async function histories() {
    const listing = await api("/api/medagentbench-search/search/runs"); state.active = listing.active;
    const blank = el("option", "", "新的搜索"); blank.value = "";
    $("history").replaceChildren(blank, ...listing.runs.map(r => {
      const metric = state.config?.metrics.find(m => m.id === r.metric)?.label || r.metric;
      const time = new Date(r.created_at).toLocaleString("zh-CN", {month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit"});
      const n = el("option", "", `${time} · 病例 ${r.case_number} · ${metric} / d${r.depth} · ${STATUS[r.status] || r.status}`); n.value = r.id; return n;
    }));
    $("history").value = state.run?.id || ""; setupControls(); return listing;
  }
  function resetRun() {
    state.pollToken++; clearTimeout(state.timer); state.run = null; state.events = []; state.seen.clear(); state.checkpoints.clear();
    state.evaluations.clear(); state.samples.clear(); state.steps.clear(); state.actions.clear(); state.fullEvaluations.clear(); state.fetchingEvaluations.clear(); state.modelPending.clear(); state.requests = 0;
    state.toolResults.clear(); state.fetchingToolResults.clear();
    state.sequence = 0; state.selected = null; state.actionStep = 1; state.initial = false; state.stage = "等待开始"; state.followTarget = null;
    $("initial-input").hidden = true; $("final-result").hidden = true; $("inspector-title").textContent = "分支详情";
    $("inspector-note").textContent = "点击候选路径，查看它如何行动、如何评分。";
    $("inspector-body").replaceChildren(el("p", "inspector-placeholder", "尚未选择分支。"));
    $("tree").replaceChildren(el("div", "search-empty", "启动搜索后，这里将逐步出现起点与候选路径。"));
    $("run-caption").textContent = "选择病例与 Metric，启动新的独立搜索。";
    $("run-status").textContent = "待开始"; $("run-status").className = "badge";
    $("record-path").textContent = "每次搜索独立保存，刷新页面可恢复查看。";
    updateHeader(); setupControls();
  }
  async function start() {
    try {
      const payload = readConfig(); state.submitting = true; setupControls(); notice("");
      const run = await api("/api/medagentbench-search/search/runs", payload); state.active = run.id;
      await openRun(run.id); await histories();
    } catch (error) { notice(error.message, true); }
    finally { state.submitting = false; setupControls(); }
  }
  async function openRun(id) {
    resetRun(); const token = state.pollToken;
    try { localStorage.setItem("ama-medagentbench-search-run", id); } catch { /* optional */ }
    await poll(id, token);
  }
  function cpFor(number) {
    if (!state.checkpoints.has(number)) state.checkpoints.set(number, {number, candidates: new Map(), horizon: state.run?.depth || 1, committedBefore: 0, selected: null});
    return state.checkpoints.get(number);
  }
  function location(label) {
    const m = /^checkpoint-(\d+)\/root-(\d+)(?:\/path-(\d+))?/.exec(label || "");
    return m ? {checkpoint: Number(m[1]), root: Number(m[2]), path: Number(m[3] || 0)} : null;
  }
  function candidateFor(loc) {
    const cp = cpFor(loc.checkpoint); const key = `${loc.root}:${loc.path}`;
    if (!cp.candidates.has(key)) cp.candidates.set(key, {...loc, label: `checkpoint-${String(loc.checkpoint).padStart(3, "0")}/root-${String(loc.root).padStart(3, "0")}/path-${String(loc.path).padStart(3, "0")}`, error: null});
    return cp.candidates.get(key);
  }
  function applyEvents(events) {
    for (const e of events) {
      if (state.seen.has(e.sequence)) continue;
      state.seen.add(e.sequence); state.events.push(e); state.sequence = Math.max(state.sequence, e.sequence);
      const loc = location(e.label);
      if (e.kind === "model_request") { state.requests++; state.modelPending.add(e.call); state.stage = e.role === "metric_probe" ? "采样完整方案，评估状态" : e.role === "vision" ? "视觉工具读取原图" : "生成候选行动"; }
      if (e.kind === "model_response" || e.kind === "model_error") state.modelPending.delete(e.call);
      if (e.kind === "model_response" && e.role === "agent") state.actions.set(e.label, e);
      if (e.kind === "tool_call") state.stage = `执行工具 ${e.name}`;
      if (e.kind === "oracle_embedding_request") state.stage = "Oracle 计算答案相似度";
      if (e.kind === "semantic_embedding_request") state.stage = "Embedding 计算采样答案之间的语义集中度";
      if (e.kind === "checkpoint_started") {
        const cp = cpFor(e.checkpoint); Object.assign(cp, {horizon: e.horizon, committedBefore: e.committed_steps, before: e.previous_evaluation});
        for (let root = 0; root < (state.run?.config.candidates || 4); root++) {
          for (let path = 0; path < (e.horizon > 1 ? state.run?.config.rollouts || 1 : 1); path++) candidateFor({checkpoint: e.checkpoint, root, path});
        }
      }
      if (e.kind === "branch_error" && loc) candidateFor(loc).error = e.error;
      if (e.kind === "branch_step") {
        const m = /\/step-(\d+)/.exec(e.label || "");
        state.steps.set(e.label, {step: m ? Number(m[1]) : e.step, terminal: e.terminal, prediction: e.prediction});
      }
      if (e.kind === "metric_sample") {
        if (!state.samples.has(e.label)) state.samples.set(e.label, new Map());
        state.samples.get(e.label).set(e.index, {...e.sample, normalized_answer: e.normalized_answer});
      }
      if (e.kind === "metric_evaluation") state.evaluations.set(e.label, e.evaluation);
      if (e.kind === "checkpoint_selected") {
        const cp = cpFor(e.checkpoint); Object.assign(cp, {selected: e.selected, score: e.selected_score, beforeScore: e.previous_score, gain: e.signed_gain, committed: e.committed_steps, actions: e.committed_actions});
        for (const row of e.candidate_endpoints) {
          const entry = candidateFor({checkpoint: e.checkpoint, root: row.root, path: row.path});
          Object.assign(entry, {label: row.label, evaluation: row.evaluation, used: row.steps});
          state.evaluations.set(row.label + "/evaluate", row.evaluation);
        }
        const produced = new Set(e.candidate_endpoints.map(row => `${row.root}:${row.path}`));
        for (const [key,row] of cp.candidates) if (!produced.has(key) && !row.error) cp.candidates.delete(key);
        if ($("follow").checked || !state.selected) state.selected = e.selected;
        state.stage = `已提交第 ${e.checkpoint} 次选择，共 ${e.committed_steps} 步`;
      }
      if (e.kind === "search_started" && !state.selected) state.selected = e.config.depth === 0 ? "plain" : "initial";
      if (e.kind === "run_preparing") state.stage = "准备病例原图与搜索环境";
      if (e.kind === "gpu_preparation") state.stage = "GPU 已让位，准备真实搜索";
      if (e.kind === "gpu_restoring") state.stage = "保存完成，检查空闲 GPU 并恢复占卡";
      if (e.kind === "run_finished") state.stage = STATUS[e.status] || e.status;
      if (e.kind === "search_finished") for (const cp of state.checkpoints.values()) cp.finished = true;
    }
  }
  async function poll(id, token) {
    if (token !== state.pollToken) return;
    try {
      const snapshot = await api(`/api/medagentbench-search/search/runs/${encodeURIComponent(id)}?after=${state.sequence}&limit=200`);
      if (token !== state.pollToken) return;
      if (!state.run) {
        const run = snapshot.report;
        $("metric").value=run.metric; $("depth").value=run.depth;
        if (state.current?.id !== run.case_id) await selectCase(run.case_id);
        if (token !== state.pollToken) return;
        for (const key of ["candidates","rollouts","eval_samples","max_steps","max_inflight","max_api_calls"]) {
          if (run.config[key] != null) $(key.replaceAll("_","-")).value=run.config[key];
        }
      }
      state.run = snapshot.report; state.lastSync = Date.now();
      if (state.networkError) { notice(""); state.networkError = false; }
      if (ACTIVE.has(state.run.status) && !state.run.read_only) state.active = id; else if (state.active === id) state.active = null;
      applyEvents(snapshot.events); renderTree(); renderInspector(); updateHeader(); setupControls();
      $("history").value = id;
      if (!state.initial && snapshot.total_events > 0) {
        const input = await api(`/api/medagentbench-search/search/runs/${id}/input`);
        if (token !== state.pollToken) return;
        if (input) {
          state.initial = true; $("initial-input").hidden = false;
          $("input-text").textContent = input.history.map(m => `[${m.role}]\n${m.content}`).join("\n\n");
          $("input-tools").textContent = pretty(input.tools); $("input-config").textContent = pretty(input.generation_config);
        }
      }
      if (snapshot.has_more || ACTIVE.has(state.run.status)) state.timer = setTimeout(() => poll(id, token), snapshot.has_more ? 60 : 1000);
      else await histories();
    } catch (error) {
      if (token !== state.pollToken) return;
      notice(`同步失败：${error.message} 正在保留当前视图并重试。`, true);
      state.networkError = true;
      state.timer = setTimeout(() => poll(id, token), 2500);
    }
  }
  function updateHeader() {
    const run = state.run;
    const cps = [...state.checkpoints.values()].filter(c => c.selected);
    $("stat-checkpoints").textContent = cps.length;
    $("stat-steps").textContent = run?.steps ?? cps.at(-1)?.committed ?? [...state.steps.values()].filter(v => run?.depth === 0).length;
    $("stat-requests").textContent = Math.max(run?.model_requests || 0, state.requests);
    $("stat-time").textContent = run ? timeText(Math.max(0, ((run.finished_at ? new Date(run.finished_at) : Date.now()) - new Date(run.created_at)) / 1000)) : "—";
    $("live-stage").textContent = run?.status === "cancelling" ? "停止派发，等待已发出的请求返回并保存…" : state.stage + (run && ACTIVE.has(run.status) && state.modelPending.size ? ` · ${state.modelPending.size} 个请求在途` : "");
    $("live-dot").className = `status-dot ${!run ? "muted" : run.status === "failed" ? "error" : ""}`;
    $("sync-time").textContent = state.lastSync ? `同步于 ${new Date(state.lastSync).toLocaleTimeString("zh-CN")}` : "";
    if (!run) return;
    $("run-status").textContent = STATUS[run.status] || run.status;
    $("run-status").className = `badge ${ACTIVE.has(run.status) ? "running" : run.status === "failed" ? "failed" : ""}`;
    const metric = state.config?.metrics.find(m => m.id === run.metric)?.label || run.metric;
    $("run-caption").textContent = `病例 ${String(run.case_number).padStart(3, "0")} · ${run.depth === 0 ? "普通 Agent" : metric} · depth ${run.depth} · ${run.config.candidates} 候选 / ${run.config.eval_samples} 次采样 · Thinking`;
    $("record-path").textContent = run.run_dir;
    if (run.read_only) $("run-caption").textContent += " · 批量轨迹（只读）";
    if (run.batch_progress) $("setup-note").textContent = run.batch_progress;
    if (!ACTIVE.has(run.status)) {
      $("final-result").hidden = false;
      $("final-diagnosis").textContent = run.prediction || (run.status === "cancelled" ? "搜索已停止，全部已返回响应保留。" : "没有可提交的 FINISH 返回值");
      const labels = {max_steps: "达到最大提交步数", request_budget: "达到总请求预算", no_viable_branches: "所有候选评分不可用", error: "执行异常", final_answer: "已提交最终答案"};
      $("final-meta").textContent = `${run.status === "cancelled" ? "用户手动停止" : labels[run.stop] || run.stop || STATUS[run.status]}${typeof run.official_success === "boolean" ? ` · 官方任务评分：${run.official_success ? "通过" : "未通过"}` : ""}${run.error ? ` · ${run.error}` : ""}`;
      $("reference-answer").textContent = run.reference?.correct_answer_text || "按官方任务规则评分";
    }
  }
  function choose(label) {
    state.selected = label; state.actionStep = 1; $("follow").checked = false;
    state.tab = label === "initial" ? "scores" : "actions";
    document.querySelectorAll("[data-tab]").forEach(n => n.classList.toggle("active", n.dataset.tab === state.tab));
    $("inspector-body").scrollTop = 0;
    renderTree(); renderInspector();
    document.querySelector(".search-inspector").scrollIntoView({behavior:"smooth", block:"nearest"});
  }
  function selectedInfo() {
    if (state.selected === "plain") return {label: "plain"};
    if (state.selected === "initial") return {label: "initial", evaluation: state.evaluations.get("initial"), samples: state.samples.get("initial")};
    const loc = location(state.selected); if (!loc) return null;
    const row = state.checkpoints.get(loc.checkpoint)?.candidates.get(`${loc.root}:${loc.path}`);
    if (!row) return null;
    return {...row, evaluation: row.evaluation || state.evaluations.get(row.label + "/evaluate"), samples: state.samples.get(row.label + "/evaluate")};
  }
  function matchingEvents(row) {
    return candidateEvents(state.events, row);
  }
  function candidateEvents(events, row) {
    const below = (label, prefix) => label === prefix || label?.startsWith(prefix + "/");
    if (row.label === "initial" || row.label === "plain") return events.filter(e => below(e.label, row.label));
    const prefix = row.label.split("/path-")[0];
    return events.filter(e => below(e.label, prefix) && (!e.label.includes("/path-") || below(e.label, row.label)));
  }
  function trajectorySteps(events, row, horizon) {
    const groups = new Map();
    for (const e of candidateEvents(events, row)) {
      if (e.role === "metric_probe") continue;
      const match = /\/step-(\d+)(?:\/|$)/.exec(e.label || "");
      if (!match) continue;
      const number = Number(match[1]);
      if (!groups.has(number)) groups.set(number, {number, events: [], done: null});
      const step = groups.get(number); step.events.push(e);
      if (e.kind === "branch_step") step.done = e;
    }
    const terminal = [...groups.values()].find(s => s.done?.terminal)?.number;
    const count = terminal || Math.max(row.used || horizon || 1, ...groups.keys());
    return Array.from({length: count}, (_, index) => groups.get(index + 1) || {number: index + 1, events: [], done: null});
  }
  function actionName(cp, root, path, number) {
    const prefix = `checkpoint-${String(cp).padStart(3, "0")}/root-${String(root).padStart(3, "0")}`;
    const label = `${prefix}${number > 1 ? `/path-${String(path).padStart(3, "0")}` : ""}/step-${String(number).padStart(3, "0")}`;
    const done = state.steps.get(label);
    const event = state.actions.get(label);
    const tool = event?.action_summary || event?.tool_calls?.map(c => c.function?.name).filter(Boolean).join(" + ");
    return {text: `${number}. ${tool || (done?.terminal ? "最终返回" : event?.content_preview ? "回答" : "等待行动")}`, done: !!done, terminal: done?.terminal};
  }
  function renderTree() {
    if (!state.run || !state.events.length) return;
    const focused = $("tree").contains(document.activeElement) ? document.activeElement.getAttribute("aria-label") : null;
    const nodes = []; const initial = state.evaluations.get("initial"); const initialSamples = state.samples.get("initial")?.size || 0;
    if (state.run.depth > 0) {
      const origin = el("button", "origin-node"); origin.type = "button";
      const text = el("div"); text.append(el("strong", "", "起始状态"), el("span", "", initial ? `${initial.valid_samples}/${initial.requested_samples} 个有效样本 · 点击查看分布` : `评分采样 ${initialSamples}/${state.run.config.eval_samples}`));
      origin.append(text, el("b", "", initial?.usable === false ? "不可用" : numeric(initial?.score))); origin.addEventListener("click", () => choose("initial")); nodes.push(origin);
    }
    for (const cp of [...state.checkpoints.values()].sort((a,b) => a.number-b.number)) {
      const article = el("article", `checkpoint ${cp.selected ? "chosen" : ""}`); article.id = `checkpoint-${cp.number}`;
      const heading = el("div", "checkpoint-heading"); const title = el("div"); title.append(el("strong", "", `第 ${String(cp.number).padStart(2, "0")} 轮选择`), el("small", "", `本轮各候选最多走 ${cp.horizon} 步 · 从已提交第 ${cp.committedBefore} 步出发`));
      heading.append(title, el("span", "checkpoint-state", cp.selected ? "已完成选择" : cp.finished ? "未提交" : "探索与评估中")); article.append(heading);
      const grid = el("div", `candidate-grid ${cp.candidates.size > 4 ? "many-paths" : ""}`);
      for (const row of [...cp.candidates.values()].sort((a,b) => a.root-b.root || a.path-b.path)) {
        const evalLabel = row.label + "/evaluate"; const evaluation = row.evaluation || state.evaluations.get(evalLabel); const samples = state.samples.get(evalLabel)?.size || 0;
        const chosen = cp.selected === row.label; const invalid = row.error || evaluation?.usable === false; const card = el("button", `candidate ${chosen ? "selected" : ""} ${state.selected === row.label ? "focused" : ""} ${invalid ? "failed" : ""}`);
        card.type = "button"; card.setAttribute("aria-label", `第 ${cp.number} 轮 候选轨迹 ${row.root + 1} 路径 ${row.path + 1}${chosen ? " 已提交" : ""}`);
        const head = el("div", "candidate-head"); head.append(el("strong", "", `候选轨迹 ${row.root + 1}${state.run.config.rollouts > 1 && cp.horizon > 1 ? ` · 路径 ${row.path + 1}` : ""}`), el("span", "candidate-status", chosen ? "✓ 已提交" : row.error ? "分支失败" : evaluation ? evaluation.usable === false ? "评分不可用" : cp.selected ? "未选中" : "评分完成" : cp.finished ? "未完成" : "探索中"));
        const chain = el("div", "action-chain");
        for (let n = 1; n <= (row.used || cp.horizon); n++) {
          const action = actionName(cp.number, row.root, row.path, n); if (n > 1) chain.append(el("span", "action-arrow", "→"));
          chain.append(el("span", `action-chip ${action.done ? "done" : ""} ${action.terminal ? "end" : ""}`, action.text)); if (action.terminal) break;
        }
        const score = el("div", "candidate-score"); const gain = Number.isFinite(evaluation?.score) && Number.isFinite(cp.before?.score) ? evaluation.score - cp.before.score : null;
        score.append(el("b", "", numeric(evaluation?.score)), el("small", "", evaluation ? `Δ ${gain == null ? "—" : `${gain >= 0 ? "+" : ""}${gain.toFixed(3)}`}` : `采样 ${samples}/${state.run.config.eval_samples}`));
        const progress = el("div", "candidate-progress"); const fill = el("span"); fill.style.width = `${evaluation ? 100 : Math.min(100, samples / state.run.config.eval_samples * 100)}%`; progress.append(fill);
        card.append(head, chain, score, el("div", "candidate-diagnosis", row.error || evaluation?.semantic_anchor || evaluation?.dominant_answer || (samples ? "完整方案正在返回…" : "执行后评估末端状态")), progress);
        card.addEventListener("click", () => choose(row.label)); grid.append(card);
      }
      article.append(grid);
      if (cp.selected) { const loc = location(cp.selected); const note = el("div", "selection-note"); note.append(el("strong", "", `提交候选轨迹 ${(loc?.root || 0) + 1}`), document.createTextNode(` · 末端最高分 ${numeric(cp.score)} · 整段提交 ${cp.actions} 步 → 累计 ${cp.committed} 步${cp.gain == null ? "" : ` · Δ ${cp.gain >= 0 ? "+" : ""}${cp.gain.toFixed(3)}`}`)); article.append(note); }
      nodes.push(article);
    }
    if (state.run.depth === 0) for (const [label, step] of state.steps) nodes.push(el("div", "plain-step", `Step ${step.step} · ${step.terminal ? step.prediction : "已执行工具行动"}`));
    if (!nodes.length) nodes.push(el("div", "search-empty", "正在准备病例与首个请求…"));
    $("tree").replaceChildren(...nodes);
    if (focused) [...$("tree").querySelectorAll("button")].find(n => n.getAttribute("aria-label") === focused)?.focus({preventScroll:true});
    const latest = [...state.checkpoints.keys()].sort((a,b) => a-b).at(-1);
    if ($("follow").checked && latest && state.followTarget !== latest) {
      state.followTarget = latest;
      if (ACTIVE.has(state.run.status)) document.getElementById(`checkpoint-${latest}`)?.scrollIntoView({behavior: "smooth", block: "center"});
    }
  }
  function renderInspector() {
    const row = selectedInfo(); if (!row) return;
    $("inspector-title").textContent = row.label === "plain" ? "普通 Agent 路径" : row.label === "initial" ? "起始状态评分" : `候选 ${row.root + 1} · 路径 ${row.path + 1}`;
    $("inspector-note").textContent = row.label === "plain" ? "depth=0，直接执行工具 Agent，无搜索评分。" : row.label === "initial" ? "评分探针不会进入 Agent 的已提交历史。" : `第 ${row.checkpoint} 轮选择 · ${row.label}${row.error ? ` · ${row.error}` : ""}`;
    const body = $("inspector-body"); const nodes = [];
    const scrollTop = body.scrollTop;
    const openDetails = new Set([...body.querySelectorAll("details[data-detail-key][open]")].map(n => n.dataset.detailKey));
    const outputScroll = new Map([...body.querySelectorAll(".tool-output[data-sequence]")].map(n => [n.dataset.sequence,n.scrollTop]));
    if (state.tab === "scores") {
      const evalLabel = row.label === "initial" ? "initial" : row.label + "/evaluate";
      const evaluation = state.fullEvaluations.get(evalLabel) || row.evaluation;
      if (evaluation && !state.fullEvaluations.has(evalLabel) && !state.fetchingEvaluations.has(evalLabel)) {
        const e = state.events.find(e => e.kind === "metric_evaluation" && e.label === evalLabel);
        if (e) { state.fetchingEvaluations.add(evalLabel); const id = state.run.id;
          api(`/api/medagentbench-search/search/runs/${id}/events/${e.sequence}`).then(full => { if (state.run?.id === id) { state.fullEvaluations.set(evalLabel, full); renderInspector(); } }).catch(error => notice(error.message, true)).finally(() => state.fetchingEvaluations.delete(evalLabel));
        }
      }
      const samples = evaluation?.samples || [...(row.samples?.values() || [])];
      const counts = evaluation?.answer_counts || samples.reduce((m,s) => { if (s.answer && !s.error) { const key = s.normalized_answer || (s.answer.normalize("NFKC").toLowerCase().match(/[a-z0-9]+/g) || []).join(" "); m[key] = (m[key] || 0) + 1; } return m; }, {});
      const denominator = evaluation?.requested_samples || state.run.config.eval_samples;
      nodes.push(el("p", "distribution-title", evaluation ? `Metric ${numeric(evaluation.score)} · 有效 ${evaluation.valid_samples}/${denominator}` : `完整方案采样 ${samples.length}/${denominator}`));
      if (evaluation?.metric === "semantic_concentration") {
        const terminal = evaluation.semantic_score_mode === "terminal_answer_support";
        const anchorNote = terminal ? `终止候选实际答案：${evaluation.terminal_answer}。使用作答前上下文独立采样，对实际答案累计语义支持 / ${denominator}；不改用采样众数。` : `状态语义中心：${evaluation.semantic_anchor || "无"}。取最大支持总量 / ${denominator}。`;
        nodes.push(el("p", "field-hint", `${anchorNote} cosine ≤ ${evaluation.semantic_similarity_floor} 计 0，其上按 (cosine−下限)/(1−下限) 给软支持。下方频数仍是字面计数，未作为语义分数。`));
      }
      for (const [answer,count] of Object.entries(counts).sort((a,b) => b[1]-a[1])) {
        const div = el("div", "distribution-row"); const title = el("div", "distribution-label"); title.append(el("span", "", answer), el("span", "", `${count}/${denominator}`));
        const bar = el("div", "distribution-bar"), fill = el("span"); fill.style.width = `${count / denominator * 100}%`; bar.append(fill); div.append(title,bar); nodes.push(div);
      }
      if (!samples.length && !evaluation) nodes.push(el("p", "inspector-placeholder", row.label === "plain" ? "depth=0 不进行评分采样。" : "候选执行到末端后，完整任务方案将在这里逐条出现。"));
      const list = el("div", "sample-list");
      samples.forEach((s,i) => { const n = el("div", `sample-row ${s.error ? "failed" : ""}`); n.append(el("strong", "", `#${String(i+1).padStart(2,"0")} `), document.createTextNode(s.error || s.answer || "无答案")); if (s.evidence_sufficiency != null) n.append(el("div", "", `证据充分度 ${s.evidence_sufficiency}/10`)); if (s.oracle_similarity != null) n.append(el("div", "", `官方任务评分 ${numeric(s.oracle_similarity)}`)); if (s.semantic_cosine != null) n.append(el("div", "", `与语义中心 cosine ${numeric(s.semantic_cosine)} · 软支持 ${numeric(s.semantic_support)}`)); list.append(n); });
      nodes.push(list);
      const raw = state.events.find(e => e.kind === "metric_evaluation" && e.label === (row.label === "initial" ? "initial" : row.label + "/evaluate"));
      if (raw) { const n = el("button", "text-button", "展开完整评分与全部样本 ↗"); n.type = "button"; n.addEventListener("click", () => showEvent(raw.sequence)); nodes.push(n); }
    } else {
      if (row.label === "initial") {
        nodes.push(el("p", "inspector-placeholder", "起始状态没有工具行动，请切换到「评分采样」。"));
      } else {
        const horizon = row.label === "plain" ? 1 : state.checkpoints.get(row.checkpoint)?.horizon;
        const steps = trajectorySteps(state.events, row, horizon);
        const completed = steps.filter(s => s.done).length;
        nodes.push(el("p", "distribution-title", `已执行 ${completed} / ${steps.length} 步 · 点击步骤分别查看行动与结果${steps.at(-1)?.done?.terminal ? " · 本候选已作答终止" : ""}`));
        const nav = el("nav", "trajectory-step-tabs"); nav.setAttribute("aria-label", "候选轨迹步骤");
        state.actionStep = Math.min(Math.max(1, state.actionStep), steps.length);
        for (const step of steps) {
          const calls = step.events.filter(e => e.kind === "tool_call").length;
          const status = step.done?.terminal ? "最终回答" : step.done ? (calls ? `${calls} 次工具调用` : "已执行") : step.events.length ? "执行中" : row.error || !ACTIVE.has(state.run.status) ? "未执行" : "等待执行";
          const button = el("button", state.actionStep === step.number ? "active" : ""); button.type = "button";
          button.setAttribute("aria-label", `查看第 ${step.number} 步`); button.setAttribute("aria-pressed", String(state.actionStep === step.number));
          button.append(el("strong", "", `第 ${step.number} 步`), el("small", "", status));
          button.addEventListener("click", () => { state.actionStep = step.number; body.scrollTop = 0; renderInspector(); }); nav.append(button);
        }
        nodes.push(nav, renderActionStep(steps[state.actionStep - 1], row, openDetails));
      }
      const probes = matchingEvents(row).filter(e => e.kind === "model_response" && e.role === "metric_probe");
      if (probes.length) {
        const details = el("details", "sample-list"); details.dataset.detailKey = `probes-${row.label}`; details.open = openDetails.has(details.dataset.detailKey); details.append(el("summary", "field-label", `探针原始响应与 Reasoning · ${probes.length} 条`));
        for (const p of probes) { const b = el("button", "inspector-event"); b.type = "button"; b.append(el("h4", "", p.label.split("/").at(-1)), el("p", "", p.content_preview)); b.addEventListener("click", () => showEvent(p.sequence)); details.append(b); } nodes.push(details);
      }
    }
    body.replaceChildren(...nodes);
    body.scrollTop = scrollTop;
    body.querySelectorAll(".tool-output[data-sequence]").forEach(n => { n.scrollTop = outputScroll.get(n.dataset.sequence) || 0; });
  }
  function renderActionStep(step, row, openDetails) {
    const section = el("section", "trajectory-step"); section.dataset.step = step.number;
    const status = step.done?.terminal ? "最终回答 · 已终止" : step.done ? "执行完成" : step.events.length ? "正在执行" : row.error || !ACTIVE.has(state.run.status) ? "未执行" : "等待执行";
    section.append(el("h3", "trajectory-step-heading", `第 ${step.number} 步 · ${status}`));
    if (step.done?.prediction) section.append(el("p", "step-final-answer", step.done.prediction));
    const events = step.events.filter(e => ["model_request", "model_response", "model_error", "tool_call", "tool_result"].includes(e.kind));
    if (!events.length) section.append(el("p", "field-hint", "本步尚无记录。提前作答的候选不会继续执行后续步骤。"));
    for (const e of events.filter(e => e.kind === "model_response" && e.role === "agent")) {
      const card = el("button", "inspector-event step-agent-response"); card.type = "button";
      const tools = e.tool_calls?.map(c => c.function?.name).filter(Boolean) || [];
      card.append(el("h4", "", `本步 Agent 响应${tools.length ? ` · 调用 ${tools.length} 个工具` : ""}`),
        el("p", "", e.content_preview || (tools.length ? tools.join(" + ") : "本次没有正文。")),
        el("small", "", `${e.reasoning_chars ? `Reasoning ${e.reasoning_chars} 字符 · ` : ""}完整响应与 Reasoning ↗ · #${e.sequence}`));
      card.addEventListener("click", () => showEvent(e.sequence)); section.append(card);
    }
    const calls = events.filter(e => e.kind === "tool_call"), results = events.filter(e => e.kind === "tool_result");
    if (calls.length) section.append(el("p", "distribution-title", `本步 ${calls.length} 次工具调用 · ${results.length} 次已返回`));
    for (const call of calls) {
      const result = results.find(e => e.tool_call_id === call.tool_call_id && e.label === call.label);
      const wrapper = el("section", `inspector-tool ${result?.status === "error" ? "error" : ""}`);
      wrapper.append(el("h4", "", `${call.name} · ${!result ? "等待返回" : result.status === "error" ? "返回错误" : "已返回"}`));
      const args = el("details"); args.dataset.detailKey = `args-${call.sequence}`; args.open = openDetails.has(args.dataset.detailKey);
      args.append(el("summary", "", "调用参数"), el("pre", "tool-arguments", readableToolContent(call.arguments || "{}"))); wrapper.append(args);
      if (result) {
        const full = state.toolResults.get(result.sequence);
        const output = el("pre", "tool-output", readableToolContent(full?.content ?? result.content_preview ?? "")); output.dataset.sequence = result.sequence;
        wrapper.append(output);
        if (!full) {
          wrapper.append(el("small", "", "正在加载完整结果，当前为预览…")); loadToolResult(result);
        } else if (full.load_error) {
          const retry = el("button", "text-button", "完整结果加载失败，点击重试"); retry.type = "button";
          retry.addEventListener("click", () => { state.toolResults.delete(result.sequence); renderInspector(); }); wrapper.append(retry);
        }
        const raw = el("button", "text-button", "完整原始结果与 metadata ↗"); raw.type = "button"; raw.addEventListener("click", () => showEvent(result.sequence)); wrapper.append(raw);
      } else wrapper.append(el("p", "field-hint", "工具尚未返回，收到结果后会自动显示。"));
      const rawCall = el("button", "text-button", "完整调用参数 ↗"); rawCall.type = "button"; rawCall.addEventListener("click", () => showEvent(call.sequence)); wrapper.append(rawCall);
      section.append(wrapper);
    }
    // FHIR's official text-action protocol has no OpenAI tool_call envelope.
    // Render genuine results directly rather than hiding them for lack of an ID.
    for (const result of results.filter(r => !calls.some(c => c.tool_call_id === r.tool_call_id && c.label === r.label))) {
      const wrapper = el("section", `inspector-tool ${result.status === "error" ? "error" : ""}`);
      wrapper.append(el("h4", "", `${result.action_summary || "FHIR 工具"} · ${result.status === "error" ? "返回错误" : "已返回"}`));
      const full = state.toolResults.get(result.sequence);
      const output = el("pre", "tool-output", readableToolContent(full?.content ?? result.content_preview ?? "")); output.dataset.sequence=result.sequence; wrapper.append(output);
      if (!full) { wrapper.append(el("small", "", "正在加载完整结果…")); loadToolResult(result); }
      const raw = el("button", "text-button", "完整工具结果 ↗"); raw.type="button"; raw.addEventListener("click",()=>showEvent(result.sequence)); wrapper.append(raw);section.append(wrapper);
    }
    const modelEvents = events.filter(e => ["model_request", "model_response", "model_error"].includes(e.kind));
    if (modelEvents.length) {
      const models = el("details", "sample-list"); models.dataset.detailKey = `models-${row.label}-step-${step.number}`; models.open = openDetails.has(models.dataset.detailKey);
      models.append(el("summary", "field-label", `本步模型请求、响应与 Reasoning · ${modelEvents.length} 条`));
      for (const e of modelEvents) {
        const label = e.kind === "model_request" ? "模型请求" : e.kind === "model_error" ? "模型错误 / 重试" : e.role === "vision" ? "视觉专家响应" : "Agent 响应";
        const card = el("button", `inspector-event ${e.error ? "error" : ""}`); card.type = "button";
        card.append(el("h4", "", label), el("p", "", e.error || e.content_preview || e.endpoint || "点击展开完整记录"));
        card.append(el("small", "", `${e.reasoning_chars ? `Reasoning ${e.reasoning_chars} 字符 · ` : ""}${new Date(e.time).toLocaleTimeString("zh-CN")} · #${e.sequence}`));
        card.addEventListener("click", () => showEvent(e.sequence)); models.append(card);
      }
      section.append(models);
    }
    return section;
  }
  function readableToolContent(text) {
    try {
      const suffixIndex = typeof text === "string" ? text.lastIndexOf("\nCiteable evidence IDs:") : -1;
      const suffix = suffixIndex < 0 ? "" : text.slice(suffixIndex);
      const value = JSON.parse(suffixIndex < 0 ? text : text.slice(0,suffixIndex));
      if (Array.isArray(value) && value.length === 0) return "工具已返回空结果（0 条）。\n原始返回：[]" + suffix;
      if (value && typeof value === "object" && typeof value.analysis === "string") {
        const {analysis,...rest} = value;
        return analysis + (Object.keys(rest).length ? "\n\n" + pretty(rest) : "") + suffix;
      }
      return pretty(value) + suffix;
    } catch { return String(text); }
  }
  function loadToolResult(event) {
    if (state.fetchingToolResults.has(event.sequence)) return;
    const id = state.run.id; state.fetchingToolResults.add(event.sequence);
    api(`/api/medagentbench-search/search/runs/${id}/events/${event.sequence}`).then(full => {
      if (state.run?.id !== id) return;
      if (state.toolResults.size >= 64) state.toolResults.delete(state.toolResults.keys().next().value);
      state.toolResults.set(event.sequence, {content:full.content}); renderInspector();
    }).catch(error => { if (state.run?.id === id) { state.toolResults.set(event.sequence, {content:event.content_preview,load_error:error.message}); renderInspector(); } })
      .finally(() => { if (state.run?.id === id) state.fetchingToolResults.delete(event.sequence); });
  }
  async function showEvent(sequence) {
    $("event-title").textContent = `事件 #${sequence}`; $("event-body").replaceChildren(el("p", "", "读取完整记录…")); $("event-viewer").showModal();
    try {
      const event = await api(`/api/medagentbench-search/search/runs/${state.run.id}/events/${sequence}`); const nodes = [];
      const section = (title, value) => { const n = el("section", "event-section"); n.append(el("h3", "", title), el("pre", "", pretty(value))); nodes.push(n); };
      $("event-title").textContent = `${event.kind} · ${event.label || ""}`;
      if (event.message) { section("Reasoning · 原始模型返回", event.message.reasoning_content || "此响应未返回 reasoning_content。"); section("模型正文", event.message.content || "（无正文）"); if (event.message.tool_calls?.length) section("工具调用", event.message.tool_calls); }
      else if (event.kind === "model_request") section("实际 API 请求 · 完整输入", event.request);
      else if (event.kind === "tool_result") { section("工具结果", event.content); if (event.metadata) section("工具 metadata / 视觉专家 Reasoning", event.metadata); }
      else section("完整事件", event);
      $("event-body").replaceChildren(...nodes);
    } catch (error) { $("event-body").replaceChildren(el("p", "", error.message)); }
  }
  async function health() {
    $("health-text").textContent = "检查中…";
    try { const value = await api("/api/health"); const all = value.models.every(m => m.ok); $("health-text").textContent = value.total_replicas ? `${value.ready_replicas} / ${value.total_replicas} 副本已连接` : all ? "模型已连接" : "连接异常"; $("health").querySelector(".status-dot").className = `status-dot ${all ? "" : "error"}`; if (!all) notice(value.models.filter(m => !m.ok).map(m => m.error || "共享池暂无可用副本").join("；"), true); }
    catch (error) { $("health-text").textContent = "检查失败"; notice(error.message, true); }
  }
  $("notice-close").addEventListener("click", () => notice("")); $("health").addEventListener("click", health);
  $("case-search").addEventListener("input", caseOptions); $("case-select").addEventListener("change", e => selectCase(e.target.value));
  $("previous-case").addEventListener("click", () => selectCase(state.cases[state.current.number - 2]?.id));
  $("next-case").addEventListener("click", () => selectCase(state.cases[state.current.number]?.id));
  document.querySelectorAll("[data-depth]").forEach(n => n.addEventListener("click", () => { $("depth").value = n.dataset.depth; setupControls(); }));
  $("setup").addEventListener("input", setupControls); $("setup").addEventListener("change", setupControls); $("start").addEventListener("click", start);
  $("stop").addEventListener("click", async () => { try { state.run = await api(`/api/medagentbench-search/search/runs/${state.run.id}/stop`, {}); updateHeader(); setupControls(); } catch (error) { notice(error.message, true); } });
  $("history").addEventListener("change", e => { if (e.target.value) openRun(e.target.value).catch(error => notice(error.message, true)); else resetRun(); });
  $("view-active").addEventListener("click", () => { if (state.active) openRun(state.active).catch(error => notice(error.message, true)); });
  $("follow").addEventListener("change", () => { if ($("follow").checked) { state.followTarget = null; const latest = [...state.checkpoints.values()].sort((a,b) => a.number-b.number).at(-1); if (latest?.selected) state.selected = latest.selected; renderTree(); renderInspector(); } });
  document.querySelectorAll("[data-tab]").forEach(n => n.addEventListener("click", () => { state.tab = n.dataset.tab; document.querySelectorAll("[data-tab]").forEach(b => b.classList.toggle("active", b === n)); renderInspector(); }));
  $("close-event").addEventListener("click", () => $("event-viewer").close()); $("close-image").addEventListener("click", () => $("image-viewer").close());
  setInterval(updateHeader, 1000);
  async function init() {
    try {
      const [config, cases] = await Promise.all([api("/api/medagentbench-search/search/config"), api("/api/medagentbench-search/search/cases")]); state.config = config; state.cases = cases.cases;
      $("case-count").textContent = cases.total;
      $("metric").replaceChildren(...config.metrics.map(m => { const n = el("option", "", m.label); n.value = m.id; return n; }));
      for (const [key,value] of Object.entries(config.defaults)) { const input = $(key.replaceAll("_", "-")); if (input && !["system", "question", "instruction", "tools"].includes(key)) input.value = value; }
      $("model").replaceChildren(...config.models.map(m => { const n = el("option", "", m.label); n.value = m.id; return n; }));
      if (config.replica_pool) $("replica-pool").textContent = `Agent 与评分共享 ${Object.keys(config.replica_pool.replicas).length} 个副本，按在途请求数分配；总并发上限 ${config.replica_pool.max_inflight}，每副本最多 ${config.replica_pool.per_endpoint}。`;
      $("system").value = config.defaults.system; $("question").value = config.defaults.question;
      $("tools").replaceChildren(...config.defaults.tools.map(name => { const n = el("label"); const input = el("input"); input.type = "checkbox"; input.value = name; input.checked = true; input.disabled = true; n.append(input, document.createTextNode(name)); return n; }));
      caseOptions(); setupControls();
      const history = await histories(); let remembered = null; try { remembered = localStorage.getItem("ama-medagentbench-search-run"); } catch { /* optional */ }
      const chosen = history.active || (history.runs.some(r => r.id === remembered) ? remembered : null) || history.latest_batch;
      await selectCase(history.runs.find(r => r.id === chosen)?.case_id || state.cases[0]?.id);
      if (chosen) await openRun(chosen);
      health();
    } catch (error) { notice(`初始化失败：${error.message}`, true); }
  }
  init();
})();
