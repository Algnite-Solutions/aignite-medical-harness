"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const state = {
    config: null, selected: null, drafts: new Map(), files: [], imageMode: "roco",
    job: null, cards: new Map(), traces: new Map(), submitting: false, reading: false,
    loading: false, polling: false, selection: 0, networkError: false, uncertain: false,
  };
  const names = {running: "执行中", passed: "通过", failed: "未通过", interrupted: "已中断", pending: "等待中"};
  const el = (tag, className = "", text = null) => {
    const node = document.createElement(tag); if (className) node.className = className;
    if (text !== null && text !== undefined) node.textContent = String(text); return node;
  };
  function pretty(value) {
    if (typeof value === "string") { try { return JSON.stringify(JSON.parse(value), null, 2); } catch { return value; } }
    return value == null ? "—" : JSON.stringify(value, null, 2);
  }
  function notify(text, error = false) {
    $("test-notice-text").textContent = text; $("test-notice").hidden = !text;
    $("test-notice").classList.toggle("error", error);
  }
  function saveLast(id) { try { if (id) localStorage.setItem("ama-tool-test-job", id); else localStorage.removeItem("ama-tool-test-job"); } catch { /* Storage is optional. */ } }
  async function api(path, options = {}) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), options.method === "POST" ? 60000 : 20000);
    try {
      const response = await fetch(path, {...options, cache: "no-store", signal: controller.signal, headers: {"Content-Type": "application/json"}});
      let value; try { value = await response.json(); } catch { value = null; }
      if (!response.ok) { const error = new Error(value?.error || value?.detail || `HTTP ${response.status}`); error.status = response.status; throw error; }
      if (!value || typeof value !== "object") throw new Error("响应格式无效");
      return value;
    } catch (error) { if (error.name === "AbortError") throw new Error("本地服务请求超时"); throw error; }
    finally { clearTimeout(timer); }
  }
  function locked() { return !state.config || state.submitting || state.reading || state.loading || state.job?.status === "running" || state.uncertain; }
  function controls() {
    $("test-fields").disabled = locked();
    $("run-selected").disabled = locked(); $("run-all").disabled = locked();
    $("run-selected").textContent = state.submitting ? "正在提交…" : state.reading ? "正在读取图片…" : state.job?.status === "running" ? "测试执行中…" : "运行当前工具 ↗";
    $("run-all").textContent = `运行全部 ${state.config?.cases.length || 0} 项`;
    $("new-report").disabled = state.submitting || state.loading || state.reading || state.job?.status === "running";
    $("report-select").disabled = state.submitting || state.loading || state.reading;
    $("download-report").disabled = !state.job || state.loading;
    document.querySelectorAll(".test-image-preview button").forEach((button) => { button.disabled = locked(); });
  }
  function currentCase() { return state.config?.cases.find((item) => item.tool === state.selected); }
  function saveDraft() { if (state.selected) state.drafts.set(state.selected, $("test-arguments").value); }
  function updateImageMode() {
    $("image-roco").checked = state.imageMode === "roco";
    $("image-upload").checked = state.imageMode === "upload";
    $("test-upload-area").hidden = state.imageMode !== "upload";
    $("roco-note").hidden = state.imageMode !== "roco";
    $("image-ids-note").textContent = state.imageMode === "roco" ? 'image_ids: ["image-1"] · 本地 ROCO 示例' : state.files.length ? `image-1 → ${state.files[0].name}` : "请上传 1 张图片；对应证据 ID 为 image-1。";
  }
  function chooseCase(tool) {
    saveDraft(); state.selected = tool;
    const item = currentCase(); if (!item) return;
    $("test-arguments").value = state.drafts.get(tool) || pretty(item.arguments);
    $("test-case-description").textContent = item.description || "";
    $("test-summary-instruction").textContent = item.summary_instruction || "";
    $("test-image-settings").hidden = !tool.endsWith("_expert_with_confidence");
    document.querySelectorAll("#test-case-options input").forEach((input) => { input.checked = input.value === tool; });
    updateImageMode();
  }
  function setConfig(config) {
    state.config = config;
    $("test-model").replaceChildren(...config.models.map((model) => { const option = el("option", "", model.label || model.id); option.value = model.id; return option; }));
    $("test-model").value = config.defaults?.model || config.models[0]?.id || "";
    $("test-case-options").replaceChildren(...config.cases.map((item) => {
      state.drafts.set(item.tool, pretty(item.arguments));
      const label = el("label", "test-case-option");
      const input = el("input"); input.type = "radio"; input.name = "tool-case"; input.value = item.tool;
      input.addEventListener("change", () => chooseCase(item.tool));
      const body = el("span"); body.append(el("strong", "", item.title || item.tool), el("small", "", item.tool));
      label.append(input, body, el("span", "case-icon", "↗")); return label;
    }));
    $("image-roco").disabled = !config.example_available;
    if (!config.example_available) { state.imageMode = "upload"; $("roco-note").textContent = "本地没有 ROCO 示例，请上传图片。"; }
    chooseCase(config.cases[0]?.tool); updateEndpoint(); controls();
  }
  function updateEndpoint() { $("test-endpoint").textContent = state.config?.models.find((model) => model.id === $("test-model").value)?.base_url || ""; }
  function resetReport() {
    state.selection++; state.job = null; state.cards.clear(); state.traces.clear(); state.uncertain = false;
    $("test-reports").replaceChildren(); $("report-empty").hidden = false; $("job-status").textContent = "待开始"; $("job-status").className = "badge";
    $("report-passed").textContent = "—"; $("report-model").textContent = "—"; $("report-duration").textContent = "—";
    $("test-record-path").textContent = "测试记录将保存在本地，可下载完整报告。"; $("report-select").value = "";
    saveLast(null); controls();
  }
  async function history() {
    const result = await api("/api/tool-tests");
    const empty = el("option", "", "新的测试"); empty.value = "";
    const options = [empty, ...(result.runs || []).map((run) => {
      const date = new Date(run.created_at); const time = Number.isNaN(date.getTime()) ? "" : date.toLocaleString("zh-CN", {month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit"});
      const option = el("option", "", `${time} · ${run.model} · ${names[run.status] || run.status} (${run.passed ?? 0}/${run.total ?? 0})`);
      option.value = run.id; return option;
    })];
    if (state.job && !options.some((option) => option.value === state.job.id)) { const option = el("option", "", state.job.id); option.value = state.job.id; options.push(option); }
    $("report-select").replaceChildren(...options); $("report-select").value = state.job?.id || "";
    return result.runs || [];
  }
  function addDetail(container, title, className = "", open = false) {
    const details = el("details", `case-detail ${className}`); details.open = open;
    const summary = el("summary", "", title); const count = el("span"); summary.append(count);
    const content = el("div"); details.append(summary, content); container.append(details);
    return {details, content, count};
  }
  function makeCard(item, index) {
    const card = el("article", "report-case");
    const heading = el("div", "case-heading"); heading.append(el("span", "case-number", String(index + 1).padStart(2, "0")));
    const title = el("div"); title.append(el("h3", "", state.config?.cases.find((test) => test.tool === item.tool)?.title || item.tool), el("small", "", item.tool));
    const badge = el("span", "badge pending", "等待中"); heading.append(title, badge);
    const info = el("div", "case-info"); const error = el("div", "case-error"); error.hidden = true; const checks = el("div", "case-checks");
    card.append(heading, info, error);
    const checkDetail = addDetail(card, "检查结果"); checkDetail.content.append(checks); checkDetail.details.hidden = true;
    const args = addDetail(card, "本次请求参数"); args.content.append(el("pre", "case-output", pretty(item.arguments)));
    const final = addDetail(card, "Agent 最终回答"); final.details.hidden = true;
    const trace = addDetail(card, "原始执行过程 · Reasoning / 工具", "", item.status === "running");
    const traceBody = el("div", "case-trace"); const pending = el("div", "trace-pending", "等待本项测试开始。"); trace.content.append(pending, traceBody);
    $("test-reports").append(card);
    const ref = {card, heading, badge, info, error, checks, checkDetail, args, final, trace, traceBody, pending, signature: ""}; state.cards.set(item.tool, ref); return ref;
  }
  function updateJob(job) {
    if (state.job && state.job.id !== job.id) { state.cards.clear(); state.traces.clear(); $("test-reports").replaceChildren(); }
    state.job = job; $("report-empty").hidden = true;
    $("job-status").textContent = names[job.status] || job.status; $("job-status").className = `badge ${job.status}`;
    $("report-passed").textContent = `${job.passed ?? 0} / ${job.total ?? job.cases.length}`;
    $("report-model").textContent = job.model || "—";
    $("test-record-path").textContent = job.run_dir ? `记录 · ${job.run_dir}` : "完整报告包含测试判定、消息与事件记录。";
    $("test-record-path").title = job.run_dir || "";
    job.cases.forEach((item, index) => {
      const ref = state.cards.get(item.tool) || makeCard(item, index);
      const signature = JSON.stringify(item); if (signature === ref.signature) return; ref.signature = signature;
      ref.heading.classList.toggle("running", item.status === "running"); ref.badge.textContent = names[item.status] || item.status; ref.badge.className = `badge ${item.status}`;
      ref.info.replaceChildren();
      if (Number.isFinite(item.duration_seconds)) ref.info.append(el("span", "", `耗时 ${item.duration_seconds.toFixed(1)}s`));
      if (item.session_id) ref.info.append(el("span", "", `会话 ${item.session_id}`));
      if (item.status === "pending") ref.info.append(el("span", "", "将按顺序执行，不会跳过前项。"));
      ref.error.hidden = !item.error; ref.error.textContent = item.error || "";
      ref.checkDetail.details.hidden = !(item.checks || []).length;
      ref.checkDetail.count.textContent = `${(item.checks || []).filter((check) => check.passed).length} / ${(item.checks || []).length} 通过`;
      if (item.status === "failed") ref.checkDetail.details.open = true;
      ref.checks.replaceChildren(...(item.checks || []).map((check) => {
        const row = el("div", `case-check ${check.passed ? "passed" : "failed"}`); const text = el("div");
        text.append(el("strong", "", check.name)); if (check.detail) text.append(el("small", "", typeof check.detail === "string" ? check.detail : pretty(check.detail)));
        row.append(el("span", "check-symbol", check.passed ? "✓" : "×"), text); return row;
      }));
      ref.args.content.replaceChildren(el("pre", "case-output", pretty(item.arguments)));
      ref.final.details.hidden = !item.final;
      if (item.final) ref.final.content.replaceChildren(el("div", "case-output case-answer", item.final));
      if (item.status === "failed") { ref.final.details.open = !!item.final; ref.trace.details.open = true; }
      ref.pending.textContent = item.session_id ? "正在读取会话事件…" : item.status === "pending" ? "等待本项测试开始。" : item.error ? "本项未创建可读取的会话；请查看错误与检查结果。" : "正在创建测试会话…";
    });
    updateDuration(); saveLast(job.id); controls();
  }
  function updateDuration() {
    if (!state.job) return;
    let seconds;
    if (state.job.status === "running") seconds = Math.max(0, (Date.now() - new Date(state.job.created_at).getTime()) / 1000);
    else { const known = state.job.cases.filter((item) => Number.isFinite(item.duration_seconds)); seconds = known.length ? known.reduce((sum, item) => sum + item.duration_seconds, 0) : null; }
    $("report-duration").textContent = Number.isFinite(seconds) ? `${seconds.toFixed(seconds < 100 ? 1 : 0)}s` : "—";
  }
  function eventBlock(parent, title, value, className = "") {
    if (value === undefined || value === null || value === "") return;
    parent.append(el("div", `trace-event-label ${className}`, title), el("pre", "case-output", pretty(value)));
  }
  function renderEvent(event, ref) {
    const label = {user_message: "输入消息", model_start: "模型请求", model_response: "模型响应", tool_call: "工具调用", tool_result: "工具结果", agent_error: "Agent 错误", turn_end: "本轮结束"}[event.kind] || event.kind;
    const details = el("details", "trace-event");
    let error = event.kind === "agent_error" || event.status === "error" || ["length", "max_tokens"].includes(event.finish_reason);
    if (event.kind === "tool_result") { try { const payload = JSON.parse(String(event.content).split("\nCiteable evidence IDs:", 1)[0]); error = error || (!!payload && typeof payload === "object" && !Array.isArray(payload) && Object.prototype.hasOwnProperty.call(payload, "error")); } catch { /* Non-JSON text stays visible. */ } }
    details.classList.toggle("failed", error);
    const summary = el("summary", "", `${event.step ? `Step ${event.step} · ` : ""}${label}${event.name ? ` · ${event.name}` : ""}${error ? " · 异常" : ""}`);
    const date = new Date(event.time); if (!Number.isNaN(date.getTime())) summary.append(el("time", "", date.toLocaleTimeString("zh-CN", {hour12: false})));
    details.append(summary);
    if (event.kind === "user_message") { eventBlock(details, "文本", event.text); if (event.images?.length) eventBlock(details, "图片证据", event.images.map(({id, name}) => ({id, name}))); }
    else if (event.kind === "model_response") {
      eventBlock(details, "Reasoning · 模型实际返回", event.reasoning_content || "此响应未返回 reasoning_content。", "reasoning");
      eventBlock(details, ["length", "max_tokens"].includes(event.finish_reason) ? "输出截断 · 部分内容" : "回答内容", event.content);
      eventBlock(details, "结构化工具调用", event.tool_calls?.length ? event.tool_calls : null);
      eventBlock(details, "主模型调用信息", {duration_ms: event.duration_ms, usage: event.usage, finish_reason: event.finish_reason});
    } else if (event.kind === "tool_call") eventBlock(details, "实际调用参数", event.arguments);
    else if (event.kind === "tool_result") {
      eventBlock(details, "原始返回结果", event.content);
      eventBlock(details, "视觉专家 Reasoning", event.metadata?.reasoning_content, "expert");
      const metadata = {...(event.metadata || {})}; delete metadata.reasoning_content;
      eventBlock(details, "工具调用信息", {status: event.status, duration_ms: event.duration_ms, ...metadata});
    } else eventBlock(details, "事件内容", event);
    ref.traceBody.append(details);
  }
  async function loadTraces(job, ticket) {
    await Promise.allSettled(job.cases.filter((item) => item.session_id).map(async (item) => {
      const ref = state.cards.get(item.tool); if (!ref) return;
      let trace = state.traces.get(item.session_id);
      if (!trace) { trace = {sequence: 0, done: false}; state.traces.set(item.session_id, trace); }
      if (trace.done) return;
      try {
        const snapshot = await api(`/api/sessions/${encodeURIComponent(item.session_id)}?after=${trace.sequence}`);
        if (ticket !== state.selection || state.job?.id !== job.id) return;
        for (const event of [...(snapshot.events || [])].sort((a, b) => a.sequence - b.sequence)) {
          if (!Number.isInteger(event.sequence) || event.sequence <= trace.sequence) continue;
          renderEvent(event, ref); trace.sequence = event.sequence;
        }
        ref.pending.hidden = trace.sequence > 0;
        ref.trace.count.textContent = `${trace.sequence} 个事件`;
        // A completed E2E session may be archived. Only the report decides the case outcome.
        trace.done = ["passed", "failed"].includes(item.status) && trace.sequence >= (snapshot.last_sequence || 0);
      } catch (error) { ref.pending.hidden = false; ref.pending.textContent = `暂时无法读取事件，将自动重试：${error.message}`; }
    }));
  }
  async function selectReport(id) {
    if (!id) { resetReport(); return; }
    const ticket = ++state.selection; state.loading = true; controls();
    try {
      const job = await api(`/api/tool-tests/${encodeURIComponent(id)}`); if (ticket !== state.selection) return;
      state.cards.clear(); state.traces.clear(); $("test-reports").replaceChildren(); state.job = null;
      state.uncertain = false; updateJob(job); await loadTraces(job, ticket); notify("");
    } catch (error) { notify(`无法读取报告：${error.message}`, true); }
    finally { if (ticket === state.selection) { state.loading = false; controls(); } }
  }
  async function poll() {
    if (!state.job || state.loading || state.submitting || state.polling) return;
    const ticket = state.selection; const id = state.job.id; state.polling = true;
    try {
      const previous = state.job.status;
      const job = await api(`/api/tool-tests/${encodeURIComponent(id)}`);
      if (ticket !== state.selection || id !== state.job?.id) return;
      if (state.networkError) { state.networkError = false; notify(""); }
      updateJob(job); await loadTraces(job, ticket);
      if (previous === "running" && job.status !== "running") history().catch(() => {});
    } catch (error) { if (ticket === state.selection) { state.networkError = true; notify(`连接暂时中断，正在重读报告；不会自动重发测试。${error.message}`, true); } }
    finally { state.polling = false; }
  }
  function readCase(tool) {
    let args;
    try { args = JSON.parse(state.drafts.get(tool)); } catch { throw new Error(`${tool} 的参数不是有效 JSON，请检查后再运行。`); }
    if (!args || typeof args !== "object" || Array.isArray(args)) throw new Error(`${tool} 的参数需要是 JSON 对象。`);
    const item = {tool, arguments: args};
    if (tool.endsWith("_expert_with_confidence")) {
      if (JSON.stringify(args.image_ids) !== JSON.stringify(["image-1"])) throw new Error('图像案例的 image_ids 必须为 ["image-1"]，与本次单张输入一致。');
      if (state.imageMode === "roco") { if (!state.config.example_available) throw new Error("本地 ROCO 示例不可用，请上传图片。"); item.example = "roco"; }
      else { if (state.files.length !== 1) throw new Error("图像工具案例需要上传 1 张 PNG/JPG 图片。"); item.images = state.files.map(({name, data_url}) => ({name, data_url})); }
    }
    return item;
  }
  async function run(all = false) {
    if (locked()) return; saveDraft();
    let cases;
    try { cases = (all ? state.config.cases.map((item) => item.tool) : [state.selected]).map(readCase); }
    catch (error) { notify(error.message, true); return; }
    state.submitting = true; notify(""); controls();
    try {
      const job = await api("/api/tool-tests", {method: "POST", body: JSON.stringify({model: $("test-model").value, cases})});
      state.selection++; state.cards.clear(); state.traces.clear(); $("test-reports").replaceChildren(); state.job = null;
      updateJob(job); await history().catch(() => {}); await loadTraces(job, state.selection);
    } catch (error) {
      if (!error.status) { state.uncertain = true; notify(`提交结果尚未确认，参数和图片已保留。请从历史报告核对，或点击“新测试”后再运行；不会自动重发。${error.message}`, true); }
      else notify(`${error.status === 409 ? "已有测试正在执行，请从历史报告查看。" : "测试未能提交。"}${error.message}`, true);
      await history().catch(() => {});
    } finally { state.submitting = false; controls(); }
  }
  function renderImages() {
    $("test-image-previews").replaceChildren(...state.files.map((file, index) => {
      const box = el("div", "test-image-preview"); const img = el("img"); img.src = file.data_url; img.alt = file.name;
      const remove = el("button", "", "×"); remove.type = "button"; remove.setAttribute("aria-label", `移除 ${file.name}`);
      remove.addEventListener("click", () => { if (!locked()) { state.files.splice(index, 1); renderImages(); } });
      box.append(img, remove, el("small", "", "image-1")); box.title = file.name; return box;
    })); updateImageMode(); controls();
  }
  async function addImages(input) {
    if (locked()) return;
    const files = [...input]; if (!files.length) return;
    if (files.length !== 1) { notify("当前图像工具一次接受 1 张图片，请选择单张图片。", true); return; }
    const file = files[0];
    if (!["image/jpeg", "image/png"].includes(file.type)) { notify("仅支持 PNG / JPG 图片。", true); return; }
    if (file.size > 24 * 1024 * 1024) { notify("图片不能超过 24 MiB。", true); return; }
    state.reading = true; controls();
    try {
      const data = await new Promise((resolve, reject) => { const reader = new FileReader(); reader.onload = () => resolve(reader.result); reader.onerror = () => reject(new Error("无法读取图片")); reader.readAsDataURL(file); });
      state.files = [{name: file.name || "pasted-image.png", data_url: data}]; state.imageMode = "upload"; renderImages(); notify("");
    } catch (error) { notify(error.message, true); }
    finally { state.reading = false; controls(); }
  }

  $("test-model").addEventListener("change", updateEndpoint);
  $("test-arguments").addEventListener("input", saveDraft);
  $("reset-arguments").addEventListener("click", () => { const item = currentCase(); if (item && !locked()) { $("test-arguments").value = pretty(item.arguments); saveDraft(); } });
  $("run-selected").addEventListener("click", () => run(false)); $("run-all").addEventListener("click", () => run(true));
  $("new-report").addEventListener("click", () => { if (!state.submitting && state.job?.status !== "running") { resetReport(); notify(""); } });
  $("report-select").addEventListener("change", () => selectReport($("report-select").value));
  $("test-notice-close").addEventListener("click", () => notify(""));
  $("download-report").addEventListener("click", () => { if (!state.job) return; const link = el("a"); link.href = `/api/tool-tests/${encodeURIComponent(state.job.id)}/export`; link.download = `ama-tool-test-${state.job.id}.json`; document.body.append(link); link.click(); link.remove(); });
  document.querySelectorAll('input[name="image-mode"]').forEach((input) => input.addEventListener("change", () => { state.imageMode = input.value; updateImageMode(); }));
  $("test-choose-images").addEventListener("click", () => $("test-file-input").click());
  $("test-file-input").addEventListener("change", () => { addImages($("test-file-input").files); $("test-file-input").value = ""; });
  const upload = $("test-upload-area"); let dragDepth = 0;
  document.addEventListener("dragover", (event) => { if ([...(event.dataTransfer?.types || [])].includes("Files")) event.preventDefault(); });
  document.addEventListener("drop", (event) => { if (event.dataTransfer?.files.length) event.preventDefault(); });
  upload.addEventListener("dragenter", (event) => { event.preventDefault(); if (!locked()) { dragDepth++; upload.classList.add("dragging"); } });
  upload.addEventListener("dragleave", () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) upload.classList.remove("dragging"); });
  upload.addEventListener("dragover", (event) => event.preventDefault());
  upload.addEventListener("drop", (event) => { event.preventDefault(); dragDepth = 0; upload.classList.remove("dragging"); addImages(event.dataTransfer?.files || []); });
  document.addEventListener("paste", (event) => { if (!state.selected?.endsWith("_expert_with_confidence") || locked()) return; const files = [...(event.clipboardData?.items || [])].filter((item) => item.kind === "file").map((item) => item.getAsFile()).filter(Boolean); if (files.length) { event.preventDefault(); addImages(files); } });
  async function initialize() {
    try {
      setConfig(await api("/api/tool-tests/config")); const runs = await history();
      let last; try { last = localStorage.getItem("ama-tool-test-job"); } catch { /* Storage is optional. */ }
      if (last && runs.some((item) => item.id === last)) { $("report-select").value = last; await selectReport(last); }
    } catch (error) { notify(`无法初始化工具测试：${error.message} 请确认本地服务并刷新页面。`, true); }
    setInterval(() => { poll(); updateDuration(); }, 900);
  }
  initialize();
})();
