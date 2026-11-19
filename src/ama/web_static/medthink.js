"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const state = {config: null, cases: [], current: null, reference: null, run: null,
    selected: new Set(), events: new Set(), steps: new Map(), sequence: 0,
    active: null, checkingActive: false, loading: false, sending: false, polling: false, token: 0, networkError: false, activity: null, lastSync: null, imagesRead: new Set(), initialRequest: null};
  const names = {running: "执行中", completed: "已完成", failed: "执行失败", interrupted: "已中断"};
  function el(tag, cls = "", text = null) {
    const node = document.createElement(tag); if (cls) node.className = cls;
    if (text !== null && text !== undefined) node.textContent = String(text); return node;
  }
  function pretty(value) {
    if (typeof value === "string") { try { return JSON.stringify(JSON.parse(value), null, 2); } catch { return value; } }
    return value == null ? "—" : JSON.stringify(value, null, 2);
  }
  function notify(text, failed = false) {
    $("notice-text").textContent = text; $("notice").hidden = !text; $("notice").classList.toggle("error", failed);
  }
  function appendInline(parent, text) {
    // Parse a deliberately small Markdown subset into DOM nodes. HTML from a
    // model is always literal text, and links only accept HTTP(S) protocols.
    const tokens = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\)|https?:\/\/[^\s<>)\]]+)/g;
    let previous = 0;
    for (const match of text.matchAll(tokens)) {
      parent.append(document.createTextNode(text.slice(previous, match.index)));
      const token = match[0];
      if (token.startsWith("`")) parent.append(el("code", "", token.slice(1, -1)));
      else if (token.startsWith("**")) parent.append(el("strong", "", token.slice(2, -2)));
      else {
        const link = /^\[([^\]]+)\]\((.+)\)$/.exec(token);
        const destination = link ? link[2] : token;
        try {
          const url = new URL(destination);
          if (!["http:", "https:"].includes(url.protocol)) throw new Error("Unsupported link");
          const anchor = el("a", "", link ? link[1] : token);
          anchor.href = url.href; anchor.target = "_blank"; anchor.rel = "noopener noreferrer";
          parent.append(anchor);
        } catch { parent.append(document.createTextNode(token)); }
      }
      previous = match.index + token.length;
    }
    parent.append(document.createTextNode(text.slice(previous)));
  }
  function markdown(text) {
    const container = el("div", "message-text markdown");
    const lines = String(text).replace(/\r\n/g, "\n").split("\n");
    let paragraph = [], list = null, code = null;
    const flush = () => {
      if (paragraph.length) { const node = el("p"); appendInline(node, paragraph.join("\n")); container.append(node); paragraph = []; }
      list = null;
    };
    for (const line of lines) {
      if (/^\s*```/.test(line)) {
        flush();
        if (code) code = null;
        else { const pre = el("pre"); code = el("code"); pre.append(code); container.append(pre); }
        continue;
      }
      if (code) { code.append(document.createTextNode(`${line}\n`)); continue; }
      if (!line.trim()) { flush(); continue; }
      const heading = /^(#{1,6})\s+(.+)$/.exec(line);
      if (heading) { flush(); const node = el(`h${Math.min(heading[1].length + 2, 6)}`); appendInline(node, heading[2]); container.append(node); continue; }
      const bullet = /^\s*([-*+]|\d+[.)])\s+(.+)$/.exec(line);
      if (bullet) {
        if (paragraph.length) flush();
        const kind = /^\d/.test(bullet[1]) ? "ol" : "ul";
        if (!list || list.tagName.toLowerCase() !== kind) {
          list = el(kind);
          if (kind === "ol") list.start = parseInt(bullet[1], 10);
          container.append(list);
        }
        const item = el("li"); appendInline(item, bullet[2]); list.append(item); continue;
      }
      if (/^\s*([-*_])\1{2,}\s*$/.test(line)) { flush(); container.append(el("hr")); continue; }
      list = null; paragraph.push(line);
    }
    flush(); return container;
  }
  async function api(path, payload) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), payload ? 60000 : 30000);
    try {
      const response = await fetch(path, {cache: "no-store", signal: controller.signal,
        ...(payload ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)} : {})});
      const value = await response.json();
      if (!response.ok) { const error = new Error(value.error || `HTTP ${response.status}`); error.status = response.status; throw error; }
      return value;
    } catch (error) { if (error.name === "AbortError") throw new Error("本地请求超时，请检查服务状态。"); throw error; }
    finally { clearTimeout(timer); }
  }
  const casePath = () => `/api/medthink/cases/${encodeURIComponent(state.current.id)}`;
  const busy = () => state.loading || state.sending;
  function controls() {
    $("case-fields").disabled = !state.config || busy();
    $("run-case").disabled = !state.current || busy() || !!state.active;
    $("run-case").textContent = state.sending ? "正在提交…" : state.active ? "等待当前测试完成…" : "运行 Agent ↗";
    const vision = document.querySelector('#case-tools input[value$="_expert_with_confidence"]:checked');
    $("image-policy").textContent = `主 Agent：全部图片 ID + ${state.selected.size} 张直接附图。工具环境：保留病例全部 ${state.current?.images.length || 0} 张原图。` + (vision ? "Agent 自主决定何时调用通用影像专家，按 ID 读图，获得描述和 SII 质量分。" : "通用影像专家未启用；原图仍保留在环境中。");
    $("case-run-history").disabled = busy();
    $("active-run-note").hidden = !state.active;
    $("active-run-text").textContent = state.active ? `病例 ${state.active.case_number} 正在后台运行，可以继续选择其他病例。` : "";
    $("view-active-run").disabled = busy();
    $("export-run").disabled = !state.run;
    $("reveal-reference").disabled = !state.current || state.loading;
    $("previous-case").disabled = busy() || !state.current || state.current.number <= 1;
    $("next-case").disabled = busy() || !state.current || state.current.number >= state.cases.length;
    $("selected-count").textContent = state.current ? `直接附图 ${state.selected.size} / ${state.current.images.length} · 全部 ID 始终提供` : "";
    $("config-summary").textContent = `${$("case-model").value || "—"} · Thinking ${$("case-thinking").checked ? "开" : "关"}`;
  }
  function options(items, selected = null) {
    return items.map(item => { const node = el("option", "", `${String(item.number).padStart(3, "0")} · ${item.title} · ${item.image_count} 图`); node.value = item.id; node.selected = item.id === selected; return node; });
  }
  function filterCases() {
    const query = $("case-search").value.trim().toLowerCase();
    // The index deliberately contains no answers, discussion or captions.
    const rows = state.cases.filter(item => !query || `${item.number} ${item.title} ${item.id} ${item.search_text || ""}`.toLowerCase().includes(query));
    const nodes = options(rows, state.current?.id);
    if (!nodes.length) { const node = el("option", "", "没有匹配病例"); node.value = ""; nodes.push(node); }
    else if (!rows.some(item => item.id === state.current?.id)) { const node = el("option", "", "选择搜索结果…"); node.value = ""; node.selected = true; nodes.unshift(node); }
    $("case-select").replaceChildren(...nodes);
  }
  function resetResult() {
    try { localStorage.removeItem("ama-medthink-run"); } catch { /* optional */ }
    state.run = null; state.reference = null; state.sequence = 0; state.events.clear(); state.steps.clear(); state.activity = null; state.imagesRead.clear();
    state.initialRequest = null; $("raw-input").hidden = true; $("raw-input").open = true;
    $("raw-input-text").textContent = "正在等待首个模型请求…"; $("raw-input-json").textContent = "";
    $("raw-input-meta").textContent = "请求构造完成后立即显示，无需等待模型回答。";
    $("case-trace").replaceChildren(el("p", "trace-placeholder", "执行记录将在这里逐步出现。"));
    $("trace-count").textContent = "0 步 · 0 次工具调用";
    $("agent-answer").textContent = "选择左侧病例，点击「运行 Agent」。";
    $("run-status").textContent = "待运行"; $("run-status").className = "badge";
    $("predicted-choice").textContent = "—"; $("prediction-note").textContent = "等待本例运行。";
    $("expected-choice").textContent = "?"; $("expected-text").hidden = true;
    $("reveal-reference").hidden = false; $("reference-detail").hidden = true;
    $("verdict").className = "case-verdict"; $("verdict").textContent = "简答题对照标准诊断与解释，诊断及推理质量由人工评阅。";
    $("live-progress").hidden = true; $("effective-system").textContent = $("case-system").value; $("effective-tools").textContent = "运行后显示实际注册定义。"; $("input-preview").hidden = true; $("elapsed-label").textContent = "";
    $("run-meta").textContent = "每次运行使用独立 Agent 会话。";
    $("case-record-path").textContent = "完整记录保存在本地，可导出 JSON。";
    $("case-run-history").value = "";
  }
  function showImage(image) {
    $("viewer-image").src = image.url; $("viewer-image").alt = image.label;
    $("image-viewer").showModal();
  }
  function renderImages() {
    $("case-images").replaceChildren(...state.current.images.map((image, index) => {
      const card = el("div", "case-image");
      const open = el("button", "image-open"); open.type = "button"; open.title = `放大${image.label}`;
      const img = el("img"); img.src = image.url; img.alt = image.label; img.loading = "lazy"; open.append(img);
      open.addEventListener("click", () => showImage(image));
      const label = el("label"); const input = el("input"); input.type = "checkbox"; input.checked = state.selected.has(image.index); input.value = image.index;
      input.addEventListener("change", () => { if (input.checked) state.selected.add(image.index); else state.selected.delete(image.index); controls(); });
      label.append(input, document.createTextNode(`直接附图 image-${index + 1}`));
      card.append(open, label); return card;
    }));
  }
  async function selectCase(id) {
    if (!id) return;
    const token = ++state.token; state.loading = true; controls();
    $("case-loading").hidden = false; $("case-content").hidden = true;
    try {
      const [current, options] = await Promise.all([api(`/api/medthink/cases/${encodeURIComponent(id)}`), api(`/api/medthink/cases/${encodeURIComponent(id)}/options`).catch(() => null)]);
      if (token !== state.token) return;
      state.current = current; state.selected = new Set(); resetResult();
      state.current.options = options || {};
      if (!options) $("case-task-type").value = "short_answer";
      renderAnswerOptions();
      $("clinical-history").textContent = current.clinical_history || "未提供病史。";
      $("imaging-findings").textContent = current.imaging_findings || "未提供影像描述。";
      $("include-findings").checked = false; $("case-instruction").value = "";
      $("case-question").textContent = current.question;
      $("longitudinal-note").hidden = !current.is_longitudinal;
      $("longitudinal-note").textContent = `纵向病例 · ${current.timepoint_count || "—"} 个时间点 · ${current.interval_text || "未标注间隔"}`;
      $("case-position").textContent = `${current.number} / ${state.cases.length}`;
      filterCases(); renderImages(); $("case-content").hidden = false;
    } catch (error) { state.current = null; notify(`病例读取失败：${error.message}`, true); }
    finally { if (token === state.token) { state.loading = false; $("case-loading").hidden = true; controls(); } }
  }
  function renderAnswerOptions() {
    const box = $("case-answer-options");
    box.hidden = $("case-task-type").value !== "multiple_choice";
    box.replaceChildren(...Object.entries(state.current?.options || {}).map(([letter, text]) => el("p", "", `${letter}. ${text}`)));
  }
  function reveal(reference) {
    state.reference = reference; $("expected-choice").textContent = reference.correct_answer_text || "未提供标准诊断";
    $("expected-text").textContent = "仅供对照，不发送给模型。"; $("expected-text").hidden = false; $("reveal-reference").hidden = true;
    $("reference-detail").hidden = false;
    const nodes = [el("strong", "", reference.title || "标准解释"), el("p", "", reference.discussion || "数据集未提供讨论。")];
    const classes = [reference["ICD Chapter"], reference["ICD Block"], reference["ICD Category"]].filter(Boolean);
    if (classes.length) nodes.push(el("p", "", `ICD 分类：${classes.join(" / ")}`));
    $("reference-content").replaceChildren(...nodes);
  }
  function configure(config) {
    if (config.model) $("case-model").value = state.config.models.some(m => m.id === config.model) ? config.model : state.config.defaults.model;
    if (typeof config.system === "string") {
      const guidance = state.config.tool_confidence_guidance;
      $("case-system").value = guidance && !config.system.includes(guidance)
        ? `${config.system.trimEnd()}\n\n${guidance}` : config.system;
    }
    if (typeof config.thinking === "boolean") $("case-thinking").checked = config.thinking;
    if (Number.isFinite(config.temperature)) $("case-temperature").value = config.temperature;
    if (Number.isFinite(config.max_calls)) $("case-max-calls").value = config.max_calls;
    document.querySelectorAll("#case-tools input").forEach(node => { node.checked = !Array.isArray(config.tools) || config.tools.includes(node.value); });
    controls();
  }
  function readConfig() {
    const temperature = Number($("case-temperature").value); const maxCalls = Number($("case-max-calls").value);
    if (!Number.isFinite(temperature) || temperature < 0 || temperature > 2) throw new Error("Temperature 需要在 0 到 2 之间。");
    if (!Number.isInteger(maxCalls) || maxCalls < 1 || maxCalls > 32) throw new Error("调用上限需要是 1 到 32 之间的整数。");
    return {model: $("case-model").value, system: $("case-system").value, thinking: $("case-thinking").checked,
      temperature, max_calls: maxCalls, tools: [...document.querySelectorAll("#case-tools input:checked")].map(node => node.value)};
  }
  async function history() {
    const result = await api("/api/medthink/runs");
    state.active = result.runs.find(run => run.id === result.active) || null; controls();
    const blank = el("option", "", "新的测试"); blank.value = "";
    $("case-run-history").replaceChildren(blank, ...result.runs.map(run => {
      const time = new Date(run.created_at).toLocaleString("zh-CN", {month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit"});
      const option = el("option", "", `${time} · 病例 ${run.case_number} · ${run.task_type === "short_answer" ? "简答" : "历史选择题"} · ${names[run.status] || run.status}`); option.value = run.id; return option;
    }));
    $("case-run-history").value = state.run?.id || ""; return result;
  }
  function detail(card, label, value, cls = "", open = false) {
    const node = el("details", `trace-detail ${cls}`); node.open = open;
    node.append(el("summary", "", label), el("pre", "trace-code", pretty(value))); card.append(node); return node;
  }
  function step(event) {
    const key = event.step || 0; if (state.steps.has(key)) return state.steps.get(key);
    if (!state.steps.size) $("case-trace").replaceChildren();
    const card = el("article", "step-card running"); const heading = el("div", "step-heading");
    const status = el("span", "step-state", "等待模型"); heading.append(el("span", "step-number", String(key).padStart(2, "0")), el("span", "", `Step ${key}`), status); card.append(heading);
    const ref = {card, status}; state.steps.set(key, ref); $("case-trace").append(card); return ref;
  }
  function events(items) {
    for (const event of items) {
      if (state.events.has(event.sequence)) continue;
      state.events.add(event.sequence); state.sequence = Math.max(state.sequence, event.sequence);
      if (event.kind === "model_start") { step(event); state.activity = {label: `Step ${event.step} · 模型推理 / 等待完整响应`, time: event.time}; }
      if (event.kind === "model_request") {
        if (event.step === 1) renderRawInput(event);
        detail(step(event).card, "原始 API 请求 · 本步完整输入", event.payload);
      }
      if (event.kind === "model_response") {
        const ref = step(event); ref.card.classList.remove("running"); ref.status.textContent = event.tool_calls?.length ? "调用工具" : "模型已回答";
        const seconds = Number.isFinite(event.duration_ms) ? `${(event.duration_ms / 1000).toFixed(1)}s` : "";
        ref.card.append(el("div", "step-meta", `${event.model || ""} · ${seconds} · ${event.finish_reason || ""}`));
        detail(ref.card, event.reasoning_content ? "Reasoning · 模型推理" : "Reasoning · 未返回", event.reasoning_content || "此响应未返回 reasoning_content。", "reasoning");
        if (event.content) detail(ref.card, event.tool_calls?.length ? "模型说明" : "模型输出", event.content);
      } else if (event.kind === "tool_call") {
        state.activity = {label: `${event.name} · 工具执行中`, time: event.time}; const ref = step(event); ref.status.textContent = `${event.name} 执行中`; ref.card.classList.add("running");
        detail(ref.card, `${event.name} · 调用参数`, event.arguments, "tool", true);
      } else if (event.kind === "tool_result") {
        let toolError = event.status === "error" || event.metadata?.status === "error";
        let value;
        try { value = JSON.parse(String(event.content).split("\nCiteable evidence IDs:")[0]); toolError ||= !!value && !Array.isArray(value) && typeof value === "object" && Object.prototype.hasOwnProperty.call(value, "error"); } catch { /* Plain text is displayed as returned. */ }
        if ((event.name === "analyze_images" || event.name?.endsWith("_expert_with_confidence")) && event.metadata?.status === "completed") (event.metadata.image_ids || []).forEach(id => state.imagesRead.add(id));
        const ref = step(event); ref.card.classList.remove("running"); ref.status.textContent = toolError ? "工具报错" : "工具已返回";
        if (toolError) ref.card.classList.add("failed");
        if (!toolError && event.name === "image_expert_with_confidence" && value?.analysis) {
          const score = Number.isFinite(value.confidence) ? value.confidence.toFixed(3) + " / 1" : "不可用";
          ref.card.append(el("div", "sii-score", "SII 描述质量分 " + score));
          detail(ref.card, "影像描述", value.analysis, "tool", true);
        }
        detail(ref.card, `${event.name} · ${toolError ? "错误" : "返回结果"}`, event.content, toolError ? "error" : "tool");
        if (event.metadata?.reasoning_content) detail(ref.card, "视觉专家 · Reasoning", event.metadata.reasoning_content, "expert");
        if (event.metadata && Object.keys(event.metadata).length) detail(ref.card, "工具 Metadata", event.metadata);
      } else if (event.kind === "agent_error") {
        detail(step(event).card, "执行错误", event.error, "error", true);
      }
    }
    const toolCalls = [...$("case-trace").querySelectorAll(".trace-detail.tool summary")].filter(node => node.textContent.includes("调用参数")).length;
    $("trace-count").textContent = `${state.steps.size} 步 · ${toolCalls} 次工具调用`; elapsed();
  }
  function renderRawInput(request) {
    if (!request?.payload || state.initialRequest) return;
    state.initialRequest = request;
    const payload = request.payload;
    const sections = payload.messages.map((message, index) => {
      const value = typeof message.content === "string" ? message.content : Array.isArray(message.content)
        ? message.content.map(part => part.type === "text" ? part.text : pretty(part)).join("\n\n") : "";
      const extra = Object.fromEntries(Object.entries(message).filter(([key]) => !["role", "content"].includes(key)));
      return `[消息 ${index + 1} · ${message.role}]\n${value}${Object.keys(extra).length ? `\n${pretty(extra)}` : ""}`;
    });
    sections.push(`[工具定义 · tools]\n${pretty(payload.tools || [])}`);
    $("raw-input").hidden = false;
    $("raw-input-meta").textContent = `首个请求已记录 · ${request.endpoint} · ${payload.messages.length} 条消息 · ${(payload.tools || []).length} 个工具。下方按 API 消息顺序拼接展示；生成参数仅保留在下方原始 API JSON 中，不属于提示词。`;
    $("raw-input-text").textContent = sections.join("\n\n────────────────────\n\n");
    $("raw-input-json").textContent = pretty(payload);
  }
  function renderRun(run) {
    if (run.status === "running") state.active = run;
    else if (state.active?.id === run.id) state.active = null;
    state.run = run; $("run-status").textContent = names[run.status] || run.status; $("run-status").className = `badge ${run.status}`;
    const imageMode = run.schema_version >= 3 ? `工具环境 ${run.image_indices.length} 张 · Agent 直接附图 ${(run.agent_image_indices || []).length} 张` : `${run.image_delivery === "tool_only" ? "工具可读" : "历史直接输入"} ${run.image_indices.length}/${run.total_images} 张图`;
    $("run-meta").textContent = `${run.task_type === "short_answer" ? "简答题" : "选择题"} · 病例 ${run.case_number} · ${run.model} · ${imageMode} · 影像描述${run.include_findings ? "已包含（可能含诊断）" : "未包含"}`;
    $("case-record-path").textContent = `记录 · ${run.run_dir}`; $("effective-system").textContent = run.effective_system || "正在读取本次会话实际提示词…"; $("effective-tools").textContent = pretty(run.tool_definitions || "历史记录请查看导出的 tools 定义。"); $("live-progress").hidden = run.status !== "running";
    $("input-preview").hidden = false; $("sent-prompt").textContent = run.prompt;
    $("sent-images").textContent = run.image_mapping.map(image => `${image.evidence_id} ← 原图 ${String(image.source_image_index).padStart(2, "0")}${image.sent_to_agent ? "（直接附图）" : "（仅 ID）"}`).join(" · ");
    $("raw-input").hidden = false;
    if (run.initial_request) renderRawInput(run.initial_request);
    else if (!state.initialRequest && run.status !== "running") {
      $("raw-input-meta").textContent = "此记录没有捕获原始 API 请求。下方保留旧文字记录；新运行会在发送前完整记录。";
      $("raw-input-text").textContent = "原始请求未记录，不能用当前配置冒充历史输入。";
    }
    if (run.status === "running") { $("agent-answer").textContent = "Agent 正在阅读病例并推理。每次响应后，执行过程会更新。"; $("prediction-note").textContent = "正在生成…"; }
    else if (run.status === "completed") {
      $("agent-answer").replaceChildren(markdown(run.answer || "—"));
      $("predicted-choice").textContent = run.task_type === "short_answer" ? (run.comparison?.predicted_diagnosis || "见下方完整回答") : `选项 ${run.comparison?.predicted_choice || "?"}`;
      $("prediction-note").textContent = run.comparison?.note || "请人工对照。";
      reveal(run.reference);
      const match = run.task_type === "short_answer" ? null : run.comparison?.correct;
      $("verdict").className = `case-verdict ${match === true ? "match" : match === false ? "mismatch" : ""}`;
      $("verdict").textContent = match === true ? "✓ 选项与标准答案一致。推理内容仍需人工评阅。" : match === false ? "选项与标准答案不同，请结合原图和标准讨论核对原因。" : "简答题 · 请对照标准诊断、影像及讨论人工评阅，不自动按字面判分。";
      if (run.tool_policy === "vision_first" && !run.tool_requirement_met) { $("verdict").textContent += " 本次未返回要求的工具调用，请检查执行记录。"; }
      if (run.unread_image_ids?.length) { $("verdict").textContent += ` 尚未成功读取 ${run.unread_image_ids.length} 张图：${run.unread_image_ids.join(", ")}。`; }
    } else {
      $("agent-answer").textContent = run.error || "本次运行中断，记录已保留。";
      $("prediction-note").textContent = "运行未完成，不进行诊断判分。";
      $("verdict").className = "case-verdict failed"; $("verdict").textContent = run.error || "执行中断，请重新运行。";
    }
    try { localStorage.setItem("ama-medthink-run", run.id); } catch { /* optional */ }
    controls(); elapsed();
  }
  function elapsed() {
    if (!state.run) return;
    const finish = state.run.finished_at ? new Date(state.run.finished_at).getTime() : Date.now();
    $("live-stage").textContent = state.activity?.label || "准备病例 / 等待模型启动";
    const wait = Math.max(0, (Date.now() - new Date(state.activity?.time || state.run.created_at).getTime()) / 1000);
    $("live-wait").textContent = `本阶段 ${wait.toFixed(0)}s`;
    $("live-description").textContent = `已成功读取 ${state.imagesRead.size}/${state.run.image_indices.length} 张图。非逐 token 流式展示，响应返回后显示 Reasoning；单次模型请求超时 ${state.run.model_timeout_seconds || 600}s。${state.lastSync ? ` 最近同步 ${new Date(state.lastSync).toLocaleTimeString("zh-CN")}。` : ""}`;
    $("elapsed-label").textContent = `${Math.max(0, (finish - new Date(state.run.created_at).getTime()) / 1000).toFixed(1)}s`;
  }
  async function refreshRun() {
    if (!state.run || state.polling) return;
    state.polling = true; const id = state.run.id;
    try {
      const [run, snapshot] = await Promise.all([api(`/api/medthink/runs/${id}`), api(`/api/sessions/${id}?after=${state.sequence}`)]);
      if (state.run?.id !== id) return;
      state.lastSync = Date.now(); const wasRunning = state.run.status === "running"; events(snapshot.events || []); renderRun(run);
      if (state.networkError) { notify(""); state.networkError = false; }
      if (wasRunning && run.status !== "running") await history();
    } catch (error) { state.networkError = true; notify(`记录同步失败：${error.message}；正在重试，不会重复提交。`, true); }
    finally { state.polling = false; }
  }
  async function refreshActive() {
    if (!state.active || state.active.id === state.run?.id || state.checkingActive) return;
    state.checkingActive = true; const id = state.active.id;
    try {
      const run = await api(`/api/medthink/runs/${id}`);
      if (state.active?.id !== id) return;
      state.active = run.status === "running" ? run : null; controls();
      if (!state.active) { notify(`病例 ${run.case_number} ${names[run.status] || run.status}，可在历史测试中查看。`); await history(); }
    } catch (error) { notify(`后台测试状态同步失败：${error.message}`, true); }
    finally { state.checkingActive = false; }
  }
  async function loadRun(id) {
    if (!id) { resetResult(); $("case-instruction").value = ""; state.selected = new Set(); if (state.current) renderImages(); configure({...state.config.defaults, ...state.config.medthink_defaults}); controls(); return; }
    state.loading = true; controls();
    try {
      const run = await api(`/api/medthink/runs/${encodeURIComponent(id)}`);
      $("case-search").value = ""; await selectCase(run.case_id);
      if (!state.current) return;
      state.selected = new Set(run.agent_image_indices || []); renderImages(); configure({...run.config, system: run.prompt_language === "en" && !(run.base_system || run.config.system).startsWith("You are the AMA medical case analysis agent.") ? (run.base_system || run.config.system) : state.config.medthink_defaults.system});
      $("include-findings").checked = run.include_findings; $("case-instruction").value = run.instruction || "";
      $("case-task-type").value = run.task_type === "multiple_choice" ? "multiple_choice" : "short_answer"; renderAnswerOptions();
      renderRun(run); const snapshot = await api(`/api/sessions/${run.id}`); events(snapshot.events || []); if (!run.effective_system) $("effective-system").textContent = snapshot.effective_system || "未记录";
      $("case-run-history").value = run.id;
    } catch (error) { notify(`测试记录读取失败：${error.message}`, true); }
    finally { state.loading = false; controls(); }
  }
  async function start() {
    if (busy() || state.active || !state.current) return;
    let payload;
    try { payload = {case_id: state.current.id, task_type: $("case-task-type").value, agent_image_indices: [...state.selected], include_findings: false, instruction: $("case-instruction").value, config: readConfig()}; }
    catch (error) { notify(error.message, true); return; }
    state.sending = true; controls(); notify("");
    try {
      const run = await api("/api/medthink/runs", payload); resetResult(); renderRun(run); $("raw-input").scrollIntoView({behavior: "smooth", block: "start"}); await refreshRun(); await history();
    } catch (error) {
      notify(`提交未确认：${error.message}。正在检查服务器上的测试记录。`, true);
      try { const result = await history(); if (result.active) await loadRun(result.active); } catch { /* Keep the original error visible. */ }
    } finally { state.sending = false; controls(); }
  }
  $("notice-close").addEventListener("click", () => notify(""));
  $("case-search").addEventListener("input", filterCases);
  $("case-select").addEventListener("change", () => selectCase($("case-select").value));
  $("previous-case").addEventListener("click", () => { $("case-search").value = ""; selectCase(state.cases[state.current.number - 2].id); });
  $("next-case").addEventListener("click", () => { $("case-search").value = ""; selectCase(state.cases[state.current.number].id); });
  $("random-case").addEventListener("click", () => { $("case-search").value = ""; selectCase(state.cases[Math.floor(Math.random() * state.cases.length)].id); });
  $("select-all-images").addEventListener("click", () => { state.selected = state.selected.size === state.current.images.length ? new Set() : new Set(state.current.images.map(image => image.index)); renderImages(); controls(); });
  $("case-tools").addEventListener("change", controls);
  $("case-model").addEventListener("change", controls); $("case-thinking").addEventListener("change", controls);
  $("run-case").addEventListener("click", start);
  $("view-active-run").addEventListener("click", () => { if (state.active) loadRun(state.active.id); });
  $("sync-run").addEventListener("click", refreshRun);
  $("case-system").addEventListener("input", () => { if (!state.run) $("effective-system").textContent = $("case-system").value; });
  $("reveal-reference").addEventListener("click", async () => { try { reveal(await api(`${casePath()}/reference`)); } catch (error) { notify(error.message, true); } });
  $("case-run-history").addEventListener("change", () => loadRun($("case-run-history").value));
  $("case-task-type").addEventListener("change", renderAnswerOptions);
  $("export-run").addEventListener("click", () => { if (state.run) window.location.assign(`/api/medthink/runs/${state.run.id}/export`); });
  $("close-viewer").addEventListener("click", () => $("image-viewer").close());
  $("image-viewer").addEventListener("click", event => { if (event.target === $("image-viewer")) $("image-viewer").close(); });
  setInterval(() => { elapsed(); if (state.run?.status === "running" || state.networkError) refreshRun(); }, 1200);
  setInterval(refreshActive, 3000);
  async function init() {
    try {
      const [config, dataset] = await Promise.all([api("/api/config"), api("/api/medthink/cases")]);
      state.config = config; state.cases = dataset.cases; $("dataset-count").textContent = dataset.total;
      $("case-model").replaceChildren(...config.models.map(model => { const option = el("option", "", model.label); option.value = model.id; return option; }));
      $("case-tools").replaceChildren(...config.tools.map(tool => { const label = el("label"); const input = el("input"); input.type = "checkbox"; input.value = tool.name; input.checked = true; label.append(input, document.createTextNode(tool.name)); label.title = tool.description; return label; }));
      configure({...config.defaults, ...config.medthink_defaults}); filterCases();
      const listing = await history(); const last = listing.active;
      // Resume actual work; completed historical prompts/tools remain in history.
      if (last && listing.runs.some(run => run.id === last && run.status === "running")) await loadRun(last);
      else if (state.cases.length) await selectCase(state.cases[0].id);
      else notify("本地测试集没有病例。", true);
    } catch (error) { $("case-loading").textContent = "无法读取病例。"; notify(`初始化失败：${error.message}`, true); }
    controls();
  }
  init();
})();
