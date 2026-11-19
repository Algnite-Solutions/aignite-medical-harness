"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const state = {
    config: null, session: null, sequence: 0, events: [], steps: new Map(),
    files: [], example: false, sending: false, reading: false, loading: false,
    polling: false, selection: 0, turnStarted: null, tokens: 0, hasUsage: false,
    duration: 0, lastFinal: null, pending: null, timer: null, healthTimer: null, networkError: false,
  };
  const SII_TOOL = "image_expert_with_confidence";
  const labels = {
    image_expert_with_confidence: "通用影像专家＋SII",
    pubmed_search: "PubMed 医学文献检索", guideline_search: "指南索引与在线检索",
    paper_fulltext: "开放论文全文与章节", clinical_trial_search: "临床试验注册信息",
    analyze_images: "Qwen 视觉专家分析",
  };
  const statusLabels = {idle: "就绪", running: "执行中", failed: "已停止", archived: "历史记录"};

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }
  function notice(text, error = false) {
    $("notice-text").textContent = text;
    $("notice").classList.toggle("error", error);
    $("notice").hidden = !text;
  }
  function formatJSON(value) {
    if (typeof value === "string") {
      try { return JSON.stringify(JSON.parse(value), null, 2); } catch { return value; }
    }
    return value == null ? "—" : JSON.stringify(value, null, 2);
  }
  function formatDuration(ms) {
    if (!Number.isFinite(ms)) return "—";
    return ms < 1000 ? `${Math.round(ms)}ms` : `${(ms / 1000).toFixed(1)}s`;
  }
  function formatTime(value) {
    const time = new Date(value);
    return Number.isNaN(time.getTime()) ? "" : time.toLocaleTimeString("zh-CN", {hour: "2-digit", minute: "2-digit"});
  }
  async function request(path, options = {}) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), options.method === "POST" ? 60000 : 20000);
    try {
      const response = await fetch(path, {
        cache: "no-store", ...options, signal: controller.signal,
        headers: {"Content-Type": "application/json", ...(options.headers || {})},
      });
      let body;
      try { body = await response.json(); } catch { body = null; }
      if (!response.ok) {
        const error = new Error(body?.error || body?.detail || `请求失败（HTTP ${response.status}）`);
        error.httpStatus = response.status;
        throw error;
      }
      if (!body || typeof body !== "object") throw new Error("服务器返回了无法读取的响应。");
      return body;
    } catch (error) {
      if (error.name === "AbortError") throw new Error("本地服务请求超时。");
      throw error;
    } finally {
      clearTimeout(timeout);
    }
  }
  function sessionPath(id = state.session?.id) {
    return `/api/sessions/${encodeURIComponent(id)}`;
  }
  function isReadOnly() { return ["failed", "archived"].includes(state.session?.status); }
  function busy() { return state.sending || state.reading || state.loading || state.session?.status === "running"; }
  function canCompose() { return !!state.config && !busy() && !isReadOnly() && !state.pending; }

  function updateControls() {
    const editable = canCompose();
    $("config-fields").disabled = !state.config || !!state.session || busy();
    $("message-input").disabled = !editable;
    $("attach-button").disabled = !editable;
    $("example-button").disabled = !editable;
    $("file-input").disabled = !editable;
    $("remove-example").disabled = !editable;
    $("send-button").disabled = !editable || !( $("message-input").value.trim() || state.files.length || state.example );
    $("send-label").textContent = state.reading ? "读取中" : state.sending ? "提交中" : state.session?.status === "running" ? "执行中" : "发送";
    $("new-session").disabled = state.sending || state.reading || state.loading;
    $("history-select").disabled = state.sending || state.reading || state.loading;
    $("export-button").disabled = !state.session || state.loading;
    document.querySelectorAll(".image-preview button").forEach((node) => { node.disabled = !editable; });
    document.querySelectorAll(".starter").forEach((node) => { node.disabled = !editable; });
    $("config-note").textContent = state.session ? "本会话配置已固定；新建会话可调整参数。" : "配置将在发送第一条消息时生效。";
    $("readonly-note").hidden = !isReadOnly();
    $("readonly-text").textContent = state.session?.status === "archived" ? "你正在查看历史记录。新建会话即可输入。" : "本会话已停止。记录已保留，请新建会话后继续。";
    $("composer-new-session").disabled = state.sending || state.reading || state.loading;
    const status = state.session?.status || "idle";
    $("session-status").textContent = statusLabels[status] || status;
    $("session-status").className = `badge ${status}`;
    $("waiting").hidden = status !== "running" && !state.sending;
    $("session-title").textContent = state.session?.title || "新的会话";
    $("record-label").textContent = state.session?.run_dir ? `记录 · ${state.session.run_dir}` : "会话记录保存在服务端，可导出 JSON";
    $("record-label").title = state.session?.run_dir || "";
    $("welcome").hidden = state.events.some((event) => event.kind === "user_message") || state.sending;
  }

  function readConfiguration() {
    const temperature = Number($("temperature").value);
    const maxCalls = Number($("max-calls").value);
    if (!Number.isFinite(temperature) || temperature < 0 || temperature > 2) throw new Error("Temperature 需要在 0 到 2 之间。");
    if (!Number.isInteger(maxCalls) || maxCalls < 1 || maxCalls > 32) throw new Error("每轮调用上限需要是 1 到 32 之间的整数。");
    return {
      model: $("model-select").value, system: $("system-prompt").value,
      thinking: $("thinking-toggle").checked, temperature, max_calls: maxCalls,
      tools: [...document.querySelectorAll("#tool-options input:checked")].map((input) => input.value),
    };
  }
  function applyConfiguration(config = {}) {
    if (config.model) $("model-select").value = state.config.models.some(m => m.id === config.model) ? config.model : state.config.defaults.model;
    if (typeof config.system === "string") $("system-prompt").value = config.system;
    if (typeof config.thinking === "boolean") $("thinking-toggle").checked = config.thinking;
    if (Number.isFinite(config.temperature)) $("temperature").value = config.temperature;
    if (Number.isFinite(config.max_calls)) $("max-calls").value = config.max_calls;
    document.querySelectorAll("#tool-options input").forEach((input) => {
      input.checked = Array.isArray(config.tools) ? config.tools.includes(input.value) : true;
    });
    updateModelLabel();
    updateToolCount();
  }
  function updateModelLabel() {
    const model = state.config?.models.find((item) => item.id === $("model-select").value);
    const poolSize = state.config?.server_model_pool?.replicas;
    $("model-endpoint").textContent = poolSize ? poolSize + " GPU 共享池 · 自动分配" : model?.base_urls ? `${model.base_urls.length} GPU 共享池 · 自动分配` : model?.base_url || "";
    $("model-endpoint").title = model?.base_urls ? model.base_urls.join("\n") : model?.base_url || "";
  }
  function updateToolCount() {
    const count = document.querySelectorAll("#tool-options input:checked").length;
    $("tool-count").textContent = `${count} 个已启用`;
  }
  function populateConfig(config) {
    state.config = config;
    $("model-select").replaceChildren(...config.models.map((model) => {
      const option = el("option", "", model.label || model.id);
      option.value = model.id;
      return option;
    }));
    $("tool-options").replaceChildren(...config.tools.map((tool) => {
      const label = el("label", "tool-option");
      label.title = tool.description || "";
      const input = el("input"); input.type = "checkbox"; input.value = tool.name; input.checked = true;
      input.addEventListener("change", updateToolCount);
      const body = el("span");
      body.append(el("strong", "", labels[tool.name] || tool.name));
      if (tool.name === SII_TOOL) body.append(el("small", "", "单图描述 · 质量分 0–1"));
      label.append(input, body); return label;
    }));
    const limits = config.upload_limits || {max_images: 4, max_bytes: 24 * 1024 * 1024};
    $("upload-hint").textContent = `PNG / JPG · 最多 ${limits.max_images} 张 · 合计 ${Math.round(limits.max_bytes / 1024 / 1024)} MiB`;
    applyConfiguration(config.defaults);
    updateControls();
  }

  async function refreshHealth() {
    $("health-button").disabled = true;
    try {
      const result = await request("/api/health");
      const models = result.models || [];
      const count = models.filter((model) => model.ok).length;
      const all = models.length > 0 && count === models.length;
      const sii = result.sii_service;
      const poolHealthy = !result.total_replicas || result.ready_replicas === result.total_replicas;
      const label = result.total_replicas ? `${result.ready_replicas}/${result.total_replicas} 副本已连接` : all ? "模型已连接" : `${count}/${models.length} 模型可用`;
      $("health-label").textContent = label + (sii ? (sii.ok ? " · SII 在线" : " · SII 不可用") : "");
      $("health-dot").className = "status-dot " + (all && poolHealthy && sii?.ok !== false ? "" : count ? "warning" : "error");
      $("health-button").title = models.map((model) => `${model.id}: ${model.ok ? "已连接" : model.error || "连接失败"}`).join("\n");
    } catch (error) {
      $("health-label").textContent = "连接检查失败";
      $("health-dot").className = "status-dot error";
      $("health-button").title = error.message;
    } finally { $("health-button").disabled = false; }
  }

  async function refreshSessions() {
    const result = await request("/api/sessions");
    const options = [el("option", "", "新的会话")]; options[0].value = "";
    for (const session of result.sessions || []) {
      const option = el("option", "", `${session.title || session.id} · ${statusLabels[session.status] || session.status}`);
      option.value = session.id; options.push(option);
    }
    if (state.session && !options.some((item) => item.value === state.session.id)) {
      const option = el("option", "", state.session.title || state.session.id); option.value = state.session.id; options.push(option);
    }
    $("history-select").replaceChildren(...options);
    $("history-select").value = state.session?.id || "";
  }
  function resetView() {
    state.sequence = 0; state.events = []; state.steps.clear();
    state.tokens = 0; state.hasUsage = false; state.duration = 0; state.lastFinal = null; state.turnStarted = null;
    $("messages").replaceChildren(); $("trace-timeline").replaceChildren();
    $("trace-empty").hidden = false; $("step-count").textContent = "0";
    $("token-count").textContent = "—"; $("duration-count").textContent = "—";
    $("elapsed").textContent = "0s";
    $("waiting-text").textContent = "Agent 正在处理";
  }
  function newSession() {
    if (state.sending || state.loading || state.reading) return;
    state.selection++; state.session = null; state.pending = null;
    resetView(); $("history-select").value = "";
    localStorage.removeItem("ama-lab-session");
    notice(""); updateControls(); $("message-input").focus();
  }
  async function selectSession(id) {
    if (!id) { newSession(); return; }
    const ticket = ++state.selection;
    state.loading = true; updateControls();
    try {
      const snapshot = await request(`${sessionPath(id)}?after=0`);
      if (ticket !== state.selection) return;
      resetView(); state.pending = null;
      state.session = snapshot;
      applyConfiguration({...snapshot.config, model: snapshot.model || snapshot.config?.model});
      ingest(snapshot);
      localStorage.setItem("ama-lab-session", id);
      $("history-select").value = id;
      notice(""); scrollChat(true);
    } catch (error) { notice(`无法读取会话：${error.message}`, true); }
    finally { if (ticket === state.selection) { state.loading = false; updateControls(); } }
  }

  function safeImageUrl(raw) {
    try {
      const url = new URL(raw, window.location.origin);
      if (url.origin === window.location.origin && url.pathname.startsWith("/api/sessions/")) return url.href;
    } catch { /* Untrusted image URLs are not loaded. */ }
    return null;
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
  function addMessage(role, text, images = [], time = null) {
    const article = el("article", `message ${role}`);
    const avatar = el("div", "message-avatar", role === "user" ? "YOU" : role === "error" ? "!" : "a·");
    const body = el("div", "message-main");
    const heading = el("div", "message-heading", role === "user" ? "你" : role === "error" ? "会话提示" : role === "partial" ? "AMA Agent · 输出截断（部分内容）" : "AMA Agent");
    if (time) heading.append(el("time", "", formatTime(time)));
    body.append(heading);
    if (text) body.append(["assistant", "partial"].includes(role) ? markdown(text) : el("div", "message-text", text));
    if (images.length) {
      const group = el("div", "message-images");
      for (const item of images) {
        const url = safeImageUrl(item.url || `${sessionPath()}/images/${encodeURIComponent(item.id)}`);
        if (!url) continue;
        const anchor = el("a"); anchor.href = url; anchor.target = "_blank"; anchor.rel = "noopener noreferrer";
        const img = el("img"); img.src = url; img.alt = item.name || item.id || "用户图片"; img.loading = "lazy";
        anchor.append(img); group.append(anchor);
      }
      body.append(group);
    }
    article.append(avatar, body); $("messages").append(article);
  }
  function detail(container, title, value, kind = "", open = false) {
    const node = el("details", `trace-detail ${kind}`); node.open = open;
    node.append(el("summary", "", title), el("pre", "trace-code", formatJSON(value)));
    container.append(node); return node;
  }
  function stepCard(event) {
    const key = `${event.turn_id || "session"}:${event.step || 0}`;
    if (state.steps.has(key)) return state.steps.get(key);
    const card = el("article", "step-card running");
    const heading = el("div", "step-heading");
    heading.append(el("span", "step-number", String(state.steps.size + 1).padStart(2, "0")), el("span", "", `Step ${event.step || state.steps.size + 1}`));
    const status = el("span", "step-state", "等待模型"); heading.append(status);
    const meta = el("div", "step-meta"); card.append(heading, meta);
    const step = {card, status, meta, tools: new Map()}; state.steps.set(key, step);
    $("trace-timeline").append(card); $("trace-empty").hidden = true;
    $("step-count").textContent = state.steps.size;
    return step;
  }
  function renderEvent(event) {
    if (event.kind === "user_message") {
      state.lastFinal = null; state.turnStarted = new Date(event.time).getTime();
      addMessage("user", event.text, event.images || [], event.time);
    } else if (event.kind === "model_start") {
      stepCard(event); $("waiting-text").textContent = `Step ${event.step} · 等待模型响应`;
    } else if (event.kind === "model_response") {
      const step = stepCard(event);
      const truncated = ["length", "max_tokens"].includes(event.finish_reason);
      step.truncated = truncated;
      step.card.classList.remove("running");
      step.status.textContent = truncated ? "输出截断" : event.tool_calls?.length ? "调用工具" : "已回答";
      if (truncated) step.card.classList.add("failed");
      step.meta.append(el("span", "", formatDuration(event.duration_ms)));
      const usage = event.usage || {};
      const total = Number.isFinite(usage.total_tokens) ? usage.total_tokens : (Number.isFinite(usage.prompt_tokens) && Number.isFinite(usage.completion_tokens) ? usage.prompt_tokens + usage.completion_tokens : null);
      if (total !== null) { state.hasUsage = true; state.tokens += total; step.meta.append(el("span", "", `${total.toLocaleString()} tokens`)); }
      if (Number.isFinite(event.duration_ms)) state.duration += event.duration_ms;
      if (event.reasoning_content) detail(step.card, "Reasoning · 模型推理", event.reasoning_content, "reasoning", state.steps.size === 1);
      else detail(step.card, "Reasoning · 未返回", "此响应没有返回 reasoning_content。界面只展示模型实际提供的内容。", "reasoning");
      if (event.finish_reason) step.meta.append(el("span", "", event.finish_reason));
      if (truncated && typeof event.content === "string" && event.content.trim()) {
        addMessage("partial", event.content, [], event.time);
      } else if (!event.tool_calls?.length && typeof event.content === "string" && event.content.trim()) {
        addMessage("assistant", event.content, [], event.time); state.lastFinal = {turn: event.turn_id, content: event.content};
      } else if (event.content) detail(step.card, "模型说明", event.content);
      $("token-count").textContent = state.hasUsage ? state.tokens.toLocaleString() : "—";
      $("duration-count").textContent = formatDuration(state.duration);
    } else if (event.kind === "tool_call") {
      const step = stepCard(event);
      step.card.classList.add("running"); step.status.textContent = "工具执行中";
      detail(step.card, `${event.name} · 调用参数`, event.arguments, "tool");
      $("waiting-text").textContent = `${event.name} · 工具执行中`;
    } else if (event.kind === "tool_result") {
      const step = stepCard(event); step.card.classList.remove("running");
      let payloadError = false;
      let payload;
      try {
        payload = JSON.parse(String(event.content).split("\nCiteable evidence IDs:", 1)[0]);
        payloadError = !!payload && !Array.isArray(payload) && typeof payload === "object" && Object.prototype.hasOwnProperty.call(payload, "error");
      } catch { /* Non-JSON tool output is still displayed as returned. */ }
      const error = event.status === "error" || event.metadata?.status === "error" || payloadError;
      step.status.textContent = error ? "工具报错" : "工具已返回";
      if (error) step.card.classList.add("failed");
      if (!error && event.name === SII_TOOL && payload?.analysis) {
        const score = payload.confidence;
        const quality = Number.isFinite(score) ? "SII 描述质量分 " + score.toFixed(3) + " / 1"
          : payload.confidence_details?.reason === "missing_actual_reasoning"
            ? "SII 质量分不可用 · 视觉模型未返回完整推理" : "SII 质量分不可用";
        step.card.append(el("div", "sii-score", quality));
        detail(step.card, "影像描述", payload.analysis, "tool", true);
      }
      detail(step.card, `${event.name} · ${error ? "错误" : "返回结果"} · ${formatDuration(event.duration_ms)}`, event.content, error ? "error" : "tool");
      const metadata = event.metadata || {};
      if (metadata.reasoning_content) detail(step.card, "视觉专家 · Reasoning", metadata.reasoning_content, "expert");
      if (Object.keys(metadata).length) {
        const visible = {...metadata}; delete visible.reasoning_content;
        if (Object.keys(visible).length) detail(step.card, "工具执行信息", visible);
      }
      $("waiting-text").textContent = "工具已返回 · 等待 Agent 继续";
    } else if (event.kind === "agent_error") {
      const step = stepCard(event); step.card.classList.remove("running"); step.card.classList.add("failed");
      step.status.textContent = step.truncated ? "输出截断 · 已停止" : "已停止"; detail(step.card, "执行错误", event.error, "error", true);
    } else if (event.kind === "turn_end") {
      if (event.answer && !(state.lastFinal?.turn === event.turn_id && state.lastFinal?.content === event.answer)) addMessage("assistant", event.answer, [], event.time);
      if (event.error) addMessage("error", event.error, [], event.time);
      for (const step of state.steps.values()) step.card.classList.remove("running");
      state.turnStarted = null;
    }
  }
  function ingest(snapshot) {
    if (!state.session || snapshot.id !== state.session.id) return;
    // A GET started before a submission may arrive after its POST response.
    // Never let that older snapshot unlock a session which is now running.
    if (Number.isInteger(snapshot.last_sequence) && snapshot.last_sequence < state.sequence) return;
    state.session = {...state.session, ...snapshot};
    const nearBottom = $("chat-scroll").scrollHeight - $("chat-scroll").scrollTop - $("chat-scroll").clientHeight < 120;
    const incoming = [...(snapshot.events || [])].sort((a, b) => a.sequence - b.sequence);
    let changed = false;
    for (const event of incoming) {
      if (!Number.isInteger(event.sequence) || event.sequence <= state.sequence) continue;
      state.events.push(event); state.sequence = event.sequence; renderEvent(event); changed = true;
    }
    if (state.pending && state.events.some((event) => event.sequence > state.pending.sequence && event.kind === "user_message")) {
      clearDraft(); state.pending = null; notice("");
    }
    if (snapshot.status !== "running") state.turnStarted = null;
    updateControls();
    if (changed && nearBottom) scrollChat(true);
  }
  function scrollChat(force = false) {
    if (force) requestAnimationFrame(() => { $("chat-scroll").scrollTop = $("chat-scroll").scrollHeight; });
  }
  async function poll() {
    if (state.polling || !state.session || state.loading || state.sending) return;
    state.polling = true;
    const id = state.session.id; const ticket = state.selection;
    try {
      const previous = state.session.status;
      const snapshot = await request(`${sessionPath(id)}?after=${state.sequence}`);
      if (ticket !== state.selection || id !== state.session?.id) return;
      if (state.networkError) { state.networkError = false; notice(""); }
      ingest(snapshot);
      if (state.pending && snapshot.status !== "running") {
        state.pending = null;
        notice("服务器尚未记录这条消息，草稿已保留。请确认会话记录后重新发送。", true);
        updateControls();
      }
      if (previous === "running" && snapshot.status !== "running") refreshSessions().catch(() => {});
    } catch (error) {
      if (ticket === state.selection) { state.networkError = true; notice(`连接暂时中断，正在重新读取记录；草稿会保留。${error.message}`, true); }
    } finally { state.polling = false; }
  }

  function limits() { return state.config?.upload_limits || {max_images: 4, max_bytes: 24 * 1024 * 1024}; }
  function fileData(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader(); reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error(`无法读取 ${file.name}`)); reader.readAsDataURL(file);
    });
  }
  async function addFiles(files) {
    if (!canCompose()) return;
    const incoming = [...files]; if (!incoming.length) return;
    if (state.example) { notice("已选择 ROCO 示例。先移除示例，再添加自己的图片。"); return; }
    if (incoming.some((file) => !["image/png", "image/jpeg"].includes(file.type))) { notice("仅支持 PNG 和 JPG 图片。", true); return; }
    if (state.files.length + incoming.length > limits().max_images) { notice(`最多添加 ${limits().max_images} 张图片。`, true); return; }
    const total = state.files.reduce((sum, file) => sum + file.size, 0) + incoming.reduce((sum, file) => sum + file.size, 0);
    if (total > limits().max_bytes) { notice(`图片合计不能超过 ${Math.round(limits().max_bytes / 1024 / 1024)} MiB。`, true); return; }
    state.reading = true; updateControls();
    try {
      const loaded = await Promise.all(incoming.map(async (file) => ({name: file.name || "pasted-image.png", size: file.size, data_url: await fileData(file)})));
      state.files.push(...loaded); renderPreviews(); notice("");
    } catch (error) { notice(error.message, true); }
    finally { state.reading = false; updateControls(); }
  }
  function renderPreviews() {
    $("image-previews").replaceChildren(...state.files.map((file, index) => {
      const wrapper = el("div", "image-preview");
      const img = el("img"); img.src = file.data_url; img.alt = file.name; img.title = file.name;
      const remove = el("button", "", "×"); remove.type = "button"; remove.setAttribute("aria-label", `移除 ${file.name}`);
      remove.addEventListener("click", () => { if (canCompose()) { state.files.splice(index, 1); renderPreviews(); updateControls(); } });
      wrapper.append(img, remove); return wrapper;
    }));
    $("example-preview").hidden = !state.example;
  }
  function chooseExample() {
    if (!canCompose()) return;
    if (state.files.length) { notice("已添加自己的图片。先移除图片，再选择 ROCO 示例。"); return; }
    state.example = true;
    if (!$("message-input").value.trim()) $("message-input").value = "Call the image expert to describe the attached image. Summarize the visible findings and state its SII description-quality score.";
    renderPreviews(); updateControls(); $("message-input").focus();
  }
  function clearDraft() {
    $("message-input").value = "";
    state.files = []; state.example = false; $("file-input").value = ""; renderPreviews();
  }
  async function sendMessage(event) {
    event.preventDefault(); if (!canCompose()) return;
    const text = $("message-input").value.trim();
    if (!text && !state.files.length && !state.example) return;
    let config;
    try { if (!state.session) config = readConfiguration(); } catch (error) { notice(error.message, true); return; }
    const payload = {text, images: state.files.map(({name, data_url}) => ({name, data_url}))};
    if (state.example) payload.example = "roco";
    state.sending = true; $("elapsed").textContent = "0s"; notice(""); updateControls();
    try {
      if (!state.session) {
        const snapshot = await request("/api/sessions", {method: "POST", body: JSON.stringify(config)});
        state.session = snapshot; ingest(snapshot);
        localStorage.setItem("ama-lab-session", snapshot.id);
        await refreshSessions().catch(() => {});
      }
      state.pending = {sequence: state.sequence};
      const snapshot = await request(`${sessionPath()}/messages`, {method: "POST", body: JSON.stringify(payload)});
      ingest(snapshot); clearDraft(); state.pending = null;
      state.turnStarted = state.turnStarted || Date.now();
      scrollChat(true); refreshSessions().catch(() => {});
    } catch (error) {
      if (error.httpStatus) state.pending = null;
      notice(`${state.pending ? "发送结果尚未确认，正在核对会话记录。" : "未能发送。"}草稿已保留。${error.message}`, true);
    } finally { state.sending = false; updateControls(); }
  }

  $("message-form").addEventListener("submit", sendMessage);
  $("message-input").addEventListener("input", () => {
    updateControls();
  });
  $("message-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey) && !event.isComposing) { event.preventDefault(); $("message-form").requestSubmit(); }
  });
  $("message-input").addEventListener("paste", (event) => {
    const files = [...(event.clipboardData?.items || [])].filter((item) => item.kind === "file").map((item) => item.getAsFile()).filter(Boolean);
    if (files.length) { event.preventDefault(); addFiles(files); }
  });
  $("attach-button").addEventListener("click", () => $("file-input").click());
  $("file-input").addEventListener("change", () => { addFiles($("file-input").files); $("file-input").value = ""; });
  $("example-button").addEventListener("click", chooseExample);
  $("welcome-roco").addEventListener("click", chooseExample);
  $("remove-example").addEventListener("click", () => { if (canCompose()) { state.example = false; renderPreviews(); updateControls(); } });
  $("new-session").addEventListener("click", newSession);
  $("composer-new-session").addEventListener("click", newSession);
  $("history-select").addEventListener("change", () => selectSession($("history-select").value));
  $("model-select").addEventListener("change", updateModelLabel);
  $("health-button").addEventListener("click", refreshHealth);
  $("notice-close").addEventListener("click", () => notice(""));
  $("export-button").addEventListener("click", () => {
    if (!state.session) return;
    const link = el("a"); link.href = `${sessionPath()}/export`; link.download = `ama-${state.session.id}.json`;
    document.body.append(link); link.click(); link.remove();
  });
  document.querySelectorAll("[data-prompt]").forEach((button) => {
    button.addEventListener("click", () => { if (canCompose()) { $("message-input").value = button.dataset.prompt; updateControls(); $("message-input").focus(); } });
  });
  let dragDepth = 0;
  const dropZone = $("drop-zone");
  document.addEventListener("dragover", (event) => { if ([...(event.dataTransfer?.types || [])].includes("Files")) event.preventDefault(); });
  document.addEventListener("drop", (event) => { if (event.dataTransfer?.files.length) event.preventDefault(); });
  dropZone.addEventListener("dragenter", (event) => { event.preventDefault(); if (canCompose()) { dragDepth++; dropZone.classList.add("dragging"); } });
  dropZone.addEventListener("dragleave", () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) dropZone.classList.remove("dragging"); });
  dropZone.addEventListener("dragover", (event) => { event.preventDefault(); if (event.dataTransfer) event.dataTransfer.dropEffect = canCompose() ? "copy" : "none"; });
  dropZone.addEventListener("drop", (event) => { event.preventDefault(); dragDepth = 0; dropZone.classList.remove("dragging"); addFiles(event.dataTransfer?.files || []); });

  async function initialize() {
    try {
      const config = await request("/api/config"); populateConfig(config);
      await refreshSessions();
      const saved = localStorage.getItem("ama-lab-session");
      if (saved && [...$("history-select").options].some((item) => item.value === saved)) await selectSession(saved);
    } catch (error) { notice(`无法初始化工作台：${error.message} 请确认本地服务正在运行，然后刷新页面。`, true); }
    refreshHealth();
    state.timer = setInterval(() => {
      poll();
      if (state.turnStarted) $("elapsed").textContent = `${Math.max(0, Math.floor((Date.now() - state.turnStarted) / 1000))}s`;
    }, 800);
    state.healthTimer = setInterval(refreshHealth, 45000);
  }
  initialize();
})();
