const PROVIDER_PRESETS = {
  DeepSeek: {
    baseUrl: "https://api.deepseek.com/v1",
    modelId: "deepseek-chat",
    inPrice: 0.27,
    outPrice: 1.10,
  },
  OpenRouter: {
    baseUrl: "https://openrouter.ai/api/v1",
    modelId: "deepseek/deepseek-chat:free",
    inPrice: 0.0,
    outPrice: 0.0,
  },
  Groq: {
    baseUrl: "https://api.groq.com/openai/v1",
    modelId: "openai/gpt-oss-120b",
    inPrice: 0.15,
    outPrice: 0.75,
  },
  OpenAI: {
    baseUrl: "https://api.openai.com/v1",
    modelId: "gpt-4o-mini",
    inPrice: 0.15,
    outPrice: 0.60,
  },
  Gemini: {
    baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    modelId: "gemini-2.5-flash",
    inPrice: 0.15,
    outPrice: 0.60,
  },
  Ollama: {
    baseUrl: "http://localhost:11434/v1",
    modelId: "llama3.1",
    inPrice: 0.0,
    outPrice: 0.0,
  },
  Custom: {
    baseUrl: "",
    modelId: "",
    inPrice: 0.0,
    outPrice: 0.0,
  },
};

const state = {
  models: [],
  conversations: [],
  activeConvId: null,
  activeView: "chat",
  defaultCases: [],
  testRuns: [],
  isSending: false,
  trackCost: false,
};

const $ = (id) => document.getElementById(id);

function showToast(message, type = "info") {
  const toast = $("toast");
  toast.textContent = message;
  toast.className = `toast ${type}`;
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => toast.classList.add("hidden"), 3400);
}

async function api(path, options = {}) {
  const resp = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `Request failed (${resp.status})`);
  }
  return data;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdown(rawText) {
  const text = String(rawText || "");
  const segments = text.split(/(```[\s\S]*?```)/g);
  return segments
    .map((seg) => {
      if (seg.startsWith("```") && seg.endsWith("```")) {
        const inner = seg.slice(3, -3);
        const firstNewline = inner.indexOf("\n");
        const lang = firstNewline > -1 ? inner.slice(0, firstNewline).trim() : "";
        const code = firstNewline > -1 ? inner.slice(firstNewline + 1) : inner;
        const encoded = encodeURIComponent(code);
        return `
          <pre>
            <div class="code-head">
              <span>${escapeHtml(lang || "code")}</span>
              <button type="button" class="code-copy-btn" onclick="copyEncodedText('${encoded}', this)">Copy</button>
            </div>
            <code>${escapeHtml(code)}</code>
          </pre>
        `;
      }
      let html = escapeHtml(seg);
      html = html.replace(/`([^`\n]+)`/g, '<code class="inline-code">$1</code>');
      html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
      return html;
    })
    .join("");
}

window.copyEncodedText = async (encoded, btn) => {
  try {
    await navigator.clipboard.writeText(decodeURIComponent(encoded));
    const orig = btn.textContent;
    btn.textContent = "Copied";
    setTimeout(() => {
      btn.textContent = orig;
    }, 1500);
  } catch {
    showToast("Clipboard permission denied", "error");
  }
};

function closeMobileSidebar() {
  $("sidebar").classList.remove("open");
  $("sidebar-backdrop").classList.add("hidden");
}

function openMobileSidebar() {
  $("sidebar").classList.add("open");
  $("sidebar-backdrop").classList.remove("hidden");
}

// --- Navigation ---

function switchView(viewName) {
  state.activeView = viewName;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  document.querySelectorAll(".view").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `view-${viewName}`);
  });

  const titles = {
    chat: "Chat",
    tests: "Tests & Compare",
    settings: "Settings & APIs",
  };
  $("view-title").textContent = titles[viewName] || "Token Optimizer";
  $("chat-model-picker-wrap").classList.toggle("hidden", viewName !== "chat");
  closeMobileSidebar();
}

// --- Models & Settings ---

async function loadModels() {
  state.models = await api("/api/models");
  renderModelSelectors();
  renderSavedModels();
}

function renderModelSelectors() {
  const chatSel = $("chat-model-select");
  const testPrimarySel = $("test-model-select");
  const testCheapSel = $("test-cheap-select");

  if (state.models.length === 0) {
    const emptyOpt = `<option value="">No saved models (add in Settings)</option>`;
    chatSel.innerHTML = emptyOpt;
    testPrimarySel.innerHTML = emptyOpt;
    testCheapSel.innerHTML = `<option value="">None (use primary only)</option>`;
    $("sidebar-model-name").textContent = "No model configured";
    $("sidebar-model-dot").classList.remove("ready");
    return;
  }

  const prevChat = chatSel.value;
  const optionsHtml = state.models
    .map(
      (m) =>
        `<option value="${m.id}">${escapeHtml(m.name)} (${escapeHtml(m.provider)})</option>`
    )
    .join("");

  chatSel.innerHTML = optionsHtml;
  testPrimarySel.innerHTML = optionsHtml;

  const defaultModel = state.models.find((m) => m.is_default) || state.models[0];
  if (prevChat && state.models.some((m) => String(m.id) === prevChat)) {
    chatSel.value = prevChat;
  } else {
    chatSel.value = String(defaultModel.id);
  }

  testCheapSel.innerHTML =
    `<option value="">None (use primary only)</option>` +
    state.models
      .map(
        (m) =>
          `<option value="${m.id}" ${m.role === "cheap" ? "selected" : ""}>${escapeHtml(m.name)}</option>`
      )
      .join("");

  updateSidebarModelBadge();
}

function updateSidebarModelBadge() {
  const selectedId = Number($("chat-model-select").value);
  const model = state.models.find((m) => m.id === selectedId) || state.models[0];
  if (model) {
    $("sidebar-model-name").textContent = model.name;
    $("sidebar-model-dot").classList.add("ready");
  } else {
    $("sidebar-model-name").textContent = "No model configured";
    $("sidebar-model-dot").classList.remove("ready");
  }
}

function renderSavedModels() {
  const container = $("saved-models-list");
  if (state.models.length === 0) {
    container.innerHTML = `<p class="muted">No models saved yet. Add your first API configuration above.</p>`;
    return;
  }

  container.innerHTML = state.models
    .map(
      (m) => `
      <div class="model-row">
        <div class="model-info">
          <div class="model-title-line">
            <span>${escapeHtml(m.name)}</span>
            ${m.is_default ? `<span class="badge badge-blue">Default</span>` : ""}
            ${m.role === "cheap" ? `<span class="badge badge-green">Cheap Router Target</span>` : `<span class="badge badge-gray">Primary</span>`}
          </div>
          <div class="model-sub-line">
            ${escapeHtml(m.provider)} · ${escapeHtml(m.model_id)} · Key: ${escapeHtml(m.api_key_masked)}${state.trackCost ? ` · $${m.input_price_per_1m}/1M in, $${m.output_price_per_1m}/1M out` : ""}
          </div>
        </div>
        <div class="model-actions">
          <button class="btn-secondary" type="button" onclick="handleTestModel(${m.id}, this)">Test</button>
          ${!m.is_default ? `<button class="btn-secondary" type="button" onclick="handleSetDefault(${m.id})">Set Default</button>` : ""}
          <button class="btn-secondary" type="button" onclick="startEditModel(${m.id})">Edit</button>
          <button class="btn-danger" type="button" onclick="handleDeleteModel(${m.id})">Delete</button>
        </div>
      </div>
    `
    )
    .join("");
}

window.handleTestModel = async (id, btn) => {
  const orig = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Testing...";
  try {
    const res = await api(`/api/models/${id}/test`, { method: "POST" });
    showToast(`Connected to ${res.model_name} (${res.latency_ms} ms)`, "success");
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
};

window.handleSetDefault = async (id) => {
  try {
    await api(`/api/models/${id}/default`, { method: "POST" });
    await loadModels();
    showToast("Default model updated", "success");
  } catch (err) {
    showToast(err.message, "error");
  }
};

window.startEditModel = (id) => {
  const m = state.models.find((item) => item.id === id);
  if (!m) return;
  $("edit-model-id").value = String(m.id);
  $("model-form-title").textContent = `Edit Model: ${m.name}`;
  $("m-provider").value = PROVIDER_PRESETS[m.provider] ? m.provider : "Custom";
  $("m-name").value = m.name;
  $("m-model-id").value = m.model_id;
  $("m-base-url").value = m.base_url;
  $("m-api-key").value = "";
  $("m-api-key").placeholder = "Leave blank to keep existing key";
  $("m-role").value = m.role;
  $("m-in-price").value = m.input_price_per_1m;
  $("m-out-price").value = m.output_price_per_1m;
  $("m-default").checked = m.is_default;
  $("btn-save-model").textContent = "Update Model";
  $("btn-cancel-edit").classList.remove("hidden");
  $("view-settings").scrollTo({ top: 0, behavior: "smooth" });
};

function resetModelForm() {
  $("edit-model-id").value = "";
  $("model-form-title").textContent = "Add LLM API Configuration";
  $("model-form").reset();
  applyProviderPreset("DeepSeek");
  $("m-api-key").placeholder = "Paste API key (kept local)";
  $("btn-save-model").textContent = "Save Model";
  $("btn-cancel-edit").classList.add("hidden");
}

window.handleDeleteModel = async (id) => {
  if (!confirm("Delete this saved model configuration?")) return;
  try {
    await api(`/api/models/${id}`, { method: "DELETE" });
    await loadModels();
    showToast("Model deleted", "success");
  } catch (err) {
    showToast(err.message, "error");
  }
};

function applyProviderPreset(provider) {
  const preset = PROVIDER_PRESETS[provider];
  if (!preset) return;
  if (preset.baseUrl) $("m-base-url").value = preset.baseUrl;
  if (preset.modelId && !$("edit-model-id").value) {
    $("m-model-id").value = preset.modelId;
  }
  $("m-in-price").value = preset.inPrice;
  $("m-out-price").value = preset.outPrice;
}

// --- Conversations & Telemetry HUD ---

async function loadConversations() {
  state.conversations = await api("/api/conversations");
  renderConversations();
}

function renderConversations() {
  const list = $("conversation-list");
  if (state.conversations.length === 0) {
    list.innerHTML = `<div class="muted" style="padding: 8px; font-size: 12px;">No conversations yet</div>`;
    return;
  }
  list.innerHTML = state.conversations
    .map(
      (c) => `
      <div class="conv-item ${c.id === state.activeConvId ? "active" : ""}" onclick="selectConversation(${c.id})">
        <span class="conv-title">${escapeHtml(c.title)}</span>
        <button class="conv-del" type="button" title="Delete" onclick="event.stopPropagation(); deleteConversation(${c.id})">&times;</button>
      </div>
    `
    )
    .join("");
}

window.selectConversation = async (id) => {
  state.activeConvId = id;
  renderConversations();
  const messages = await api(`/api/conversations/${id}/messages`);
  renderMessages(messages);
  await refreshStats();
  switchView("chat");
};

window.deleteConversation = async (id) => {
  await api(`/api/conversations/${id}`, { method: "DELETE" });
  if (state.activeConvId === id) {
    state.activeConvId = null;
    renderMessages([]);
  }
  await loadConversations();
  await refreshStats();
};

async function createNewChat() {
  const conv = await api("/api/conversations", {
    method: "POST",
    body: JSON.stringify({ title: "New Chat" }),
  });
  state.activeConvId = conv.id;
  await loadConversations();
  renderMessages([]);
  await refreshStats();
  switchView("chat");
}

async function refreshStats() {
  const query = state.activeConvId ? `?conversation_id=${state.activeConvId}` : "";
  const stats = await api(`/api/stats${query}`);
  const totalTok = stats.total_tokens || 0;
  const promptTok = stats.prompt_tokens || 0;
  const compTok = stats.completion_tokens || 0;
  const savedTok = stats.tokens_saved || 0;
  const rawTok = stats.raw_prompt_tokens || 0;
  const denom = rawTok + compTok;
  const savedPct = denom > 0 ? Math.round((savedTok / denom) * 100) : 0;

  $("hud-tokens").textContent = totalTok.toLocaleString();
  $("hud-tokens-split").textContent = `${promptTok.toLocaleString()} in · ${compTok.toLocaleString()} out`;
  $("hud-latency-val").textContent = `${Math.round(stats.avg_latency_ms || 0)} ms`;
  $("hud-tps").textContent = `${Number(stats.avg_tokens_per_sec || 0).toFixed(1)} tok/s`;
  $("hud-cost").textContent = `$${(stats.cost_usd || 0).toFixed(4)}`;
  $("hud-saved").textContent = `${savedPct}%`;
  $("hud-saved-detail").textContent = state.trackCost
    ? `${savedTok.toLocaleString()} tok · $${(stats.cost_saved_usd || 0).toFixed(4)}`
    : `${savedTok.toLocaleString()} tok`;
  $("cache-count").textContent = String(stats.cache_entries || 0);
}

function renderMessages(messages) {
  const container = $("chat-messages");
  if (!messages || messages.length === 0) {
    container.innerHTML = "";
    container.appendChild($("chat-empty-state").cloneNode(true));
    return;
  }

  container.innerHTML = messages
    .map((m, idx) => {
      if (m.role === "user") {
        const ctxNote = m.context_text
          ? `<div class="msg-meta"><span class="badge badge-gray">Context attached (${m.context_text.length} chars)</span></div>`
          : "";
        return `
          <div class="msg-row user">
            <div class="msg-bubble">${escapeHtml(m.content)}</div>
            ${ctxNote}
          </div>
        `;
      }

      const fwBadge = m.framework_enabled
        ? m.cache_hit
          ? `<span class="badge badge-green">Cache Hit · 0 tok</span>`
          : `<span class="badge badge-green">Framework ON · Saved ${m.tokens_saved} tok</span>`
        : `<span class="badge badge-gray">Baseline</span>`;

      const isLastAssistant = idx === messages.length - 1;
      const encodedMsg = encodeURIComponent(m.content || "");

      return `
        <div class="msg-row assistant">
          <div class="msg-bubble">${renderMarkdown(m.content)}</div>
          <div class="msg-meta">
            ${fwBadge}
            <span>${escapeHtml(m.model_name)}</span>
            <span>· ${m.total_tokens} tok (${m.prompt_tokens} in / ${m.completion_tokens} out)</span>
            <span>· ${Math.round(m.latency_ms)} ms</span>
            ${state.trackCost ? `<span>· $${Number(m.cost_usd).toFixed(5)}</span>` : ""}
            <button class="link-btn" type="button" onclick="copyEncodedText('${encodedMsg}', this)">Copy</button>
            ${isLastAssistant ? `<button class="link-btn" type="button" onclick="regenerateLast()">Regenerate</button>` : ""}
            ${m.framework_enabled ? `<button class="link-btn" type="button" onclick='inspectTrace(${JSON.stringify(m.trace_json || "{}")})'>Trace</button>` : ""}
          </div>
        </div>
      `;
    })
    .join("");

  container.scrollTop = container.scrollHeight;
}

function appendTypingIndicator(userText) {
  const container = $("chat-messages");
  const empty = container.querySelector(".empty-state");
  if (empty) empty.remove();

  const userRow = document.createElement("div");
  userRow.className = "msg-row user";
  userRow.innerHTML = `<div class="msg-bubble">${escapeHtml(userText)}</div>`;
  container.appendChild(userRow);

  const typingRow = document.createElement("div");
  typingRow.className = "msg-row assistant";
  typingRow.id = "typing-indicator-row";
  typingRow.innerHTML = `
    <div class="msg-bubble">
      <div class="typing-dots"><span></span><span></span><span></span></div>
    </div>
  `;
  container.appendChild(typingRow);
  container.scrollTop = container.scrollHeight;
}

window.regenerateLast = async () => {
  if (!state.activeConvId || state.isSending) return;
  const messages = await api(`/api/conversations/${state.activeConvId}/messages`);
  const lastUser = [...messages].reverse().find((m) => m.role === "user");
  if (!lastUser) return;
  $("chat-input").value = lastUser.content;
  if (lastUser.context_text) {
    $("chat-context-input").value = lastUser.context_text;
  }
  await sendChatMessage(lastUser.content, lastUser.context_text || "");
};

window.inspectTrace = (traceJson) => {
  let parsed = {};
  try {
    parsed = typeof traceJson === "string" ? JSON.parse(traceJson) : traceJson;
  } catch {
    parsed = {};
  }
  $("modal-title").textContent = "Framework Execution Trace";
  $("modal-body").innerHTML = `
    <div class="compare-box">
      <h4>Pipeline Decision Breakdown</h4>
      <pre style="font-family: var(--font-mono); font-size: 12px; white-space: pre-wrap;">${escapeHtml(JSON.stringify(parsed, null, 2))}</pre>
    </div>
  `;
  $("inspect-modal").classList.remove("hidden");
};

async function sendChatMessage(text, context) {
  if (state.isSending) return;

  const modelId = Number($("chat-model-select").value);
  if (!modelId) {
    showToast("Please add and select a model in Settings first.", "error");
    switchView("settings");
    return;
  }

  state.isSending = true;
  $("btn-send").disabled = true;
  $("chat-input").value = "";
  $("chat-input").style.height = "auto";
  appendTypingIndicator(text);

  try {
    const res = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify({
        conversation_id: state.activeConvId,
        model_id: modelId,
        message: text,
        context,
        system_prompt: $("chat-system-prompt").value.trim(),
        temperature: Number($("chat-temperature").value || 0.2),
        framework_enabled: $("framework-toggle").checked,
        enable_cache: $("opt-cache").checked,
        enable_pruning: $("opt-pruning").checked,
        enable_token_compression: $("opt-token-comp").checked,
        enable_routing: $("opt-routing").checked,
        enable_history_compression: $("opt-history").checked,
        enable_symbolic_offload: $("opt-symbolic").checked,
        enable_template_cache: $("opt-template-cache").checked,
        concise_output: $("opt-concise").checked,
        keep_ratio: Number($("opt-keep-ratio").value) / 100,
      }),
    });

    state.activeConvId = res.conversation_id;
    await loadConversations();
    const messages = await api(`/api/conversations/${state.activeConvId}/messages`);
    renderMessages(messages);
    await refreshStats();
  } catch (err) {
    const indicator = $("typing-indicator-row");
    if (indicator) indicator.remove();
    $("chat-input").value = text;
    showToast(err.message, "error");
  } finally {
    state.isSending = false;
    $("btn-send").disabled = false;
    $("chat-input").focus();
  }
}

async function handleSendChat(e) {
  e.preventDefault();
  const text = $("chat-input").value.trim();
  if (!text) return;
  const context = $("chat-context-input").value.trim();
  await sendChatMessage(text, context);
}

// --- Tests & Automated Comparison ---

async function loadTestsViewData() {
  state.defaultCases = await api("/api/tests/cases");
  state.testRuns = await api("/api/tests/runs");
  renderPastRunsSelect();
  if (state.testRuns.length > 0) {
    await loadTestRunDetail(state.testRuns[0].id);
  } else {
    renderDefaultCasesPreview();
  }
}

function renderPastRunsSelect() {
  const sel = $("past-runs-select");
  sel.innerHTML =
    `<option value="">Default Test Cases (Preview)</option>` +
    state.testRuns
      .map(
        (r) =>
          `<option value="${r.id}">#${r.id} · ${escapeHtml(r.name)} (${escapeHtml(r.model_name)})</option>`
      )
      .join("");
  if (state.testRuns.length > 0) {
    sel.value = String(state.testRuns[0].id);
  }
}

function renderDefaultCasesPreview() {
  $("test-summary-cards").classList.add("hidden");
  $("results-table-title").textContent = "Benchmark Test Cases (Preview)";
  $("results-table-sub").textContent =
    "These are the exact test cases that will run in Baseline (OFF) and Framework (ON) modes.";

  $("results-tbody").innerHTML = state.defaultCases
    .map(
      (c, idx) => `
      <tr>
        <td><span class="badge badge-gray">${escapeHtml(c.category)}</span></td>
        <td>${escapeHtml(c.question)}</td>
        <td>—</td>
        <td>—</td>
        <td>—</td>
        <td>—</td>
        <td>—</td>
        <td>Pending</td>
        <td><button class="link-btn" type="button" onclick="inspectPreviewCase(${idx})">Inspect</button></td>
      </tr>
    `
    )
    .join("");
}

window.inspectPreviewCase = (idx) => {
  const c = state.defaultCases[idx];
  if (!c) return;
  $("modal-title").textContent = `Test Case: ${c.category}`;
  $("modal-body").innerHTML = `
    <div class="compare-box"><h4>Question</h4><p>${escapeHtml(c.question)}</p></div>
    <div class="compare-box"><h4>Expected Answer</h4><p>${escapeHtml(c.expected_answer)}</p></div>
    <div class="compare-box"><h4>Reference Context</h4><p>${escapeHtml(c.context || "(No context — direct query)")}</p></div>
  `;
  $("inspect-modal").classList.remove("hidden");
};

async function loadTestRunDetail(runId) {
  const detail = await api(`/api/tests/runs/${runId}`);
  const results = detail.results || [];

  const sumBaseTok = results.reduce((a, r) => a + r.base_total_tokens, 0);
  const sumFwTok = results.reduce((a, r) => a + r.fw_total_tokens, 0);
  const sumBaseCost = results.reduce((a, r) => a + r.base_cost_usd, 0);
  const sumFwCost = results.reduce((a, r) => a + r.fw_cost_usd, 0);
  const avgBaseF1 = results.length ? results.reduce((a, r) => a + r.base_f1, 0) / results.length : 0;
  const avgFwF1 = results.length ? results.reduce((a, r) => a + r.fw_f1, 0) / results.length : 0;
  const avgBaseLat = results.length ? results.reduce((a, r) => a + r.base_latency_ms, 0) / results.length : 0;
  const avgFwLat = results.length ? results.reduce((a, r) => a + r.fw_latency_ms, 0) / results.length : 0;

  const tokRedPct = sumBaseTok > 0 ? ((sumBaseTok - sumFwTok) / sumBaseTok) * 100 : 0;
  const costSavedPct = sumBaseCost > 0 ? ((sumBaseCost - sumFwCost) / sumBaseCost) * 100 : tokRedPct;
  const qualityRetained = avgBaseF1 > 0 ? (avgFwF1 / avgBaseF1) * 100 : 100;

  $("test-summary-cards").classList.remove("hidden");
  $("kpi-token-red").textContent = `${tokRedPct.toFixed(1)}%`;
  $("kpi-token-counts").textContent = `${sumBaseTok.toLocaleString()} → ${sumFwTok.toLocaleString()} tokens`;
  $("kpi-cost-saved").textContent = `${costSavedPct.toFixed(1)}%`;
  $("kpi-cost-counts").textContent = `$${sumBaseCost.toFixed(5)} → $${sumFwCost.toFixed(5)}`;
  $("kpi-quality").textContent = `${qualityRetained.toFixed(1)}%`;
  $("kpi-f1-counts").textContent = `Base ${avgBaseF1.toFixed(2)} vs FW ${avgFwF1.toFixed(2)}`;
  $("kpi-latency").textContent = `${Math.round(avgFwLat)} ms`;
  $("kpi-latency-counts").textContent = `Base ${Math.round(avgBaseLat)} ms vs FW ${Math.round(avgFwLat)} ms`;

  $("results-table-title").textContent = `${detail.name} — ${detail.model_name}`;
  $("results-table-sub").textContent = `Run #${detail.id} · ${results.length} cases completed`;

  window._currentRunResults = results;
  $("results-tbody").innerHTML = results
    .map(
      (r, idx) => `
      <tr>
        <td><span class="badge badge-gray">${escapeHtml(r.category)}</span></td>
        <td style="max-width: 260px;">${escapeHtml(r.question)}</td>
        <td>${r.base_total_tokens}</td>
        <td>${r.fw_total_tokens}</td>
        <td class="hud-green">-${r.tokens_saved}</td>
        <td>${r.base_f1.toFixed(2)}</td>
        <td>${r.fw_f1.toFixed(2)}</td>
        <td><span class="badge badge-blue">${escapeHtml(r.fw_strategy)}</span></td>
        <td><button class="link-btn" type="button" onclick="inspectRunRow(${idx})">Compare</button></td>
      </tr>
    `
    )
    .join("");
}

window.inspectRunRow = (idx) => {
  const r = (window._currentRunResults || [])[idx];
  if (!r) return;
  $("modal-title").textContent = `Comparison: ${r.category}`;
  $("modal-body").innerHTML = `
    <div class="compare-box"><h4>Question</h4><p>${escapeHtml(r.question)}</p></div>
    <div class="compare-box"><h4>Expected Gold Answer</h4><p>${escapeHtml(r.expected_answer)}</p></div>
    <div class="compare-grid">
      <div class="compare-box">
        <h4>Baseline Answer (${r.base_total_tokens} tok · ${Math.round(r.base_latency_ms)} ms · F1 ${r.base_f1.toFixed(2)})</h4>
        <p>${escapeHtml(r.base_answer)}</p>
      </div>
      <div class="compare-box">
        <h4>Framework Answer (${r.fw_total_tokens} tok · ${Math.round(r.fw_latency_ms)} ms · F1 ${r.fw_f1.toFixed(2)})</h4>
        <p>${escapeHtml(r.fw_answer)}</p>
      </div>
    </div>
  `;
  $("inspect-modal").classList.remove("hidden");
};

async function handleRunTests() {
  const modelId = Number($("test-model-select").value);
  if (!modelId) {
    showToast("Please add a model in Settings first.", "error");
    switchView("settings");
    return;
  }
  const cheapVal = $("test-cheap-select").value;
  const btn = $("btn-run-tests");
  btn.disabled = true;
  btn.textContent = "Running Baseline vs Framework...";

  try {
    const detail = await api("/api/tests/run", {
      method: "POST",
      body: JSON.stringify({
        run_name: $("test-run-name").value.trim() || "Benchmark Comparison",
        model_id: modelId,
        cheap_model_id: cheapVal ? Number(cheapVal) : null,
        enable_cache: $("test-opt-cache").checked,
        enable_pruning: $("test-opt-pruning").checked,
        enable_routing: $("test-opt-routing").checked,
        keep_ratio: Number($("test-keep-ratio").value),
      }),
    });
    state.testRuns = await api("/api/tests/runs");
    renderPastRunsSelect();
    $("past-runs-select").value = String(detail.id);
    await loadTestRunDetail(detail.id);
    showToast("Comparison run completed", "success");
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Automated Comparison";
  }
}

// --- Event Listeners & Init ---

function bindEvents() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  $("btn-mobile-menu").addEventListener("click", openMobileSidebar);
  $("sidebar-backdrop").addEventListener("click", closeMobileSidebar);

  $("btn-new-chat").addEventListener("click", createNewChat);
  $("chat-model-select").addEventListener("change", updateSidebarModelBadge);

  $("chat-input").addEventListener("input", (e) => {
    e.target.style.height = "auto";
    e.target.style.height = `${Math.min(e.target.scrollHeight, 150)}px`;
  });

  $("chat-temperature").addEventListener("input", (e) => {
    $("chat-temp-val").textContent = e.target.value;
  });

  $("btn-toggle-key").addEventListener("click", () => {
    const input = $("m-api-key");
    input.type = input.type === "password" ? "text" : "password";
  });

  document.addEventListener("click", (e) => {
    const chip = e.target.closest(".starter-chip");
    if (!chip) return;
    const prompt = chip.dataset.prompt || "";
    const ctx = chip.dataset.context || "";
    if (ctx) {
      $("chat-context-input").value = ctx;
      $("context-drawer").classList.remove("hidden");
    }
    $("chat-input").value = prompt;
    $("chat-input").focus();
  });

  $("framework-toggle").addEventListener("change", (e) => {
    $("hud-fw-label").textContent = e.target.checked ? "Framework ON" : "Framework OFF";
  });

  $("btn-fw-options").addEventListener("click", () => {
    $("fw-options-popover").classList.toggle("hidden");
  });
  $("btn-close-popover").addEventListener("click", () => {
    $("fw-options-popover").classList.add("hidden");
  });
  $("opt-keep-ratio").addEventListener("input", (e) => {
    $("opt-ratio-val").textContent = `${e.target.value}%`;
  });
  $("btn-clear-cache").addEventListener("click", async () => {
    await api("/api/cache/clear", { method: "POST" });
    await refreshStats();
    showToast("Semantic cache cleared", "success");
  });

  $("btn-toggle-context").addEventListener("click", () => {
    $("context-drawer").classList.toggle("hidden");
  });
  $("btn-clear-context").addEventListener("click", () => {
    $("chat-context-input").value = "";
  });

  $("chat-form").addEventListener("submit", handleSendChat);
  $("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form").requestSubmit();
    }
  });

  $("setting-track-cost").addEventListener("change", async (e) => {
    state.trackCost = e.target.checked;
    await api("/api/settings", {
      method: "PUT",
      body: JSON.stringify({ track_cost: state.trackCost }),
    });
    applyCostVisibility();
    showToast(state.trackCost ? "Cost tracking enabled" : "Cost tracking disabled (token-only mode)", "success");
  });

  $("m-provider").addEventListener("change", (e) => applyProviderPreset(e.target.value));
  $("btn-cancel-edit").addEventListener("click", resetModelForm);

  $("model-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const editId = $("edit-model-id").value;
    const apiKey = $("m-api-key").value.trim();

    if (!editId && !apiKey) {
      showToast("API key is required for a new model.", "error");
      return;
    }

    const payload = {
      name: $("m-name").value.trim(),
      provider: $("m-provider").value,
      model_id: $("m-model-id").value.trim(),
      base_url: $("m-base-url").value.trim(),
      role: $("m-role").value,
      input_price_per_1m: Number($("m-in-price").value || 0),
      output_price_per_1m: Number($("m-out-price").value || 0),
      is_default: $("m-default").checked,
    };
    if (apiKey) payload.api_key = apiKey;

    try {
      if (editId) {
        await api(`/api/models/${editId}`, { method: "PUT", body: JSON.stringify(payload) });
        showToast("Model updated", "success");
      } else {
        await api("/api/models", { method: "POST", body: JSON.stringify(payload) });
        showToast("Model saved", "success");
      }
      resetModelForm();
      await loadModels();
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("btn-run-tests").addEventListener("click", handleRunTests);
  $("past-runs-select").addEventListener("change", async (e) => {
    if (!e.target.value) {
      renderDefaultCasesPreview();
    } else {
      await loadTestRunDetail(Number(e.target.value));
    }
  });

  $("btn-close-modal").addEventListener("click", () => $("inspect-modal").classList.add("hidden"));
  document.querySelector(".modal-backdrop").addEventListener("click", () => {
    $("inspect-modal").classList.add("hidden");
  });
}

function applyCostVisibility() {
  const show = state.trackCost;
  $("setting-track-cost").checked = show;
  $("pricing-fields").classList.toggle("hidden", !show);
  $("hud-cost-divider").classList.toggle("hidden", !show);
  $("hud-cost-metric").classList.toggle("hidden", !show);
  $("kpi-cost-card").classList.toggle("hidden", !show);
  renderSavedModels();
  refreshStats();
  if (state.activeConvId) {
    api(`/api/conversations/${state.activeConvId}/messages`).then(renderMessages);
  }
}

async function loadSettings() {
  const s = await api("/api/settings");
  state.trackCost = Boolean(s.track_cost);
  applyCostVisibility();
}

async function init() {
  bindEvents();
  applyProviderPreset("DeepSeek");
  await loadSettings();
  await Promise.all([loadModels(), loadConversations(), refreshStats(), loadTestsViewData()]);
}

init().catch((err) => showToast(err.message, "error"));
