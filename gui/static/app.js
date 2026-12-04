// presets de rol predefinidos
const ROLE_PRESETS = {
  asistente: "Eres un asistente útil. Responde en español de forma clara y concisa.",
  tutor: "Eres un tutor que explica Atención y Transformers a estudiantes de ingeniería con ejemplos simples. Responde en español, en máximo cinco frases.",
  pirata: "Eres el Capitán Barbanegra, un pirata. Responde siempre como pirata, en primera persona, en español y en máximo tres frases.",
  amiga: "Eres Ana, una amiga cercana. Hablas en primera persona, con tono cálido y cotidiano, en frases cortas."
};

// estado de la aplicacion
let messages = [];
let currentAbortController = null;
let maxModelLen = 4096;

// referencias del dom
const rolePresetEl = document.getElementById("role-preset");
const systemPromptEl = document.getElementById("system-prompt");
const roleChangeNoteEl = document.getElementById("role-change-note");
const tempEl = document.getElementById("temperature");
const topPEl = document.getElementById("top-p");
const maxTokensEl = document.getElementById("max-tokens");

const valTempEl = document.getElementById("val-temperature");
const valTopPEl = document.getElementById("val-top-p");
const valMaxTokensEl = document.getElementById("val-max-tokens");

const chatScrollEl = document.getElementById("chat-scroll");
const emptyStateEl = document.getElementById("empty-state");
const messagesContainerEl = document.getElementById("messages-container");
const errorBannerEl = document.getElementById("error-banner");
const userInputEl = document.getElementById("user-input");

const btnSendEl = document.getElementById("btn-send");
const btnStopEl = document.getElementById("btn-stop");
const btnNewChatEl = document.getElementById("btn-new-chat");
const btnToggleSettingsEl = document.getElementById("btn-toggle-settings");
const btnCloseSettingsEl = document.getElementById("btn-close-settings");
const settingsPanelEl = document.getElementById("settings-panel");
const drawerBackdropEl = document.getElementById("drawer-backdrop");

const serverStatusEl = document.getElementById("server-status");
const statusTextEl = document.getElementById("status-text");
const modelAvatarTemplate = document.getElementById("model-avatar-template");
const chipButtons = document.querySelectorAll(".chip-btn");

// sincronizacion de etiquetas numericas
function updateSettingLabels() {
  valTempEl.textContent = parseFloat(tempEl.value).toFixed(2);
  valTopPEl.textContent = parseFloat(topPEl.value).toFixed(2);
  valMaxTokensEl.textContent = parseInt(maxTokensEl.value, 10).toString();
}

// sincronizacion del selector de rol con el texto actual
function syncRolePresetFromText(text) {
  const trimmed = (text || "").trim();
  for (const [key, value] of Object.entries(ROLE_PRESETS)) {
    if (trimmed === value) {
      rolePresetEl.value = key;
      return;
    }
  }
  rolePresetEl.value = "personalizado";
}

// apertura y cierre del cajon de ajustes
function openSettings() {
  settingsPanelEl.classList.add("open");
  settingsPanelEl.setAttribute("aria-hidden", "false");
  drawerBackdropEl.classList.remove("hidden");
  btnToggleSettingsEl.setAttribute("aria-expanded", "true");
  btnCloseSettingsEl.focus();
}

function closeSettings() {
  settingsPanelEl.classList.remove("open");
  settingsPanelEl.setAttribute("aria-hidden", "true");
  drawerBackdropEl.classList.add("hidden");
  btnToggleSettingsEl.setAttribute("aria-expanded", "false");
}

function toggleSettings() {
  if (settingsPanelEl.classList.contains("open")) {
    closeSettings();
  } else {
    openSettings();
  }
}

// persistencia en localstorage con try/catch
function saveSettings() {
  try {
    const settings = {
      systemPrompt: systemPromptEl.value,
      temperature: tempEl.value,
      topP: topPEl.value,
      maxTokens: maxTokensEl.value
    };
    localStorage.setItem("p3_vllm_settings", JSON.stringify(settings));
  } catch (e) {
    // ignorar fallo de almacenamiento
  }
}

function loadSettings() {
  try {
    const raw = localStorage.getItem("p3_vllm_settings");
    if (raw) {
      const s = JSON.parse(raw);
      if (s.systemPrompt !== undefined) systemPromptEl.value = s.systemPrompt;
      if (s.temperature !== undefined) tempEl.value = s.temperature;
      if (s.topP !== undefined) topPEl.value = s.topP;
      if (s.maxTokens !== undefined) maxTokensEl.value = s.maxTokens;
    }
  } catch (e) {
    // ignorar fallo de lectura
  }
  syncRolePresetFromText(systemPromptEl.value);
  updateSettingLabels();
}

function saveMessages() {
  try {
    localStorage.setItem("p3_vllm_messages", JSON.stringify(messages));
  } catch (e) {
    // ignorar fallo de almacenamiento
  }
}

function loadMessages() {
  try {
    const raw = localStorage.getItem("p3_vllm_messages");
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        messages = parsed;
      }
    }
  } catch (e) {
    messages = [];
  }
  renderAllMessages();
}

function updateEmptyState() {
  const hasMessages = messages.length > 0 || messagesContainerEl.children.length > 0;
  emptyStateEl.classList.toggle("hidden", hasMessages);
}

// limpieza del historial para iniciar un chat nuevo
function resetConversation() {
  if (currentAbortController) currentAbortController.abort();
  messages = [];
  saveMessages();
  renderAllMessages();
  clearError();
  roleChangeNoteEl.classList.add("hidden");
}

// creacion de indicador de escribiendo con tres puntos
function createTypingIndicator() {
  const wrap = document.createElement("div");
  wrap.className = "typing-indicator";
  wrap.setAttribute("aria-label", "Escribiendo");
  for (let i = 0; i < 3; i++) {
    const dot = document.createElement("span");
    dot.className = "typing-dot";
    wrap.appendChild(dot);
  }
  return wrap;
}

// renderizado seguro de mensajes usando solo textcontent
function renderAllMessages() {
  messagesContainerEl.textContent = "";
  for (const m of messages) {
    appendMessageElement(m.role, m.content, m.metrics);
  }
  updateEmptyState();
  scrollToBottom();
}

function appendMessageElement(role, text, metrics) {
  const isUser = role === "user";
  const row = document.createElement("div");
  row.className = isUser ? "message-row message-row-user" : "message-row message-row-model";

  if (!isUser) {
    const avatar = document.createElement("div");
    avatar.className = "model-avatar";
    avatar.setAttribute("aria-hidden", "true");
    if (modelAvatarTemplate) {
      avatar.appendChild(modelAvatarTemplate.content.cloneNode(true));
    }
    row.appendChild(avatar);
  }

  const body = document.createElement("div");
  body.className = "message-body";

  const bubble = document.createElement("div");
  bubble.className = isUser ? "message-bubble bubble-user" : "message-bubble bubble-model";

  const textSpan = document.createElement("div");
  textSpan.textContent = text;
  bubble.appendChild(textSpan);
  body.appendChild(bubble);

  if (metrics) {
    const metricsDiv = document.createElement("div");
    metricsDiv.className = "metrics-badge";
    metricsDiv.textContent = metrics;
    body.appendChild(metricsDiv);
  }

  row.appendChild(body);
  messagesContainerEl.appendChild(row);
  updateEmptyState();
  scrollToBottom();
  return { row, body, bubble, textSpan };
}

function scrollToBottom() {
  chatScrollEl.scrollTop = chatScrollEl.scrollHeight;
}

function showError(msg) {
  errorBannerEl.textContent = msg;
  errorBannerEl.classList.remove("hidden");
}

function clearError() {
  errorBannerEl.textContent = "";
  errorBannerEl.classList.add("hidden");
}

function resizeComposer() {
  userInputEl.style.height = "auto";
  userInputEl.style.height = `${Math.min(userInputEl.scrollHeight, 140)}px`;
}

// comprobacion periodica de salud del servidor
async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    if (res.ok) {
      const data = await res.json();
      if (data.max_model_len !== null && data.max_model_len !== undefined) {
        maxModelLen = data.max_model_len;
      }
      serverStatusEl.className = "status-pill status-online";
      statusTextEl.textContent = data.model || "qwen";
    } else {
      serverStatusEl.className = "status-pill status-offline";
      statusTextEl.textContent = "Sin servidor";
    }
  } catch (err) {
    serverStatusEl.className = "status-pill status-offline";
    statusTextEl.textContent = "Desconectado";
  }
}

// estimacion de tokens y recorte de historial
function estimateTokens(text) {
  return Math.ceil((text || "").length / 3) + 8;
}

function prepareContextMessages(history, sysPrompt, maxTokens) {
  const sysMsg = (sysPrompt && sysPrompt.trim()) ? { role: "system", content: sysPrompt.trim() } : null;
  if (history.length === 0) {
    return sysMsg ? [sysMsg] : [];
  }

  const last = history[history.length - 1];
  const lastUserMsg = { role: last.role, content: last.content };
  const previous = history.slice(0, history.length - 1).map(m => ({ role: m.role, content: m.content }));

  const presupuesto = maxModelLen - maxTokens - 100;

  function totalTokens(prevList) {
    let count = 0;
    if (sysMsg) count += estimateTokens(sysMsg.content);
    for (const m of prevList) {
      count += estimateTokens(m.content);
    }
    count += estimateTokens(lastUserMsg.content);
    return count;
  }

  while (previous.length > 0 && totalTokens(previous) > presupuesto) {
    previous.shift();
  }

  const result = [];
  if (sysMsg) result.push(sysMsg);
  for (const m of previous) {
    result.push(m);
  }
  result.push(lastUserMsg);
  return result;
}

// envio de mensajes y consumo de sse
async function sendMessage() {
  const text = userInputEl.value.trim();
  if (!text || currentAbortController) return;

  clearError();

  const userMsg = { role: "user", content: text };
  messages.push(userMsg);
  appendMessageElement("user", text);
  saveMessages();

  userInputEl.value = "";
  resizeComposer();

  const sysPrompt = systemPromptEl.value;
  const currentMaxTokens = parseInt(maxTokensEl.value, 10);
  const contextMsgs = prepareContextMessages(messages, sysPrompt, currentMaxTokens);

  const payload = {
    messages: contextMsgs,
    temperature: parseFloat(tempEl.value),
    top_p: parseFloat(topPEl.value),
    max_tokens: currentMaxTokens
  };

  btnSendEl.classList.add("hidden");
  btnStopEl.classList.remove("hidden");
  currentAbortController = new AbortController();

  const startTime = performance.now();
  let firstTokenTime = null;
  let completionTokens = 0;
  let finishReason = null;
  let fullModelText = "";

  const { row, body, bubble, textSpan } = appendMessageElement("assistant", "");
  const typingEl = createTypingIndicator();
  bubble.appendChild(typingEl);

  const metricsDiv = document.createElement("div");
  metricsDiv.className = "metrics-badge";
  body.appendChild(metricsDiv);

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: currentAbortController.signal
    });

    if (!response.ok) {
      throw new Error(`Error en el servidor: HTTP ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let stopReading = false;

    while (!stopReading) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed || !trimmed.startsWith("data:")) continue;

        const dataStr = trimmed.slice(5).trim();
        if (dataStr === "[DONE]") {
          stopReading = true;
          break;
        }

        try {
          const parsed = JSON.parse(dataStr);

          if (parsed.error) {
            showError(parsed.error);
            stopReading = true;
            break;
          }

          if (parsed.choices && parsed.choices[0] && parsed.choices[0].finish_reason) {
            finishReason = parsed.choices[0].finish_reason;
          }

          if (parsed.usage && parsed.usage.completion_tokens !== undefined) {
            completionTokens = parsed.usage.completion_tokens;
          }

          const delta = parsed.choices && parsed.choices[0] && parsed.choices[0].delta && parsed.choices[0].delta.content;
          if (delta) {
            if (!firstTokenTime) {
              firstTokenTime = performance.now();
              typingEl.remove();
            }
            fullModelText += delta;
            textSpan.textContent = fullModelText;
            scrollToBottom();
          }
        } catch (jsonErr) {
          // continuar con la siguiente linea
        }
      }
    }

    typingEl.remove();

    if (errorBannerEl.textContent && !fullModelText) {
      row.remove();
      updateEmptyState();
    } else if (fullModelText) {
      const endTime = performance.now();
      const ttftMs = firstTokenTime ? Math.round(firstTokenTime - startTime) : 0;
      const genSec = firstTokenTime ? (endTime - firstTokenTime) / 1000 : (endTime - startTime) / 1000;
      const tps = genSec > 0 && completionTokens > 0 ? (completionTokens / genSec).toFixed(1) : "0.0";
      let metricsStr = `${ttftMs} ms TTFT | ${tps} tok/s | ${completionTokens} tokens`;
      if (finishReason === "length") {
        metricsStr += " | cortada por límite de tokens";
      }
      metricsDiv.textContent = metricsStr;

      messages.push({
        role: "assistant",
        content: fullModelText,
        metrics: metricsStr
      });
      saveMessages();
    } else {
      row.remove();
      updateEmptyState();
    }
  } catch (err) {
    typingEl.remove();
    if (err.name === "AbortError") {
      if (fullModelText) {
        metricsDiv.textContent = "(Generación detenida por el usuario)";
        messages.push({
          role: "assistant",
          content: fullModelText,
          metrics: "(Detenido)"
        });
        saveMessages();
      } else {
        row.remove();
        updateEmptyState();
      }
    } else {
      showError(err.message || "Error al conectar con el servidor");
      if (!fullModelText) {
        row.remove();
        updateEmptyState();
      }
    }
  } finally {
    currentAbortController = null;
    btnStopEl.classList.add("hidden");
    btnSendEl.classList.remove("hidden");
  }
}

// eventos de controles de ajustes
tempEl.addEventListener("input", () => { updateSettingLabels(); saveSettings(); });
topPEl.addEventListener("input", () => { updateSettingLabels(); saveSettings(); });
maxTokensEl.addEventListener("input", () => { updateSettingLabels(); saveSettings(); });

// seleccion de rol predefinido con inicio de chat nuevo
rolePresetEl.addEventListener("change", () => {
  const key = rolePresetEl.value;
  if (key === "personalizado") return;
  if (ROLE_PRESETS[key]) {
    systemPromptEl.value = ROLE_PRESETS[key];
    saveSettings();
    resetConversation();
  }
});

// guardado en vivo del prompt del sistema y aviso si hay historial
systemPromptEl.addEventListener("input", () => {
  rolePresetEl.value = "personalizado";
  saveSettings();
  if (messages.length > 0) {
    roleChangeNoteEl.classList.remove("hidden");
  }
});

btnToggleSettingsEl.addEventListener("click", toggleSettings);
btnCloseSettingsEl.addEventListener("click", closeSettings);
drawerBackdropEl.addEventListener("click", closeSettings);

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && settingsPanelEl.classList.contains("open")) {
    closeSettings();
    btnToggleSettingsEl.focus();
  }
});

btnNewChatEl.addEventListener("click", resetConversation);
btnSendEl.addEventListener("click", sendMessage);

btnStopEl.addEventListener("click", () => {
  if (currentAbortController) {
    currentAbortController.abort();
  }
});

// sugerencias iniciales en el estado vacio
for (const chip of chipButtons) {
  chip.addEventListener("click", () => {
    userInputEl.value = chip.textContent;
    resizeComposer();
    userInputEl.focus();
  });
}

userInputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

userInputEl.addEventListener("input", resizeComposer);

// inicio de aplicacion
loadSettings();
loadMessages();
checkHealth();
setInterval(checkHealth, 10000);
