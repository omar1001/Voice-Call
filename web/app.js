"use strict";

const $ = (s) => document.querySelector(s);
const STATE_LABEL = { idle: "idle", listening: "listening", thinking: "thinking",
  speaking: "speaking", loading: "loading", stopped: "off" };
const NOW = { listening: "Listening…", thinking: "Thinking…", speaking: "Speaking…",
  loading: "Loading model…", idle: "", stopped: "" };

let ws = null;
let app = {
  settings: null, models: [], voices: [], devices: { input: [], output: [] },
  mode: "ptt", current: null, talking: false, aiEl: null, started: false,
  deps: null, sessions: [], lmstudio_up: false, orpheus_present: false, quit: false,
  xtts_installed: false,
};

function escapeHtml(s) {
  return (s || "").replace(/[&<>"]/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

/* ----------------------------------------------------------------- socket */
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = (e) => handle(JSON.parse(e.data));
  ws.onclose = () => { if (app.quit) return; setHealth(false); setTimeout(connect, 1500); };
  ws.onerror = () => ws.close();
}
function send(obj) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); }

function handle(m) {
  switch (m.type) {
    case "hello":
      app.settings = m.settings; app.models = m.models; app.voices = m.voices;
      app.devices = m.devices; app.mode = m.settings.mode;
      app.deps = m.deps; app.sessions = m.sessions || [];
      app.lmstudio_up = m.lmstudio_up; app.orpheus_present = m.orpheus_present;
      app.xtts_installed = !!m.xtts_installed;
      if ($("#call").classList.contains("hidden")) app.current = m.current_model || null;
      setHealth(m.lmstudio_up); renderReadiness(); renderPicker(); renderSessions();
      fillSettings(); reflectMode(); reflectMute(); updateModelName();
      break;
    case "models_changed": send({ type: "refresh" }); break;
    case "sessions": app.sessions = m.sessions || []; renderSessions(); break;
    case "history": renderHistory(m.messages); break;
    case "state":
      setOrb(m.state);
      if (m.state === "idle") setCallStatus("");
      else if (m.state === "loading") setCallStatus("Loading model…");
      break;
    case "level": $("#meter-fill").style.width = Math.min(100, m.value * 130) + "%"; break;
    case "status": setCallStatus(m.message); toast(m.message); break;
    case "ready":
      app.started = true; app.mode = m.mode; app.current = m.model;
      reflectMode(); setOrb("idle"); updateModelName(); setCallStatus("");
      toast("Ready — " + displayOf(m.model), "ok"); break;
    case "user": addMsg("user", m.text); app.aiEl = null; break;
    case "ai_delta": appendAI(m.text); break;
    case "ai_done": finalizeAI(); break;
    case "regen": {
      const bubbles = document.querySelectorAll("#transcript .msg.ai");
      if (bubbles.length) bubbles[bubbles.length - 1].remove();
      app.aiEl = null;
      break;
    }
    case "mode": app.mode = m.mode; reflectMode(); break;
    case "mute":
      if (app.settings) app.settings.mute_voice = m.on; reflectMute(); break;
    case "interrupted": if (app.aiEl) app.aiEl.classList.add("partial"); break;
    case "settings":
      app.settings = m.settings;
      toast(m.restart_needed ? "Saved — press “Change model” to apply audio/STT changes"
                             : "Settings saved", "ok");
      break;
    case "error": toast(m.message, "err"); setCallStatus("⚠ " + m.message, "err"); break;
    case "shutdown":
      app.quit = true;
      $("#stopped").classList.remove("hidden");
      break;
  }
}

function setCallStatus(text, kind = "") {
  const el = $("#call-status");
  if (!text) { el.classList.add("hidden"); return; }
  el.textContent = text; el.className = "call-status " + kind;
}

/* ------------------------------------------------------------------ health */
function setHealth(up) {
  const h = $("#health");
  h.className = "health " + (up ? "up" : "down");
  h.textContent = up ? "LM Studio connected" : "LM Studio not reachable";
}

/* ------------------------------------------------------------------ picker */
function displayOf(key) {
  const m = app.models.find((x) => x.key === key);
  return m ? m.display : key;
}
function currentPersona() {
  const key = app.current || (app.settings && app.settings.selected_model);
  const m = app.models.find((x) => x.key === key);
  return m ? (m.persona || "") : "";
}
function updateModelName() {
  $("#model-name").textContent = app.current ? "🧠 " + displayOf(app.current) : "";
}

/* ----------------------------------------------------------- readiness */
function chip(state, label, detail, btn) {
  return `<div class="chip ${state}"><span class="dot"></span><b>${label}</b>` +
    `<span class="det">${detail}</span>` +
    (btn ? `<button id="${btn.id}" class="ghost xsmall">${btn.label}</button>` : "") + `</div>`;
}
function renderReadiness() {
  const depsVals = app.deps ? Object.values(app.deps) : [];
  const depsOk = depsVals.length > 0 && depsVals.every(Boolean);
  const html = [
    chip(app.lmstudio_up ? "ok" : "bad", "LM Studio",
      app.lmstudio_up ? "running" : "not running",
      app.lmstudio_up ? null : { id: "btn-start-lms", label: "Start LM Studio" }),
    chip(depsOk ? "ok" : "bad", "Voice engine",
      depsOk ? "installed" : "missing — run setup.bat"),
    chip(app.orpheus_present ? "ok" : "bad", "Orpheus voice",
      app.orpheus_present ? "ready" : "missing — run setup.bat"),
  ].join("");
  $("#readiness").innerHTML = html;
  const b = $("#btn-start-lms");
  if (b) b.onclick = () => { send({ type: "start_lmstudio" }); toast("Starting LM Studio…"); };
}

/* ------------------------------------------------------------- sessions */
function renderSessions() {
  const box = $("#session-list");
  if (!box) return;
  box.innerHTML = "";
  if (!app.sessions.length) {
    box.innerHTML = '<p class="help">No saved chats yet.</p>'; return;
  }
  app.sessions.forEach((s) => {
    const row = document.createElement("div");
    row.className = "session";
    const when = s.updated ? new Date(s.updated * 1000).toLocaleString() : "";
    row.innerHTML = `<div class="s-main">
        <div class="s-title">${escapeHtml(s.title || "Chat")}</div>
        <div class="s-meta">${escapeHtml(displayOf(s.model_key))} · ${s.turns} turns · ${when}</div>
      </div>`;
    row.onclick = () => openSession(s.id);
    const del = document.createElement("button");
    del.className = "s-del"; del.textContent = "🗑"; del.title = "Delete chat";
    del.addEventListener("click", (e) => {
      e.stopPropagation(); send({ type: "delete_session", id: s.id });
    });
    row.appendChild(del);
    box.appendChild(row);
  });
}
function openSession(id) {
  send({ type: "open_session", id });
  $("#history").classList.add("hidden");
  $("#picker").classList.add("hidden"); $("#call").classList.remove("hidden");
  $("#transcript").innerHTML = ""; app.aiEl = null; setOrb("loading");
}
function renderHistory(messages) {
  const t = $("#transcript");
  t.innerHTML = "";
  if (!messages || !messages.length) {
    t.innerHTML = '<div class="empty">Say hi to start the conversation.</div>'; return;
  }
  messages.forEach((m) => addMsg(m.role === "assistant" ? "ai" : "user", m.content));
}

function renderPicker() {
  const box = $("#model-cards");
  box.innerHTML = "";
  let anyAvail = false;
  const loaded = [];
  app.models.forEach((mo) => {
    if (mo.available) anyAvail = true;
    if (mo.loaded) loaded.push(mo.display);
    const c = document.createElement("div");
    c.className = "card" + (mo.available ? "" : " disabled");
    c.innerHTML = `<h3>${mo.display}</h3>
      <div class="voice">🔊 voice: ${mo.voice}</div>
      <div class="badges">
        ${mo.loaded ? '<span class="badge load">loaded in VRAM</span>'
          : mo.available ? '<span class="badge ok">ready</span>'
          : '<span class="badge miss">not imported</span>'}
      </div>`;
    if (mo.available) c.onclick = () => choose(mo.key);
    if (mo.loaded && mo.resolved_id) {
      const u = document.createElement("button");
      u.className = "unload"; u.textContent = "Unload";
      u.title = "Stop & free this model from LM Studio (VRAM)";
      u.addEventListener("click", (e) => {
        e.stopPropagation();
        send({ type: "unload_model", id: mo.resolved_id });
        toast("Unloading " + mo.display + "…");
      });
      c.appendChild(u);
    }
    box.appendChild(c);
  });
  $("#loaded-line").textContent = loaded.length
    ? "🟢 Loaded in LM Studio: " + loaded.join(", ")
    : "Nothing is loaded in LM Studio right now.";
  $("#picker-hint").textContent = anyAvail ? ""
    : "No models found in LM Studio. Run setup.bat and make sure the server is started.";
}

function choose(key) {
  send({ type: app.current ? "switch_model" : "start_session", model: key });
  app.current = key;
  $("#picker").classList.add("hidden");
  $("#call").classList.remove("hidden");
  $("#transcript").innerHTML = '<div class="empty">Say hi to start the conversation.</div>';
  app.aiEl = null;
  setOrb("loading");
  updateModelName();
}

/* -------------------------------------------------------------------- call */
function setOrb(state) {
  const orb = $("#orb");
  orb.dataset.state = state;
  $("#state-label").textContent = STATE_LABEL[state] || state;
  $("#now-talking").textContent = NOW[state] ?? "";
  const talk = $("#talk");
  const usable = app.mode === "ptt" && app.started && state !== "loading";
  talk.classList.toggle("disabled", !usable);
}

function addMsg(role, text) {
  const t = $("#transcript");
  const empty = t.querySelector(".empty"); if (empty) empty.remove();
  const d = document.createElement("div");
  d.className = "msg " + role; d.textContent = text;
  t.appendChild(d); t.scrollTop = t.scrollHeight;
  return d;
}
function appendAI(text) {
  if (!app.aiEl) app.aiEl = addMsg("ai partial", "");
  app.aiEl.textContent += text;
  $("#transcript").scrollTop = $("#transcript").scrollHeight;
}
function finalizeAI() { if (app.aiEl) app.aiEl.classList.remove("partial"); app.aiEl = null; }

/* push-to-talk */
function talkDown() {
  if (app.mode !== "ptt" || app.talking) return;
  app.talking = true; $("#talk").classList.add("held"); send({ type: "ptt_down" });
}
function talkUp() {
  if (!app.talking) return;
  app.talking = false; $("#talk").classList.remove("held"); send({ type: "ptt_up" });
}

function reflectMute() {
  const on = !!(app.settings && app.settings.mute_voice);
  const b = $("#mute-voice");
  if (!b) return;
  b.textContent = on ? "🔇 Text only" : "🔊 Voice on";
  b.classList.toggle("danger", on);
}

function sendText() {
  const inp = $("#text-input");
  const t = inp.value.trim();
  if (!t) return;
  if (!app.started) { toast("Pick a model first"); return; }
  send({ type: "text_message", text: t });
  inp.value = "";
}

function reflectMode() {
  document.querySelectorAll(".seg").forEach((b) =>
    b.classList.toggle("active", b.dataset.mode === app.mode));
  const ptt = app.mode === "ptt";
  $("#talk").classList.toggle("hidden", !ptt);
  $("#mode-hint").textContent = ptt
    ? "Hold the button or F9 to talk. Release to get a reply. Press again to interrupt."
    : "Hands-free: just speak. The AI starts listening when it hears you, and you can talk over it to interrupt.";
  setOrb($("#orb").dataset.state || "idle");
}

/* --------------------------------------------------------------- settings */
function opt(value, label, selected) {
  const o = document.createElement("option");
  o.value = value; o.textContent = label; if (selected) o.selected = true; return o;
}
function fillSettings() {
  const s = app.settings; if (!s) return;
  const voice = $("#set-voice"); voice.innerHTML = "";
  app.voices.forEach((v) => voice.appendChild(opt(v, v, v === s.tts.voice)));
  $("#set-th").value = s.vad.threshold; $("#out-th").textContent = s.vad.threshold;
  $("#set-minspeech").value = s.vad.min_speech_ms;
  $("#set-minsilence").value = s.vad.min_silence_ms;
  $("#set-barge").value = s.vad.barge_in_ms;
  $("#set-hotkey").value = s.hotkey;
  $("#set-stt-size").value = s.stt.model_size;
  $("#set-stt-device").value = s.stt.device;
  $("#set-stt-lang").value = s.stt.language || "";
  $("#set-tts-engine").value = s.tts.engine || "orpheus";
  $("#set-tts-lang").value = s.tts.language || "en";
  $("#xtts-note").textContent =
    "For Arabic: set engine = Multilingual, voice language = Arabic, and “I will speak in” = " +
    "Arabic. The voice downloads itself the first time. Tip: Qwen 14B speaks the best Arabic.";
  $("#set-persona").value = (s.persona_override || "").trim() || currentPersona();
  const inp = $("#set-input"), out = $("#set-output");
  inp.innerHTML = ""; out.innerHTML = "";
  inp.appendChild(opt("", "System default", s.audio.input_device == null));
  out.appendChild(opt("", "System default", s.audio.output_device == null));
  app.devices.input.forEach((d) => inp.appendChild(opt(d.index, d.name, d.index === s.audio.input_device)));
  app.devices.output.forEach((d) => out.appendChild(opt(d.index, d.name, d.index === s.audio.output_device)));
}
function saveSettings() {
  const num = (id) => Number($(id).value);
  const dev = (id) => $(id).value === "" ? null : Number($(id).value);
  const stt = $("#set-stt-device").value;
  const patch = {
    hotkey: $("#set-hotkey").value.trim() || "f9",
    persona_override: $("#set-persona").value,
    tts: {
      voice: $("#set-voice").value,
      engine: $("#set-tts-engine").value,
      language: $("#set-tts-lang").value,
    },
    vad: {
      threshold: num("#set-th"), min_speech_ms: num("#set-minspeech"),
      min_silence_ms: num("#set-minsilence"), barge_in_ms: num("#set-barge"),
    },
    stt: { model_size: $("#set-stt-size").value, device: stt,
           compute_type: stt === "cuda" ? "float16" : "int8",
           language: $("#set-stt-lang").value },
    audio: { input_device: dev("#set-input"), output_device: dev("#set-output") },
  };
  send({ type: "apply_settings", patch });
  $("#settings").classList.add("hidden");
}

/* ------------------------------------------------------------------ toast */
let toastTimer = null;
function toast(text, kind = "") {
  const t = $("#toast");
  t.textContent = text; t.className = "toast " + kind;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.add("hidden"), 4200);
}

/* ------------------------------------------------------------------- wire */
function wire() {
  const talk = $("#talk");
  talk.addEventListener("pointerdown", (e) => { e.preventDefault(); talkDown(); });
  ["pointerup", "pointerleave", "pointercancel"].forEach((ev) =>
    talk.addEventListener(ev, talkUp));

  document.addEventListener("keydown", (e) => {
    if (e.code === "Space" && app.mode === "ptt" && !app.talking &&
        !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName) &&
        !$("#call").classList.contains("hidden")) { e.preventDefault(); talkDown(); }
  });
  document.addEventListener("keyup", (e) => { if (e.code === "Space") talkUp(); });

  document.querySelectorAll(".seg").forEach((b) =>
    b.addEventListener("click", () => { app.mode = b.dataset.mode; send({ type: "set_mode", mode: app.mode }); reflectMode(); }));

  $("#interrupt").addEventListener("click", () => send({ type: "interrupt" }));
  $("#regenerate").addEventListener("click", () => send({ type: "regenerate" }));
  $("#send-text").addEventListener("click", sendText);
  $("#text-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); sendText(); }
  });
  $("#mute-voice").addEventListener("click", () => {
    const on = !(app.settings && app.settings.mute_voice);
    send({ type: "set_mute", on });
  });
  $("#change-model").addEventListener("click", () => {
    $("#call").classList.add("hidden"); $("#picker").classList.remove("hidden");
    send({ type: "refresh" }); renderPicker();
  });
  $("#stop-model").addEventListener("click", () => {
    send({ type: "stop_model" });
    app.current = null; app.started = false; updateModelName();
    $("#call").classList.add("hidden"); $("#picker").classList.remove("hidden");
    toast("Stopping & unloading model…");
  });
  $("#open-settings").addEventListener("click", () => { fillSettings(); $("#settings").classList.remove("hidden"); });
  $("#close-settings").addEventListener("click", () => $("#settings").classList.add("hidden"));
  $("#save-settings").addEventListener("click", saveSettings);
  $("#set-th").addEventListener("input", (e) => $("#out-th").textContent = e.target.value);
  $("#reset-persona").addEventListener("click", () => {
    $("#set-persona").value = currentPersona();
    send({ type: "apply_settings", patch: { persona_override: "" } });
    toast("Reverted to the model's default character");
  });

  // Chats / history drawer
  $("#open-history").addEventListener("click", () => {
    send({ type: "list_sessions" }); renderSessions(); $("#history").classList.remove("hidden");
  });
  $("#close-history").addEventListener("click", () => $("#history").classList.add("hidden"));
  $("#quit").addEventListener("click", () => {
    if (confirm("Stop everything and shut down Voice Call?\n(Unloads the models and closes the app.)")) {
      app.quit = true; send({ type: "quit" });
      $("#stopped").classList.remove("hidden");
    }
  });
  $("#new-chat").addEventListener("click", () => {
    $("#history").classList.add("hidden");
    if (app.current) {
      send({ type: "new_chat", model: app.current });
      $("#picker").classList.add("hidden"); $("#call").classList.remove("hidden");
      $("#transcript").innerHTML = '<div class="empty">Say hi to start the conversation.</div>';
      app.aiEl = null; setOrb("loading");
    } else {
      $("#call").classList.add("hidden"); $("#picker").classList.remove("hidden");
      toast("Pick a model to start a new chat");
    }
  });
}

wire();
connect();
