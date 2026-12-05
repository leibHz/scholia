/* Scholia — frontend in vanilla JavaScript.
   Left panel: upload + documents. Right panel: chat with SSE. */

"use strict";

const POLL_MIN_MS = 2500; // interval while documents are processing and the list is changing
const POLL_MAX_MS = 10000; // the interval grows up to this value while nothing changes
const SNIPPET_LENGTH = 200;

const state = {
  documents: [],
  pollTimer: null, // setTimeout id of the next poll
  pollDelay: POLL_MIN_MS,
  pollBusy: false, // a poll is waiting for its answer
  lastDocsJson: null, // last document list received, to skip redraws when nothing changed
  streaming: false,
  session: null, // the open conversation; null while a new one is not created yet
  draftScope: null, // documents chosen before the conversation exists (null = all)
  scopeBusy: false, // a scope change is being saved
  sessions: [], // conversations shown in the modal
  returnFocus: null,
};

/* ------------------------------ helpers ------------------------------ */

const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function readError(resp) {
  try {
    const body = await resp.json();
    if (body && body.error) return `${body.error.message} (code: ${body.error.code})`;
  } catch (e) { /* response without a JSON body */ }
  return `HTTP error ${resp.status}`;
}

function formatDate(iso) {
  try {
    return new Date(iso).toLocaleString("en-US", { dateStyle: "short", timeStyle: "short" });
  } catch (e) {
    return iso;
  }
}

function formatSize(bytes) {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

/* ----------------------------- documents ----------------------------- */

// Loads the document list. Returns true when it differs from the last load.
async function fetchDocuments() {
  try {
    const resp = await fetch("/documents");
    if (!resp.ok) return false;
    const data = await resp.json();
    const documents = data.documents || [];
    const json = JSON.stringify(documents);
    if (json === state.lastDocsJson) return false; // unchanged: skip the redraw
    state.lastDocsJson = json;
    const previous = new Map(state.documents.map((d) => [d.id, d.status]));
    state.documents = documents;
    announceTransitions(previous);
    renderDocuments();
    return true;
  } catch (e) {
    /* server offline: keep the current list */
    return false;
  }
}

function renderDocuments() {
  const list = $("doc-list");
  const empty = $("doc-empty");
  // the list is rebuilt on every refresh, so a focused checkbox is found again afterwards
  const active = document.activeElement;
  const focusedDocId = active && active.dataset ? active.dataset.docId : null;
  list.innerHTML = "";

  const outdated = state.documents.filter((d) => d.status === "desatualizado");
  renderOutdatedBanner(outdated);

  empty.classList.toggle("hidden", state.documents.length > 0);

  for (const doc of state.documents) {
    list.appendChild(renderDocumentItem(doc));
  }

  if (focusedDocId) {
    const box = Array.from(list.querySelectorAll("input[data-doc-id]")).find(
      (candidate) => candidate.dataset.docId === focusedDocId
    );
    if (box) box.focus();
  }

  renderChatHeader();
  renderIndexStatus();
  schedulePolling();
}

const STATUS_LABELS = {
  processando: "Processing",
  pronto: "Ready",
  erro: "Error",
  desatualizado: "Outdated",
};

function renderDocumentItem(doc) {
  const item = el("li", "doc-item");

  const head = el("div", "doc-head");
  const title = el("div", "doc-title");

  // Which documents the model may search in the current conversation.
  // Only ready documents can be chosen; the others stay visible but disabled.
  const use = el("label", "doc-use");
  const box = el("input");
  box.type = "checkbox";
  box.dataset.docId = doc.id;
  box.disabled = doc.status !== "pronto";
  box.checked = !box.disabled && isSelected(doc.id);
  box.setAttribute("aria-label", `Use "${doc.filename}" in this conversation`);
  if (box.disabled) box.title = "Available when the document is ready";
  box.addEventListener("change", () => toggleDocument(doc, box.checked));
  use.appendChild(box);
  title.appendChild(use);
  title.appendChild(el("span", "doc-name", doc.filename));
  head.appendChild(title);

  const remove = el("button", "btn-icon", "Delete");
  remove.type = "button";
  remove.addEventListener("click", () => deleteDocument(doc));
  head.appendChild(remove);
  item.appendChild(head);

  const meta = el("div", "doc-meta");
  const statusLabel = STATUS_LABELS[doc.status] || doc.status;
  const status = el("span", `status status-${doc.status}`, statusLabel);
  meta.appendChild(status);
  if (doc.pages) meta.appendChild(el("span", "", `${doc.pages} page(s)`));
  if (doc.chunk_count) meta.appendChild(el("span", "", `${doc.chunk_count} chunks`));
  meta.appendChild(el("span", "", `${formatSize(doc.size_bytes)} · ${formatDate(doc.uploaded_at)}`));
  item.appendChild(meta);

  const stage = stageInfo(doc);
  if (stage) {
    item.appendChild(el("div", stage.ready ? "doc-stage ready" : "doc-stage", stage.text));
    if (stage.ratio !== null) item.appendChild(progressBar(stage.ratio));
  }

  if (doc.error_message) {
    item.appendChild(el("div", "doc-error", doc.error_message));
  }

  const notes = extractionNotes(doc.extraction);
  if (notes.length) {
    const box = el("div", "doc-notes");
    for (const note of notes) {
      box.appendChild(el("div", note.warning ? "doc-note warning" : "doc-note", note.text));
    }
    item.appendChild(box);
  }
  return item;
}

const MAX_LISTED_PAGES = 12;

function formatPageList(pages) {
  const shown = pages.slice(0, MAX_LISTED_PAGES).join(", ");
  const rest = pages.length - MAX_LISTED_PAGES;
  return rest > 0 ? `${shown} and ${rest} more` : shown;
}

// Turns the extraction report (OCR and vision per page) into short notes for the list.
function extractionNotes(report) {
  if (!report) return [];
  const notes = [];
  const missing = report.without_text || [];
  if (missing.length) {
    notes.push({
      warning: true,
      text: `No text on ${missing.length} of ${report.pages} page(s): ${formatPageList(missing)}. These pages are excluded from search.`,
    });
  }
  if (report.from_ocr) {
    notes.push({ warning: false, text: `OCR applied to ${report.from_ocr} page(s).` });
  }
  if (report.from_vision) {
    notes.push({ warning: false, text: `Vision model transcribed ${report.from_vision} page(s).` });
  }
  if (report.figures_described) {
    notes.push({ warning: false, text: `Figures described on ${report.figures_described} page(s).` });
  }
  for (const warning of report.warnings || []) {
    notes.push({ warning: true, text: warning });
  }
  return notes;
}

const STAGE_LABELS = {
  iniciando: "Starting",
  extraindo: "Extracting text",
  gerando_embeddings: "Generating embeddings",
  gravando: "Saving to the index",
};

// What the user should read under a document: the current stage, its progress,
// or the moment it became available for questions.
function stageInfo(doc) {
  if (doc.status === "processando") {
    const label = STAGE_LABELS[doc.stage] || "Processing";
    const current = doc.progress_current;
    const total = doc.progress_total;
    if (doc.stage === "extraindo" && total) {
      return { text: `${label}: page ${current} of ${total}`, ratio: current / total };
    }
    if (doc.stage === "gerando_embeddings" && total) {
      return { text: `${label}: ${current} of ${total} chunks`, ratio: current / total };
    }
    return { text: `${label}...`, ratio: null };
  }
  if (doc.status === "pronto" && doc.indexed_at) {
    return {
      text: `Available for questions since ${formatDate(doc.indexed_at)}`,
      ratio: null,
      ready: true,
    };
  }
  if (doc.status === "desatualizado") {
    return { text: "Excluded from search until reindexed", ratio: null };
  }
  return null;
}

function progressBar(ratio) {
  const track = el("div", "progress");
  const fill = el("span");
  const percent = Math.min(Math.max(ratio, 0), 1) * 100;
  fill.style.width = `${Math.round(percent)}%`;
  track.appendChild(fill);
  return track;
}

// Tells the user when a document finishes or fails, even if they are not looking at its card.
function announceTransitions(previous) {
  for (const doc of state.documents) {
    const before = previous.get(doc.id);
    if (!before || before === doc.status) continue;
    if (doc.status === "pronto") {
      showUploadStatus(`${doc.filename} is available for questions.`, false);
    } else if (doc.status === "erro") {
      showUploadStatus(`${doc.filename}: ${doc.error_message || "processing failed"}`, true);
    }
  }
}

// Banner above the chat: whether questions can already use every document.
function renderIndexStatus() {
  const banner = $("index-status");
  const processing = state.documents.filter((d) => d.status === "processando");
  const ready = state.documents.filter((d) => d.status === "pronto");
  if (!processing.length) {
    banner.classList.add("hidden");
    return;
  }
  const note = ready.length
    ? "Questions use only documents that are already ready."
    : "No documents are ready yet: wait before asking questions.";
  $("index-status-text").textContent = `Indexing ${processing.length} document(s). ${note}`;
  banner.classList.remove("hidden");
}

function renderOutdatedBanner(outdated) {
  const banner = $("outdated-banner");
  if (!outdated.length) {
    banner.classList.add("hidden");
    return;
  }
  const names = outdated.map((d) => d.filename).join(", ");
  $("outdated-text").textContent =
    `Some documents are outdated (the embedding model/profile changed): ${names}. ` +
    "Search is disabled for them until they are reindexed.";
  banner.classList.remove("hidden");
}

const isProcessing = () => state.documents.some((d) => d.status === "processando");

function schedulePolling() {
  if (isProcessing()) ensurePollLoop();
  else stopPolling();
}

// One poll at a time: the next request is only scheduled after the previous answer,
// so requests never pile up. The delay doubles while nothing changes (up to
// POLL_MAX_MS) and goes back to the minimum as soon as the list changes.
function ensurePollLoop() {
  if (state.pollTimer || state.pollBusy || document.hidden) return;
  state.pollTimer = setTimeout(pollTick, state.pollDelay);
}

async function pollTick() {
  state.pollTimer = null;
  state.pollBusy = true;
  let changed = false;
  try {
    changed = await fetchDocuments();
  } finally {
    state.pollBusy = false;
  }
  if (!isProcessing()) {
    state.pollDelay = POLL_MIN_MS;
    return;
  }
  state.pollDelay = changed ? POLL_MIN_MS : Math.min(state.pollDelay * 2, POLL_MAX_MS);
  ensurePollLoop();
}

function stopPolling() {
  clearTimeout(state.pollTimer);
  state.pollTimer = null;
  state.pollDelay = POLL_MIN_MS;
}

// No requests while the tab is hidden. When it comes back, refresh at once and resume.
function onVisibilityChange() {
  if (document.hidden) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
    return;
  }
  // one refresh shows whatever changed while the tab was hidden, then polling resumes if needed
  state.pollDelay = POLL_MIN_MS;
  fetchDocuments().then(schedulePolling);
}

document.addEventListener("visibilitychange", onVisibilityChange);

async function deleteDocument(doc) {
  if (!window.confirm(`Delete "${doc.filename}"? The indexed chunks will also be removed.`)) {
    return;
  }
  try {
    const resp = await fetch(`/documents/${doc.id}`, { method: "DELETE" });
    if (!resp.ok) throw new Error(await readError(resp));
    await fetchDocuments();
    await refreshSessionScope();
  } catch (e) {
    showUploadStatus(`Failed to delete: ${e.message}`, true);
  }
}

/* ------------------------------ upload ------------------------------- */

async function uploadFiles(fileList) {
  const files = Array.from(fileList || []).filter((f) => f.size > 0 || true);
  if (!files.length) return;

  const form = new FormData();
  for (const file of files) form.append("files", file, file.name);

  showUploadStatus(`Uploading ${files.length} file(s)...`, false);
  try {
    const resp = await fetch("/documents", { method: "POST", body: form });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(await readError(resp));

    for (const error of data.errors || []) {
      showUploadStatus(`${error.filename}: ${error.message}`, true);
    }
    if ((data.documents || []).length) {
      showUploadStatus(
        `${data.documents.length} file(s) accepted. Processing...`, false
      );
    }
    await fetchDocuments();
  } catch (e) {
    showUploadStatus(`Upload failed: ${e.message}`, true);
  }
}

function showUploadStatus(message, isError) {
  const box = $("upload-status");
  box.textContent = message;
  box.classList.toggle("error", Boolean(isError));
}

/* ------------------------------- chat -------------------------------- */

const JSON_HEADERS = { "Content-Type": "application/json" };

async function api(path, options) {
  const resp = await fetch(path, options);
  if (!resp.ok) throw new Error(await readError(resp));
  return resp.json();
}

/* --------------------------- document scope --------------------------- */

function readyDocuments() {
  return state.documents.filter((d) => d.status === "pronto");
}

// null means "all documents" (including future uploads); an array is an explicit selection.
function currentScope() {
  return state.session ? state.session.document_ids : state.draftScope;
}

function isSelected(docId) {
  const scope = currentScope();
  return scope === null || scope.includes(docId);
}

function selectedCount() {
  return readyDocuments().filter((d) => isSelected(d.id)).length;
}

function noDocumentSelected() {
  return currentScope() !== null && selectedCount() === 0;
}

async function setScope(ids) {
  if (state.scopeBusy) {
    renderDocuments(); // a save is still running: put the checkboxes back as they were
    return;
  }
  if (state.session) {
    state.scopeBusy = true;
    try {
      const data = await api(`/sessions/${state.session.id}`, {
        method: "PATCH",
        headers: JSON_HEADERS,
        body: JSON.stringify({ document_ids: ids }),
      });
      state.session = data.session;
    } catch (e) {
      showUploadStatus(`Could not save the selection: ${e.message}`, true);
    } finally {
      state.scopeBusy = false;
    }
  } else {
    state.draftScope = ids;
  }
  renderDocuments();
}

function toggleDocument(doc, checked) {
  const ready = readyDocuments().map((d) => d.id);
  const scope = currentScope();
  const chosen = new Set(scope === null ? ready : scope);
  if (checked) chosen.add(doc.id);
  else chosen.delete(doc.id);
  // choosing every ready document goes back to "all", so later uploads are included
  setScope(ready.every((id) => chosen.has(id)) ? null : Array.from(chosen));
}

// A document deleted on the server leaves the session's scope there; mirror it here.
async function refreshSessionScope() {
  if (!state.session) return;
  try {
    const data = await api(`/sessions/${state.session.id}`);
    state.session = data.session;
    renderDocuments();
  } catch (e) { /* the conversation may be gone; the next action will say so */ }
}

function renderChatHeader() {
  const title = state.session && state.session.title ? state.session.title : "New chat";
  $("chat-title").textContent = title;
  $("chat-title").title = title;

  const ready = readyDocuments().length;
  const scope = currentScope();
  let text;
  let warn = false;
  if (!ready) {
    text = "No documents ready.";
  } else if (scope === null) {
    text = `Using all documents (${ready}).`;
  } else if (selectedCount() === 0) {
    text = "No documents selected.";
    warn = true;
  } else {
    text = `Using ${selectedCount()} of ${ready} documents.`;
  }
  $("chat-scope").textContent = text;
  $("chat-scope").classList.toggle("warning", warn);
}

/* ------------------------------ sessions ------------------------------ */

function resetChat() {
  state.session = null;
  state.draftScope = null;
  $("chat-messages").innerHTML = "";
  renderDocuments();
}

function newChat() {
  if (state.streaming) return;
  resetChat();
  $("chat-input").focus();
}

function openSessionsModal() {
  if (state.streaming) return;
  state.returnFocus = document.activeElement;
  $("sessions-modal").classList.remove("hidden");
  $("sessions-close").focus();
  loadSessionsList();
}

function closeSessionsModal() {
  $("sessions-modal").classList.add("hidden");
  if (state.returnFocus && state.returnFocus.focus) state.returnFocus.focus();
  state.returnFocus = null;
}

function isSessionsModalOpen() {
  return !$("sessions-modal").classList.contains("hidden");
}

async function loadSessionsList() {
  const status = $("sessions-status");
  let failed = false;
  try {
    const data = await api("/sessions");
    state.sessions = data.sessions || [];
    status.textContent = "";
  } catch (e) {
    failed = true;
    state.sessions = [];
    status.textContent = `Could not load conversations: ${e.message}`;
  }
  const list = $("sessions-list");
  list.innerHTML = "";
  for (const session of state.sessions) list.appendChild(renderSessionItem(session));
  $("sessions-empty").classList.toggle("hidden", failed || state.sessions.length > 0);
}

function sessionScopeLabel(session) {
  if (session.document_ids === null) return "All documents";
  const count = session.document_ids.length;
  return count === 1 ? "1 document" : `${count} documents`;
}

function renderSessionItem(session) {
  const isCurrent = state.session && state.session.id === session.id;
  const item = el("li", isCurrent ? "session-item active" : "session-item");

  const open = el("button", "session-open");
  open.type = "button";
  open.appendChild(el("span", "session-title", session.title || "Untitled conversation"));
  const messages = session.message_count === 1 ? "1 message" : `${session.message_count} messages`;
  open.appendChild(
    el("span", "session-meta", `${formatDate(session.updated_at)} · ${messages} · ${sessionScopeLabel(session)}`)
  );
  open.addEventListener("click", () => openSession(session.id));

  const remove = el("button", "btn-icon", "Delete");
  remove.type = "button";
  remove.setAttribute("aria-label", `Delete the conversation "${session.title || "untitled"}"`);
  remove.addEventListener("click", () => deleteSession(session));

  item.appendChild(open);
  item.appendChild(remove);
  return item;
}

async function openSession(id) {
  if (state.streaming) return;
  try {
    const data = await api(`/sessions/${id}`);
    state.session = data.session;
    renderConversation(data.messages);
    renderDocuments();
    closeSessionsModal();
    $("chat-input").focus();
  } catch (e) {
    $("sessions-status").textContent = `Could not open the conversation: ${e.message}`;
  }
}

async function deleteSession(session) {
  const name = session.title || "untitled";
  if (!window.confirm(`Delete the conversation "${name}"? Its messages will be removed.`)) return;
  try {
    const resp = await fetch(`/sessions/${session.id}`, { method: "DELETE" });
    if (!resp.ok) throw new Error(await readError(resp));
    if (state.session && state.session.id === session.id) resetChat();
    await loadSessionsList();
  } catch (e) {
    $("sessions-status").textContent = `Failed to delete: ${e.message}`;
  }
}

function renderConversation(messages) {
  $("chat-messages").innerHTML = "";
  for (const message of messages) {
    if (message.role === "user") renderMessage("user", message.content);
    else renderAssistantMessage(message.content, message.sources);
  }
  scrollChat();
}

function renderAssistantMessage(text, sources) {
  const wrap = el("div", "msg msg-assistant");
  wrap.appendChild(el("div", "msg-bubble", text));
  if (sources && sources.length) wrap.appendChild(renderSources(sources));
  $("chat-messages").appendChild(wrap);
}

// Keeps Tab inside the dialog while it is open.
function trapFocus(event) {
  if (event.key !== "Tab" || !isSessionsModalOpen()) return;
  const focusable = Array.from($("sessions-modal").querySelectorAll("button:not([disabled])"));
  if (!focusable.length) return;
  const first = focusable[0];
  const last = focusable[focusable.length - 1];
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  }
}

/* -------------------------------- chat -------------------------------- */

async function sendQuestion(question) {
  if (noDocumentSelected()) {
    showUploadStatus("Select at least one document to ask a question.", true);
    return;
  }
  setStreaming(true);
  $("chat-input").value = "";
  renderMessage("user", question);

  try {
    if (!state.session) {
      // only documents that still exist can be sent as the scope
      const ids =
        state.draftScope === null
          ? null
          : state.draftScope.filter((id) => state.documents.some((d) => d.id === id));
      const data = await api("/sessions", {
        method: "POST",
        headers: JSON_HEADERS,
        body: JSON.stringify({ document_ids: ids }),
      });
      state.session = data.session;
    }
  } catch (e) {
    showChatError(`Could not start the conversation: ${e.message}`);
    $("chat-input").value = question;
    setStreaming(false);
    return;
  }
  await streamChat({ question, session_id: state.session.id });
}

function renderMessage(role, text) {
  const wrap = el("div", `msg msg-${role}`);
  const bubble = el("div", "msg-bubble", text);
  wrap.appendChild(bubble);
  $("chat-messages").appendChild(wrap);
  scrollChat();
  return bubble;
}

function renderAssistantPlaceholder() {
  const wrap = el("div", "msg msg-assistant");
  const bubble = el("div", "msg-bubble", "");
  const cursor = el("span", "cursor");
  bubble.appendChild(cursor);
  wrap.appendChild(bubble);
  $("chat-messages").appendChild(wrap);
  scrollChat();
  return { wrap, bubble, cursor };
}

function showChatError(message) {
  $("chat-messages").appendChild(el("div", "msg-error", message));
  scrollChat();
}

function applySessionEvent(data) {
  if (!state.session || data.session_id !== state.session.id) return;
  if (data.title) state.session.title = data.title;
  renderChatHeader();
}

async function streamChat(payload) {
  // The only placeholder of the answer: it is either filled in or removed at the end.
  const { wrap, bubble, cursor } = renderAssistantPlaceholder();
  let text = "";
  let sources = null;
  let errorMessage = null;

  try {
    const resp = await fetch("/chat", {
      method: "POST",
      headers: JSON_HEADERS,
      body: JSON.stringify(payload),
    });
    if (!resp.ok) throw new Error(await readError(resp));

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) >= 0) {
        const block = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const event = parseSseBlock(block);
        if (!event) continue;

        if (event.event === "token") {
          text += event.data.text || "";
          renderStreamingText(bubble, cursor, text);
        } else if (event.event === "sources") {
          sources = event.data.sources || [];
        } else if (event.event === "session") {
          applySessionEvent(event.data);
        } else if (event.event === "error") {
          errorMessage = event.data.message || "unknown error";
        }
        // "done" only ends the stream
      }
    }
  } catch (e) {
    errorMessage = `Connection failed: ${e.message}`;
  }

  cursor.remove();
  if (!text.trim() && !errorMessage) errorMessage = "The model returned no text.";
  if (!text.trim()) {
    wrap.remove(); // no empty bubble is left behind
    $("chat-input").value = payload.question; // nothing was saved, so the question can be sent again
  } else {
    bubble.textContent = text;
    if (sources && sources.length) wrap.appendChild(renderSources(sources));
  }
  if (errorMessage) showChatError(errorMessage); // also after a partial answer
  setStreaming(false);
  scrollChat();
}

function renderStreamingText(bubble, cursor, text) {
  bubble.textContent = text;
  bubble.appendChild(cursor);
  scrollChat();
}

function renderSources(sources) {
  const box = el("div", "sources");
  box.appendChild(el("p", "sources-title", `Sources (${sources.length})`));
  for (const source of sources) {
    const button = el("button", "source");
    button.type = "button";
    const ref = el("span", "source-ref", `${source.file} · p. ${source.page}`);
    const snippetText =
      source.text.length > SNIPPET_LENGTH
        ? source.text.slice(0, SNIPPET_LENGTH) + "..."
        : source.text;
    const snippet = el("span", "source-snippet", snippetText);
    button.appendChild(ref);
    button.appendChild(snippet);

    let expanded = false;
    button.addEventListener("click", () => {
      expanded = !expanded;
      snippet.textContent = expanded ? source.text : snippetText;
    });
    box.appendChild(button);
  }
  return box;
}

function parseSseBlock(block) {
  let event = null;
  let data = null;
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data = line.slice(5).trim();
  }
  if (!event) return null;
  let parsed = {};
  if (data) {
    try { parsed = JSON.parse(data); } catch (e) { parsed = {}; }
  }
  return { event, data: parsed };
}

function setStreaming(active) {
  state.streaming = active;
  $("btn-send").disabled = active;
  $("chat-input").disabled = active;
  $("btn-sessions").disabled = active;
  $("btn-new-chat").disabled = active;
  if (!active) $("chat-input").focus();
}

function scrollChat() {
  const messages = $("chat-messages");
  messages.scrollTop = messages.scrollHeight;
}

/* ------------------------------ events ------------------------------ */

document.addEventListener("DOMContentLoaded", () => {
  const dropzone = $("dropzone");
  const fileInput = $("file-input");

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") fileInput.click();
  });
  fileInput.addEventListener("change", () => {
    uploadFiles(fileInput.files);
    fileInput.value = "";
  });

  ["dragenter", "dragover"].forEach((name) =>
    dropzone.addEventListener(name, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((name) =>
    dropzone.addEventListener(name, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    })
  );
  dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer && e.dataTransfer.files) {
      uploadFiles(e.dataTransfer.files);
    }
  });

  $("btn-reindex").addEventListener("click", async () => {
    showUploadStatus("Reindexing documents...", false);
    try {
      const resp = await fetch("/documents/reindex", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ todos: false }),
      });
      if (!resp.ok) throw new Error(await readError(resp));
      const data = await resp.json();
      showUploadStatus(
        data.total ? `${data.total} document(s) queued for reindexing.` : "Nothing to reindex.",
        false
      );
      await fetchDocuments();
    } catch (e) {
      showUploadStatus(`Reindexing failed: ${e.message}`, true);
    }
  });

  $("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = $("chat-input");
    const question = input.value.trim();
    if (!question || state.streaming) return;
    sendQuestion(question);
  });

  $("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form").requestSubmit();
    }
  });

  $("btn-sessions").addEventListener("click", openSessionsModal);
  $("btn-new-chat").addEventListener("click", newChat);
  $("sessions-close").addEventListener("click", closeSessionsModal);
  $("sessions-modal").addEventListener("click", (e) => {
    if (e.target === $("sessions-modal")) closeSessionsModal(); // click on the backdrop
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && isSessionsModalOpen()) closeSessionsModal();
    trapFocus(e);
  });
  $("btn-select-all").addEventListener("click", () => setScope(null));
  $("btn-select-none").addEventListener("click", () => setScope([]));

  renderChatHeader();
  fetchDocuments();
});
