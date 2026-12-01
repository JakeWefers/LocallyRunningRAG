"use strict";

const $ = selector => document.querySelector(selector);
const state = {status: null, chats: [], current: null, running: false, observedJobs: new Set()};
let toastTimer;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function countLabel(count, noun) {
  return `${count.toLocaleString()} ${noun}${count === 1 ? "" : "s"}`;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {"X-Local-RAG": "1", ...(options.body instanceof FormData ? {} : {"Content-Type": "application/json"}), ...options.headers},
  });
  if (!response.ok) {
    let message = `Request failed (${response.status}).`;
    try {
      const data = await response.json();
      message = typeof data.detail === "string" ? data.detail : "Check the request and try again.";
    } catch (_) { /* A disconnected local server may not return JSON. */ }
    throw new Error(message);
  }
  return response;
}

function toast(message) {
  clearTimeout(toastTimer);
  $("#toast").textContent = message;
  $("#toast").hidden = false;
  toastTimer = setTimeout(() => { $("#toast").hidden = true; }, 6500);
}

function showLibrary() {
  const dialog = $("#library-dialog");
  if (!dialog.open) dialog.showModal();
  refreshStatus();
}

async function refreshStatus() {
  try {
    state.status = await (await api("/api/status")).json();
    renderStatus();
  } catch (_) {
    $("#setup-banner").hidden = false;
    $("#setup-banner").textContent = "The local app is not responding. Restart Start.command, then reload this page.";
  }
}

function renderStatus() {
  const s = state.status;
  $("#model-status").textContent = `${s.chat_model} · ${s.ready ? "local" : "setup needed"}`;
  $("#question").placeholder = s.document_count ? "Ask about your documents…" : "Open Documents to add files…";
  const banner = $("#setup-banner");
  banner.replaceChildren();
  banner.hidden = s.ready;
  if (!s.ollama_available) {
    banner.append(el("strong", "", "Open Ollama to connect your local models. "), document.createTextNode("This app only connects to Ollama on this Mac."));
  } else if (s.missing_models.length) {
    banner.append(el("strong", "", "One-time setup: download the missing models in Terminal. "));
    for (const model of s.missing_models) {
      banner.append(el("code", "", `ollama pull ${model}`), document.createTextNode(" "));
    }
    banner.append(document.createTextNode("After setup, the app works with Wi-Fi off."));
  }
  const librarySummary = `${countLabel(s.document_count, "document")} · ${countLabel(s.chunk_count, "indexed passage")}`;
  $("#library-summary").textContent = s.document_count ? librarySummary : "No indexed documents yet";
  const unavailable = !s.ready || state.running || s.jobs.some(j => ["queued", "indexing"].includes(j.status));
  $("#dialog-samples").disabled = unavailable;
  $("#send").disabled = unavailable;
  $("#question").disabled = state.running;
  renderDocuments(unavailable || s.busy);
  renderImportProgress(s.jobs);
}

function renderDocuments(reindexDisabled) {
  const container = $("#document-list");
  container.replaceChildren();
  if (!state.status.documents.length) {
    container.append(el("p", "muted", "Add documents or load the Altium sample."));
    return;
  }
  for (const doc of state.status.documents) {
    const row = el("div", "document-row");
    const info = el("div", "document-info");
    const title = el("strong", "", doc.name);
    if (doc.example) title.append(el("span", "sample-tag", "Sample"));
    info.append(title);
    if (doc.status === "ready") {
      const location = doc.name.toLowerCase().endsWith(".pdf") ? countLabel(doc.pages, "page") : "Text document";
      info.append(el("p", "", `${location} · ${countLabel(doc.chunks, "indexed passage")}`));
    } else if (doc.status === "reindex") info.append(el("p", "", "Reindex to make this document searchable with the 4B embedder."));
    else if (doc.status === "error") info.append(el("p", "document-error", doc.error));
    else info.append(el("p", "", "Indexing…"));
    for (const warning of doc.warnings) info.append(el("p", "document-warning", warning));
    const actions = el("div", "document-actions");
    if (["reindex", "error"].includes(doc.status)) {
      const reindex = el("button", "", "Reindex");
      reindex.setAttribute("aria-label", `Reindex ${doc.name}`);
      reindex.disabled = reindexDisabled;
      reindex.addEventListener("click", async () => {
        reindex.disabled = true;
        try {
          await api(`/api/documents/${doc.id}/reindex`, {method: "POST"});
          await refreshStatus();
        } catch (error) {
          reindex.disabled = false;
          toast(error.message);
        }
      });
      actions.append(reindex);
    }
    const remove = el("button", "", "Remove");
    remove.setAttribute("aria-label", `Remove ${doc.name}`);
    remove.disabled = state.running || state.status.busy || doc.status === "indexing";
    remove.addEventListener("click", async () => {
      if (!confirm(`Remove “${doc.name}” from the library and delete its stored original? Existing chat answers and excerpts remain until their conversations are deleted.`)) return;
      try { await api(`/api/documents/${doc.id}`, {method: "DELETE"}); await refreshStatus(); }
      catch (error) { toast(error.message); }
    });
    actions.append(remove);
    row.append(info, actions); container.append(row);
  }
}

function renderImportProgress(jobs) {
  const box = $("#import-progress");
  const active = jobs.find(j => ["queued", "indexing"].includes(j.status));
  const last = active || jobs.at(-1);
  box.replaceChildren();
  box.hidden = !last;
  if (!last) return;
  if (active) {
    if (active.chunks_total) {
      box.append(el("strong", "", `Indexing ${active.file}`));
      box.append(el("p", "", `${active.files_done} of ${countLabel(active.files_total, "document")} complete · ${active.chunks_done}/${countLabel(active.chunks_total, "passage")}`));
      const progress = el("progress");
      progress.max = active.chunks_total;
      progress.value = active.chunks_done;
      progress.setAttribute("aria-label", "Passages indexed");
      box.append(progress);
    } else {
      box.append(el("strong", "", active.file ? `Preparing passages from ${active.file}…` : "Waiting to prepare documents…"));
    }
  } else {
    box.append(el("strong", "", last.errors.length ? "Import finished with issues" : "Library is ready"));
    box.append(el("p", "", `${countLabel(last.files_done, "document")} processed${last.skipped ? ` · ${countLabel(last.skipped, "identical file")} skipped` : ""}.`));
    for (const error of last.errors) box.append(el("p", "", error));
    for (const warning of last.warnings) box.append(el("p", "", warning));
  }
  for (const job of jobs) {
    if (["done", "error"].includes(job.status) && !state.observedJobs.has(job.id)) {
      state.observedJobs.add(job.id);
      toast(job.errors.length ? "Some documents could not be indexed. Open your document library for details." : "Your documents are indexed and ready to search.");
    }
  }
}

async function uploadFiles(files) {
  if (!files.length) return;
  const data = new FormData();
  for (const file of files) data.append("files", file);
  try {
    await api("/api/documents", {method: "POST", body: data});
    toast("Import started.");
    await refreshStatus();
  } catch (error) { toast(error.message); }
  $("#file-input").value = "";
}

async function loadSamples() {
  try {
    await api("/api/examples", {method: "POST", body: "{}"});
    showLibrary();
    await refreshStatus();
  } catch (error) { toast(error.message); }
}

async function refreshChats() {
  state.chats = await (await api("/api/chats")).json();
  renderChats();
}

function renderChats() {
  const list = $("#chat-list"); list.replaceChildren();
  if (!state.chats.length) {
    list.append(el("p", "muted", "No conversations yet."));
  }
  for (const chat of state.chats) {
    const row = el("div", `chat-row${state.current?.id === chat.id ? " active" : ""}`);
    const open = el("button", "", chat.title); open.title = chat.title;
    open.addEventListener("click", () => selectChat(chat.id));
    const remove = el("button", "chat-delete", "×"); remove.setAttribute("aria-label", `Delete conversation ${chat.title}`);
    remove.addEventListener("click", async () => {
      if (state.running) return toast("Stop the current response before deleting a conversation.");
      if (!confirm("Delete this conversation and its saved source excerpts? Your document library will remain.")) return;
      try {
        await api(`/api/chats/${chat.id}`, {method: "DELETE"});
        if (state.current?.id === chat.id) { state.current = null; renderConversation(); }
        await refreshChats();
      } catch (error) { toast(error.message); }
    });
    row.append(open, remove); list.append(row);
  }
}

async function selectChat(id) {
  if (state.running) return toast("Stop the current response before changing conversations.");
  try {
    state.current = await (await api(`/api/chats/${id}`)).json();
    setNavOpen(false);
    renderChats(); renderConversation();
  } catch (error) { toast(error.message); }
}

function newConversation() {
  if (state.running) return toast("Stop the current response before starting another conversation.");
  state.current = null;
  setNavOpen(false);
  setSourcesVisible(false);
  renderChats(); renderConversation(); $("#question").focus();
}

function renderConversation() {
  $("#chat-title").textContent = state.current?.title || "New conversation";
  const messages = $("#messages"); messages.replaceChildren();
  let latest;
  for (const message of state.current?.messages || []) {
    messages.append(renderMessage(message));
    if (message.role === "assistant") latest = message;
  }
  renderContextUsage(latest?.trace?.find(entry => entry.action === "context_usage"));
  showSources(latest?.sources || []);
  scrollBottom();
}

function renderContextUsage(usage) {
  const {used_tokens: used, limit_tokens: limit} = usage || {};
  const available = Number.isInteger(used) && used >= 0 && Number.isInteger(limit) && limit > 0;
  $("#context-usage").textContent = available ? `Context ${Math.round(100 * used / limit)}%` : "Context unavailable";
  $("#context-detail").textContent = available
    ? `Last model call used ${used.toLocaleString()} of ${limit.toLocaleString()} tokens.`
    : "Token counts for the last model call are unavailable.";
}

function setNavOpen(open) {
  document.body.classList.toggle("nav-open", open);
  $("#menu-toggle").setAttribute("aria-expanded", String(open));
}

function setSourcesVisible(visible) {
  if (visible) setNavOpen(false);
  $("#sources-panel").hidden = !visible;
  $("#sources-toggle").setAttribute("aria-expanded", String(visible));
}

function openSources(sources) {
  showSources(sources);
  setSourcesVisible(true);
}

function appendInline(parent, text, sources) {
  const parts = text.split(/(\[S\d+\]|\*\*[^*\n]+\*\*|`[^`\n]+`)/g);
  for (const part of parts) {
    if (sources && /^\[S\d+\]$/.test(part)) {
      const label = part.slice(1, -1);
      if (!sources.some(s => s.label === label)) continue;
      const cite = el("button", "citation", part); cite.setAttribute("aria-label", `View source ${label}`);
      cite.addEventListener("click", () => {
        openSources(sources);
        const card = document.getElementById(`source-${label}`);
        card?.scrollIntoView({behavior: "smooth", block: "center"});
        card?.classList.add("highlight");
        setTimeout(() => card?.classList.remove("highlight"), 1800);
      });
      parent.append(cite);
    } else if (part.startsWith("**") && part.endsWith("**")) {
      const strong = el("strong");
      appendInline(strong, part.slice(2, -2), sources);
      parent.append(strong);
    } else if (part.startsWith("`") && part.endsWith("`")) parent.append(el("code", "", part.slice(1, -1)));
    else parent.append(document.createTextNode(part));
  }
}

function renderText(container, text, sources) {
  let list = null, code = null;
  for (const line of text.split("\n")) {
    if (line.startsWith("```")) {
      if (code) { code = null; } else { code = el("pre"); container.append(code); }
      list = null; continue;
    }
    if (code) { code.append(document.createTextNode(line + "\n")); continue; }
    if (!line.trim()) { list = null; continue; }
    let node;
    if (/^#{1,4}\s/.test(line)) { node = el("h3"); appendInline(node, line.replace(/^#{1,4}\s+/, ""), sources); list = null; }
    else if (/^[-*]\s/.test(line)) {
      if (!list) { list = el("ul"); container.append(list); }
      node = el("li"); appendInline(node, line.replace(/^[-*]\s+/, ""), sources); list.append(node); continue;
    } else { node = el("p"); appendInline(node, line, sources); list = null; }
    container.append(node);
  }
}

function renderMessage(message) {
  const box = el("article", `message ${message.role}${message.error ? " error" : ""}`);
  const head = el("div", "message-head", message.role === "assistant" ? "Local Library" : "You");
  const body = el("div", "message-body");
  const sources = message.role === "assistant" ? message.sources || [] : null;
  renderText(body, message.content, sources);
  box.append(head, body);
  const searches = (message.trace || []).filter(t => t.action === "search_documents");
  if (searches.length) {
    const details = el("details", "search-trace"); details.append(el("summary", "", `${searches.length} local semantic search${searches.length === 1 ? "" : "es"}`));
    const list = el("ul");
    for (const trace of searches) list.append(el("li", "", `${trace.query} · ${trace.skipped ? "duplicate skipped" : `${trace.count} passages retrieved`}`));
    details.append(list); box.append(details);
  }
  for (const warning of (message.trace || []).filter(t => t.action === "warning")) box.append(el("p", "response-warning", warning.message));
  if (message.sources?.length) {
    const evidence = el("button", "evidence-button", countLabel(message.sources.length, "retrieved source"));
    evidence.addEventListener("click", () => openSources(message.sources));
    box.append(evidence);
  }
  return box;
}

function showSources(sources) {
  const list = $("#source-list");
  list.replaceChildren();
  if (!sources.length) {
    list.append(el("p", "muted", "No sources yet."));
    return;
  }
  for (const source of sources) {
    const card = el("article", "source-card"); card.id = `source-${source.label}`;
    const head = el("div", "source-heading"); head.append(el("span", "source-label", source.label), el("strong", "source-name", source.name));
    card.append(head, el("div", "source-location", source.location), el("p", "source-text", source.text));
    const details = el("div", "source-details"), isPdf = source.name.toLowerCase().endsWith(".pdf"), original = el("a", "", isPdf ? "Open PDF page" : "Download original");
    original.href = `/api/documents/${encodeURIComponent(source.document_id)}/original${isPdf ? `?inline=true#page=${source.page}` : ""}`;
    if (isPdf) { original.target = "_blank"; original.rel = "noopener"; }
    else original.addEventListener("click", async event => {
      event.preventDefault();
      try {
        const response = await api(original.getAttribute("href"));
        const blob = await response.blob(), url = URL.createObjectURL(blob);
        const link = el("a"); link.href = url; link.download = source.name; link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      } catch (_) { toast("This original document is no longer in the library. The saved excerpt is still shown here."); }
    });
    details.append(original, el("span", "", `Similarity ${Number(source.score).toFixed(2)}`)); card.append(details); list.append(card);
  }
}

function scrollBottom() { requestAnimationFrame(() => { $("#chat-scroll").scrollTop = $("#chat-scroll").scrollHeight; }); }

function setRunning(running) {
  state.running = running;
  $("#activity").hidden = !running;
  $("#send").hidden = running;
  $("#stop").hidden = !running;
  $("#question").disabled = running;
  if (state.status) renderStatus();
}

async function sendQuestion(event) {
  event.preventDefault();
  const question = $("#question").value.trim();
  if (!question || state.running) return;
  if (!state.status?.ready) return toast("Complete the local model setup first. See the setup message above.");
  if (!state.status.document_count) { showLibrary(); return toast("Add documents or load the sample library before asking about your collection."); }
  try {
    if (!state.current) state.current = {...await (await api("/api/chats", {method: "POST", body: "{}"})).json(), messages: []};
    state.current.messages.push({role: "user", content: question});
    state.current.title = state.current.title === "New conversation" ? question.slice(0, 60) : state.current.title;
    $("#question").value = ""; $("#question").style.height = "auto";
    renderConversation(); setRunning(true);
    $("#activity-title").textContent = "Interpreting your question locally…"; $("#activity-query").textContent = "";
    const response = await api(`/api/chats/${state.current.id}/messages`, {method: "POST", body: JSON.stringify({question})});
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let buffer = "", finished = false;
    function consume(line) {
      if (!line.trim()) return;
      const data = JSON.parse(line);
      if (data.type === "status") {
        $("#activity-title").textContent = data.message;
        $("#activity-query").textContent = data.query || "";
      } else if (data.type === "context_usage") renderContextUsage(data);
      else if (data.type === "search") showSources(data.sources);
      else if (["answer", "error"].includes(data.type)) {
        finished = true;
        state.current.messages.push(data.message);
        renderConversation();
      }
    }
    while (true) {
      const {value, done} = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, {stream: true});
      const lines = buffer.split("\n"); buffer = lines.pop();
      for (const line of lines) consume(line);
      if (done) { if (buffer.trim()) consume(buffer); break; }
    }
    if (!finished) throw new Error("The response ended before an answer arrived. Your question is saved; you can try again.");
  } catch (error) {
    toast(error.message);
    if (state.current) {
      try { state.current = await (await api(`/api/chats/${state.current.id}`)).json(); renderConversation(); }
      catch (_) { /* Keep the visible local conversation if the server stopped. */ }
    }
  } finally {
    setRunning(false);
    try { await refreshChats(); await refreshStatus(); } catch (_) { /* Status banner handles reconnects. */ }
    $("#question").focus();
  }
}

$("#composer").addEventListener("submit", sendQuestion);
$("#question").addEventListener("input", event => { event.target.style.height = "auto"; event.target.style.height = Math.min(event.target.scrollHeight, 150) + "px"; });
$("#question").addEventListener("keydown", event => { if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("#composer").requestSubmit(); } });
$("#new-chat").addEventListener("click", newConversation);
$("#open-library").addEventListener("click", showLibrary);
$("#close-library").addEventListener("click", () => $("#library-dialog").close());
$("#dialog-samples").addEventListener("click", loadSamples);
$("#file-input").addEventListener("change", event => uploadFiles([...event.target.files]));
$("#menu-toggle").addEventListener("click", () => {
  const open = !document.body.classList.contains("nav-open");
  if (open) setSourcesVisible(false);
  setNavOpen(open);
});
$("#sources-toggle").addEventListener("click", () => {
  setSourcesVisible($("#sources-panel").hidden);
});
$("#stop").addEventListener("click", async () => {
  if (!state.current) return;
  $("#activity-title").textContent = "Stopping the local response…";
  try { await api(`/api/chats/${state.current.id}/cancel`, {method: "POST", body: "{}"}); }
  catch (error) { toast(error.message); }
});
for (const button of document.querySelectorAll("[data-prompt]")) button.addEventListener("click", () => {
  $("#library-dialog").close();
  $("#question").value = button.dataset.prompt; $("#question").dispatchEvent(new Event("input")); $("#question").focus();
});
const dropzone = $("#dropzone");
for (const type of ["dragenter", "dragover"]) dropzone.addEventListener(type, event => { event.preventDefault(); dropzone.classList.add("dragging"); });
for (const type of ["dragleave", "drop"]) dropzone.addEventListener(type, event => { event.preventDefault(); dropzone.classList.remove("dragging"); });
dropzone.addEventListener("drop", event => uploadFiles([...event.dataTransfer.files]));
document.addEventListener("keydown", event => { if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") { event.preventDefault(); newConversation(); } });

(async function boot() {
  await refreshStatus();
  try { await refreshChats(); } catch (_) { /* The status banner explains a stopped server. */ }
  renderConversation();
  setInterval(refreshStatus, 3000);
})();
