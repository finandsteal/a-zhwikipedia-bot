const state = {
  items: [],
  index: 0,
  offset: 0,
  limit: 10000,
  total: 0,
  filter: "all",
  q: "",
  script: "original",
  stats: null,
  loading: false,
  history: [],
};

const $ = (id) => document.getElementById(id);
const card = $("card");
const empty = $("empty");
const toastEl = $("toast");

const THEME_KEY = "annotator-theme";

function currentTheme() {
  return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const button = $("theme");
  if (button) {
    button.textContent = theme === "dark" ? "☀️ 淺色" : "🌙 深色";
    button.setAttribute(
      "aria-label",
      theme === "dark" ? "切換為淺色主題" : "切換為深色主題"
    );
  }
}

applyTheme(currentTheme());
$("theme")?.addEventListener("click", () => {
  const next = currentTheme() === "dark" ? "light" : "dark";
  try {
    localStorage.setItem(THEME_KEY, next);
  } catch (e) {}
  applyTheme(next);
});

try {
  const savedScript = localStorage.getItem("annotator-script");
  if (["original", "simplified", "traditional"].includes(savedScript)) {
    state.script = savedScript;
  }
} catch (e) {}

const scriptSelect = $("script");
if (scriptSelect) {
  scriptSelect.value = state.script;
  scriptSelect.addEventListener("change", (e) => {
    state.script = e.target.value;
    try {
      localStorage.setItem("annotator-script", state.script);
    } catch (err) {}
    refreshScript();
  });
}

function showToast(text) {
  toastEl.textContent = text;
  toastEl.classList.add("show");
  clearTimeout(showToast.t);
  showToast.t = setTimeout(() => toastEl.classList.remove("show"), 1200);
}

function fmtTime(value) {
  if (!value) return "";
  return String(value).replace("T", " ").replace("Z", " UTC");
}

function setStats(stats) {
  state.stats = stats;
  if (!stats) return;
  $("stats").textContent =
    `已標 ${stats.done} / ${stats.total}（${stats.percent}%） · 破壞 ${stats.bad} · 善意 ${stats.good} · 跳過 ${stats.skip}`;
  $("progress-bar").style.width = `${stats.percent}%`;
}

function labelBadge(label) {
  if (!label) return "";
  const text = label === "bad" ? "已標：破壞" : label === "good" ? "已標：善意" : "已標：跳過";
  return `<span class="badge ${label}">${text}</span>`;
}

function render() {
  const item = state.items[state.index];
  if (!item) {
    card.innerHTML = `<div class="empty" id="empty">沒有符合條件的項目。<br>試著切換「全部」或清除搜尋。</div>`;
    $("bad").disabled = $("good").disabled = $("skip").disabled = $("undo").disabled = true;
    return;
  }
  $("bad").disabled = $("good").disabled = $("skip").disabled = $("undo").disabled = false;
  const score = item.score == null ? "" : `<span class="score">score ${Number(item.score).toFixed(3)}</span>`;
  const added = item.added ? item.added : "（沒有新增文字）";
  const removed = item.removed ? item.removed : "（沒有刪除文字）";
  card.innerHTML = `
    <div class="meta">
      <a class="title" href="${item.url}" target="_blank" rel="noopener">${escapeHtml(item.title || "(無標題)")}</a>
      ${labelBadge(item.label)}
      ${score}
    </div>
    <div class="meta">
      <span>${escapeHtml(item.user || "?")}</span>
      <span>${fmtTime(item.timestamp)}</span>
      <span class="badge">${escapeHtml(item.source || "unknown")}</span>
      <span>${escapeHtml(item.comment || "")}</span>
    </div>
    <div class="diff">
      <div class="diff-col removed">
        <h3>移除 ${item.removed_chars || 0} 字</h3>
        <pre class="diff-text ${item.removed ? "" : "empty"}">${escapeHtml(removed)}</pre>
      </div>
      <div class="diff-col added">
        <h3>新增 ${item.added_chars || 0} 字</h3>
        <pre class="diff-text ${item.added ? "" : "empty"}">${escapeHtml(added)}</pre>
      </div>
    </div>
    ${(item.context_old || item.context_new) ? `
    <details class="context">
      <summary>上下文（前後文）</summary>
      <div class="context-grid">
        <div><h4>舊版上下文</h4><pre>${escapeHtml(item.context_old || "（無）")}</pre></div>
        <div><h4>新版上下文</h4><pre>${escapeHtml(item.context_new || "（無）")}</pre></div>
      </div>
    </details>` : ""}
    <div class="note-row">
      <input id="note" type="text" maxlength="2000" placeholder="可選：備註（例如：善意事實更新 / LTA / 誤判原因）" value="${escapeAttr(item.note || "")}">
      <span class="hint">${state.index + 1} / ${state.items.length}（佇列 ${state.total}）</span>
    </div>
  `;
  $("note").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); label("bad"); }
    if (e.key === "Escape") $("note").blur();
  });
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function escapeAttr(s) { return escapeHtml(s).replace(/"/g, "&quot;"); }

async function load(reset = false) {
  if (state.loading) return;
  state.loading = true;
  if (reset) {
    state.items = [];
    state.index = 0;
    state.offset = 0;
  }
  const url = `/api/items?filter=${encodeURIComponent(state.filter)}&q=${encodeURIComponent(state.q)}&offset=${state.offset}&limit=${state.limit}&script=${encodeURIComponent(state.script)}`;
  try {
    const res = await fetch(url);
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "load failed");
    state.total = data.total;
    state.items = state.items.concat(data.items);
    state.offset += data.items.length;
    setStats(data.stats);
    if (state.index >= state.items.length && data.items.length === 0) {
      state.index = Math.max(0, state.items.length - 1);
    }
    render();
  } catch (err) {
    card.innerHTML = `<div class="empty">載入失敗：${escapeHtml(err.message)}</div>`;
  } finally {
    state.loading = false;
  }
}

async function refreshScript() {
  const current = state.items[state.index];
  const revid = current ? current.revid : null;
  const draftNote = $("note")?.value ?? null;
  await load(true);
  if (revid !== null) {
    const index = state.items.findIndex((item) => item.revid === revid);
    if (index >= 0) {
      state.index = index;
      render();
    }
  }
  if (draftNote !== null) {
    const note = $("note");
    if (note) note.value = draftNote;
  }
}

async function label(kind) {
  const item = state.items[state.index];
  if (!item) return;
  const note = $("note")?.value || "";
  const previous = item.label || null;
  $("bad").disabled = $("good").disabled = $("skip").disabled = true;
  try {
    const res = await fetch("/api/label", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ revid: item.revid, label: kind, note }),
    });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "save failed");
    state.history.push({ revid: item.revid, previous, index: state.index });
    item.label = kind;
    item.note = note;
    setStats(data.stats);
    showToast(kind === "bad" ? "已標：破壞" : kind === "good" ? "已標：善意" : "已跳過");
    state.index += 1;
    if (state.index >= state.items.length - 3) await load(false);
    render();
  } catch (err) {
    showToast(`儲存失敗：${err.message}`);
  } finally {
    $("bad").disabled = $("good").disabled = $("skip").disabled = false;
  }
}

async function undo() {
  const last = state.history.pop();
  if (!last) { showToast("沒有可復原的動作"); return; }
  try {
    if (last.previous) {
      await fetch("/api/label", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ revid: last.revid, label: last.previous, note: "" }),
      });
    } else {
      await fetch(`/api/label?revid=${last.revid}`, { method: "DELETE" });
    }
    const item = state.items.find((x) => x.revid === last.revid);
    if (item) item.label = last.previous;
    state.index = last.index;
    const res = await fetch("/api/stats");
    const data = await res.json();
    if (data.ok) setStats(data);
    render();
    showToast("已復原");
  } catch (err) {
    showToast(`復原失敗：${err.message}`);
  }
}

function move(delta) {
  const next = state.index + delta;
  if (next < 0 || next >= state.items.length) return;
  state.index = next;
  render();
}

document.addEventListener("keydown", (e) => {
  const tag = (e.target.tagName || "").toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") {
    if (e.key === "Escape") e.target.blur();
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "1" || k === "a") { e.preventDefault(); label("bad"); }
  else if (k === "2" || k === "d") { e.preventDefault(); label("good"); }
  else if (k === "s" || k === " ") { e.preventDefault(); label("skip"); }
  else if (k === "u") { e.preventDefault(); undo(); }
  else if (e.key === "ArrowRight") { e.preventDefault(); move(1); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); move(-1); }
});

let searchTimer;
$("search").addEventListener("input", (e) => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    state.q = e.target.value.trim();
    load(true);
  }, 220);
});
$("filter").addEventListener("change", (e) => {
  state.filter = e.target.value;
  load(true);
});
$("bad").addEventListener("click", () => label("bad"));
$("good").addEventListener("click", () => label("good"));
$("skip").addEventListener("click", () => label("skip"));
$("undo").addEventListener("click", undo);

load(true);
