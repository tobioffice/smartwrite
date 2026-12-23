/* SmartWrite content script — inline word completion, spell fixes, and grammar/rewrite panel.
 * Uses Shadow DOM for UI so host page CSS never breaks our widgets.
 */

(() => {
  if (window.__smartwriteLoaded) return;
  window.__smartwriteLoaded = true;

  const state = {
    activeEl: null,
    autoComplete: true,
    tabAccept: true,
    showFab: true,
    compData: null,
    compVisible: false,
    compSelected: 0,
    compSeq: 0,
    panelOpen: false,
    modes: [],
    lastRewrite: null,
    selectedRange: null, // {start, end} when rewriting only a selection
  };

  // Load settings.
  chrome.storage.local.get(["swAutoComplete", "swTabAccept", "swShowFab"], (cfg) => {
    if (cfg.swAutoComplete !== undefined) state.autoComplete = cfg.swAutoComplete;
    if (cfg.swTabAccept !== undefined) state.tabAccept = cfg.swTabAccept;
    if (cfg.swShowFab !== undefined) state.showFab = cfg.swShowFab;
  });
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== "local") return;
    if (changes.swAutoComplete) state.autoComplete = changes.swAutoComplete.newValue;
    if (changes.swTabAccept) state.tabAccept = changes.swTabAccept.newValue;
    if (changes.swShowFab) {
      state.showFab = changes.swShowFab.newValue;
      if (!state.showFab) hideFab();
    }
  });

  // Shadow-DOM hosts for inline suggestions and floating button/panel.
  const host = document.createElement("div");
  host.id = "smartwrite-extension-root";
  host.style.all = "initial";
  host.style.position = "fixed";
  host.style.left = "0";
  host.style.top = "0";
  host.style.zIndex = "2147483647";
  const shadow = host.attachShadow({ mode: "open" });

  const style = document.createElement("style");
  style.textContent = `
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif; }
    .sw-panel-card, .sw-drop {
      background: #151925; color: #eef1f8; border: 1px solid #2e3750; border-radius: 12px;
      box-shadow: 0 14px 40px rgba(0,0,0,0.42); font-size: 13px; line-height: 1.4;
    }
    .sw-drop { position: fixed; z-index: 2147483647; padding: 8px; min-width: 210px; max-width: 340px; display: none; }
    .sw-drop.visible { display: block; }
    .sw-sec-label { font-size: 10.5px; color: #8d97b0; text-transform: uppercase; letter-spacing: .5px; padding: 4px 5px 5px; display: flex; justify-content: space-between; }
    .sw-chips { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 4px; }
    .sw-chip {
      background: #1f2638; border: 1px solid #2f3954; color: #eef1f8; border-radius: 7px;
      padding: 4px 8px; font-size: 12.5px; cursor: pointer; display: inline-flex; align-items: center; gap: 6px;
    }
    .sw-chip:hover, .sw-chip.sel { border-color: #7c6cff; background: rgba(124,108,255,0.22); }
    .sw-chip.spell { border-color: rgba(52,211,153,.5); background: rgba(52,211,153,.14); color: #6ee7b7; font-weight: 600; }
    .sw-chip small { font-size: 10.5px; color: #8d97b0; }
    .sw-key { font-size: 9.5px; background: rgba(255,255,255,.08); padding: 1px 4px; border-radius: 4px; color: #b9c1d9; }

    .sw-fab {
      position: fixed; z-index: 2147483646; display: none; cursor: pointer;
      background: #7c6cff; color: white; border: none; border-radius: 999px;
      padding: 4px 9px; font-size: 11.5px; font-weight: 600; box-shadow: 0 3px 12px rgba(124,108,255,.4);
      opacity: 0.88;
    }
    .sw-fab:hover { opacity: 1; }

    .sw-panel-card { position: fixed; z-index: 2147483647; width: 430px; max-width: calc(100vw - 20px); max-height: calc(100vh - 24px); display: none; flex-direction: column; overflow: hidden; }
    .sw-panel-card.open { display: flex; }
    .sw-head { display: flex; align-items: center; justify-content: space-between; padding: 11px 14px; border-bottom: 1px solid #252c40; background: #181d2b; }
    .sw-title { font-weight: 700; font-size: 13.5px; display: flex; align-items: center; gap: 7px; }
    .sw-close { background: transparent; border: none; color: #8d97b0; cursor: pointer; font-size: 18px; padding: 0 4px; }
    .sw-body { padding: 12px 14px; overflow-y: auto; }
    .sw-modes { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 10px; }
    .sw-mode { background: #1f2638; color: #eef1f8; border: 1px solid #2e3750; border-radius: 8px; padding: 7px 4px; font-size: 11.5px; font-weight: 600; cursor: pointer; text-align: center; }
    .sw-mode:hover { border-color: #7c6cff; }
    .sw-mode.active { background: rgba(124,108,255,.22); border-color: #7c6cff; color: #d3ccff; }
    .sw-mode:disabled { opacity: .5; cursor: wait; }
    .sw-src { background: #0f131d; border: 1px solid #2a3247; border-radius: 8px; padding: 8px 10px; font-size: 12.5px; color: #c6cde2; max-height: 76px; overflow-y: auto; margin-bottom: 8px; white-space: pre-wrap; }
    .sw-diff { background: #0f131d; border: 1px solid #2e3750; border-radius: 8px; padding: 10px; font-size: 13.5px; line-height: 1.55; min-height: 48px; white-space: pre-wrap; margin-top: 8px; }
    del.sw-del { background: rgba(248,113,113,.2); color: #fca5a5; text-decoration: line-through; border-radius: 3px; margin: 0 3px; padding: 0 2px; }
    ins.sw-ins { background: rgba(52,211,153,.18); color: #6ee7b7; text-decoration: none; border-radius: 3px; margin: 0 3px; padding: 0 2px; }
    .sw-ok { background: rgba(52,211,153,.12); border: 1px solid rgba(52,211,153,.3); color: #6ee7b7; border-radius: 8px; padding: 8px 10px; margin-top: 8px; font-size: 12.5px; }
    .sw-err { background: rgba(248,113,113,.12); border: 1px solid rgba(248,113,113,.3); color: #fca5a5; border-radius: 8px; padding: 8px 10px; margin-top: 8px; font-size: 12px; line-height: 1.5; }
    .sw-fixes { margin-top: 8px; display: grid; gap: 5px; max-height: 160px; overflow-y: auto; }
    .sw-fix { display: flex; align-items: center; gap: 7px; background: #1b2132; padding: 6px 8px; border-radius: 7px; font-size: 12px; }
    .sw-old { color: #fca5a5; text-decoration: line-through; }
    .sw-new { color: #6ee7b7; font-weight: 600; }
    .sw-actions { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 11px; }
    .sw-btn { background: #7c6cff; color: white; border: none; border-radius: 8px; padding: 7px 12px; font-size: 12px; font-weight: 600; cursor: pointer; }
    .sw-btn:hover { filter: brightness(1.1); }
    .sw-btn.sec { background: #232b3f; color: #eef1f8; border: 1px solid #2e3750; }
    .sw-meta { font-size: 11px; color: #8d97b0; margin-top: 7px; display: flex; justify-content: space-between; }
    .sw-code { background: rgba(255,255,255,.08); padding: 2px 5px; border-radius: 4px; font-family: monospace; font-size: 11px; display: inline-block; margin-top: 4px; user-select: all; }
  `;
  shadow.appendChild(style);

  const dropEl = document.createElement("div");
  dropEl.className = "sw-drop";
  shadow.appendChild(dropEl);

  const fabEl = document.createElement("button");
  fabEl.className = "sw-fab";
  fabEl.textContent = "✨ SmartWrite";
  fabEl.title = "Open grammar & rewrite options (Alt+S)";
  shadow.appendChild(fabEl);

  const panelEl = document.createElement("div");
  panelEl.className = "sw-panel-card";
  shadow.appendChild(panelEl);

  function mountShadowHost() {
    if (!host.isConnected) {
      (document.body || document.documentElement).appendChild(host);
    }
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountShadowHost, { once: true });
  } else {
    mountShadowHost();
  }

  // ---------------- API via background service worker ----------------
  function api(path, body) {
    return new Promise((resolve) => {
      chrome.runtime.sendMessage({ type: "SW_API", path, body }, (resp) => {
        if (chrome.runtime.lastError) {
          resolve({ ok: false, status: 0, error: chrome.runtime.lastError.message });
          return;
        }
        resolve(resp || { ok: false, error: "No response from background worker" });
      });
    });
  }

  // ---------------- Element helpers (textarea/input + contenteditable) ----------------
  function isEditableEl(el) {
    if (!el || !(el instanceof HTMLElement)) return false;
    if (el.tagName === "TEXTAREA") return !el.readOnly && !el.disabled;
    if (el.tagName === "INPUT") {
      const t = (el.getAttribute("type") || "text").toLowerCase();
      return ["text", "search", "url", "email"].includes(t) && !el.readOnly && !el.disabled;
    }
    return el.isContentEditable;
  }

  function getFullText(el) {
    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") return el.value;
    return el.innerText || el.textContent || "";
  }

  function getSelectionBounds(el) {
    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") {
      return { start: el.selectionStart || 0, end: el.selectionEnd || 0 };
    }
    const sel = window.getSelection();
    if (!sel || sel.rangeCount === 0) return { start: 0, end: 0 };
    const r = sel.getRangeAt(0);
    if (!el.contains(r.commonAncestorContainer)) return { start: 0, end: 0 };
    const pre = r.cloneRange();
    pre.selectNodeContents(el);
    pre.setEnd(r.startContainer, r.startOffset);
    const start = pre.toString().length;
    return { start, end: start + r.toString().length };
  }

  // Replace text in input/textarea using native setter (React/Vue/Angular safe!).
  function setNativeValue(el, value, selStart, selEnd) {
    const proto = el.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const desc = Object.getOwnPropertyDescriptor(proto, "value");
    if (desc && desc.set) desc.set.call(el, value);
    else el.value = value;
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
    if (selStart !== undefined && selEnd !== undefined) {
      try { el.setSelectionRange(selStart, selEnd); } catch (_) {}
    }
  }

  function applyInlineCompletion(insertStr, replaceStart, replaceEnd, isNextWord, charsBeforeCursorToDelete = 0) {
    const el = state.activeEl;
    if (!el) return;
    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") {
      const full = el.value;
      const s = Math.max(0, Math.min(replaceStart, full.length));
      const e = Math.max(s, Math.min(replaceEnd, full.length));
      const newVal = full.slice(0, s) + insertStr + full.slice(e);
      const caret = s + insertStr.length;
      setNativeValue(el, newVal, caret, caret);
    } else {
      // Contenteditable: use DOM Range relative to caret so multi-node text stays intact.
      const sel = window.getSelection();
      if (sel && sel.rangeCount) {
        const r = sel.getRangeAt(0).cloneRange();
        r.collapse(false);
        const numDel = charsBeforeCursorToDelete || 0;
        if (numDel > 0 && r.startContainer.nodeType === Node.TEXT_NODE && r.startOffset >= numDel) {
          r.setStart(r.startContainer, r.startOffset - numDel);
        }
        r.deleteContents();
        const tn = document.createTextNode(insertStr);
        r.insertNode(tn);
        const after = document.createRange();
        after.setStartAfter(tn);
        after.collapse(true);
        sel.removeAllRanges();
        sel.addRange(after);
        el.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "insertText", data: insertStr }));
      }
    }
    hideDrop();
    fetchCompletionsSoon(20);
  }

  // Compute caret (x, y, lineHeight) relative to viewport for textarea/input.
  const mirror = document.createElement("div");
  mirror.style.position = "fixed";
  mirror.style.visibility = "hidden";
  mirror.style.pointerEvents = "none";
  mirror.style.whiteSpace = "pre-wrap";
  mirror.style.wordWrap = "break-word";
  mirror.style.zIndex = "-1";
  document.documentElement.appendChild(mirror);

  function getCaretCoords(el, pos) {
    if (el.tagName !== "TEXTAREA" && el.tagName !== "INPUT") {
      const sel = window.getSelection();
      if (sel && sel.rangeCount) {
        const r = sel.getRangeAt(0).cloneRange();
        r.collapse(true);
        const rects = r.getClientRects();
        if (rects.length) {
          return { x: rects[0].left, y: rects[0].bottom, lh: rects[0].height || 18 };
        }
        const b = el.getBoundingClientRect();
        return { x: b.left + 10, y: b.bottom, lh: 18 };
      }
      const b = el.getBoundingClientRect();
      return { x: b.left + 10, y: b.bottom, lh: 18 };
    }
    const cs = getComputedStyle(el);
    const props = ["fontFamily", "fontSize", "fontWeight", "lineHeight", "letterSpacing", "paddingTop", "paddingRight", "paddingBottom", "paddingLeft", "borderTopWidth", "borderRightWidth", "borderBottomWidth", "borderLeftWidth", "textTransform", "textIndent"];
    mirror.style.width = el.clientWidth + "px";
    mirror.style.boxSizing = "border-box";
    for (const p of props) mirror.style[p] = cs[p];
    if (el.tagName === "INPUT") mirror.style.whiteSpace = "pre";
    mirror.textContent = el.value.slice(0, pos);
    const marker = document.createElement("span");
    marker.textContent = "\u200b";
    mirror.appendChild(marker);
    if (!mirror.isConnected) document.documentElement.appendChild(mirror);
    const b = el.getBoundingClientRect();
    const lh = parseFloat(cs.lineHeight) || parseFloat(cs.fontSize) * 1.4 || 20;
    return {
      x: b.left + marker.offsetLeft - el.scrollLeft,
      y: b.top + marker.offsetTop - el.scrollTop + lh,
      lh,
    };
  }

  // ---------------- Inline suggestions ----------------
  function hideDrop() {
    state.compVisible = false;
    state.compData = null;
    dropEl.classList.remove("visible");
  }

  function buildFlatSuggestions(d) {
    // Flatten dropdown items in the exact order they are rendered so ArrowUp/Down works.
    const items = [];
    if (d.spelling && d.spelling.length) items.push(...d.spelling.slice(0, 3));
    if (d.word_completions && d.word_completions.length) {
      const take = d.spelling && d.spelling.length ? 3 : 5;
      items.push(...d.word_completions.slice(0, take));
    }
    if (d.next_words && d.next_words.length) {
      const room = Math.max(0, 7 - items.length);
      items.push(...d.next_words.slice(0, room));
    }
    return items;
  }

  function renderDrop(d) {
    const el = state.activeEl;
    if (!el || !isEditableEl(el)) return hideDrop();

    const flat = buildFlatSuggestions(d);
    if (!flat.length) return hideDrop();

    state.compFlat = flat;
    state.compSelected = Math.min(state.compSelected, flat.length - 1);

    const coords = getCaretCoords(el, getSelectionBounds(el).end);
    const vw = window.innerWidth, vh = window.innerHeight;

    let html = `<div style="display:flex;justify-content:space-between;font-size:10.5px;color:#8d97b0;padding:0 4px 4px"><span>✦ SmartWrite</span><span><b>Tab</b> accept · <b>Esc</b> close</span></div>`;

    // Track item index for click handlers.
    let idx = 0;
    const chipHtml = (s, extraCls) => {
      const i = idx++;
      const selCls = i === state.compSelected ? " sel" : "";
      const prob = s.prob !== undefined ? `<small>${Math.round(s.prob * 100)}%</small>` : "";
      const keyHint = i === 0 ? `<span class="sw-key">Tab</span>` : "";
      const label = s.kind === "next_word" ? `→ ${s.word}` : s.word;
      return `<button class="sw-chip ${extraCls || ""}${selCls}" data-idx="${i}">${keyHint}${label}${prob}</button>`;
    };

    if (d.spelling && d.spelling.length) {
      html += `<div class="sw-sec-label"><span>✔ Fix spelling of "${escapeHtml(d.current_word)}"</span></div><div class="sw-chips">`;
      html += d.spelling.slice(0, 3).map(s => chipHtml(s, "spell")).join("");
      html += `</div>`;
    }
    if (d.word_completions && d.word_completions.length) {
      const take = d.spelling && d.spelling.length ? 3 : 5;
      html += `<div class="sw-sec-label"><span>✍ Complete "${escapeHtml(d.current_word)}"</span></div><div class="sw-chips">`;
      html += d.word_completions.slice(0, take).map(s => chipHtml(s)).join("");
      html += `</div>`;
    }
    if (d.next_words && d.next_words.length) {
      const room = Math.max(0, 7 - idx);
      if (room > 0) {
        html += `<div class="sw-sec-label"><span>→ Next word</span></div><div class="sw-chips">`;
        html += d.next_words.slice(0, room).map(s => chipHtml(s)).join("");
        html += `</div>`;
      }
    }

    dropEl.innerHTML = html;
    dropEl.classList.add("visible");
    state.compVisible = true;

    // Position dropdown near caret (flip above if near bottom of viewport).
    const dw = Math.min(340, Math.max(240, dropEl.offsetWidth || 280));
    const dh = dropEl.offsetHeight || 120;
    let x = Math.min(Math.max(8, coords.x), vw - dw - 8);
    let y = coords.y + 6;
    if (y + dh > vh - 8) y = Math.max(8, coords.y - dh - coords.lh - 2);
    dropEl.style.left = x + "px";
    dropEl.style.top = y + "px";

    dropEl.querySelectorAll(".sw-chip").forEach(btn => {
      btn.addEventListener("mousedown", (ev) => {
        ev.preventDefault(); // keep focus in textarea
        const i = parseInt(btn.getAttribute("data-idx"), 10);
        acceptItem(i);
      });
      btn.addEventListener("mouseenter", () => {
        state.compSelected = parseInt(btn.getAttribute("data-idx"), 10);
        dropEl.querySelectorAll(".sw-chip").forEach(b => b.classList.remove("sel"));
        btn.classList.add("sel");
      });
    });
  }

  function acceptItem(i) {
    const d = state.compData;
    const flat = state.compFlat || [];
    if (!d || !flat[i]) return;
    const item = flat[i];
    if (item.kind === "next_word") {
      const b = getSelectionBounds(state.activeEl);
      applyInlineCompletion(item.insert, b.end, b.end, true, 0);
    } else {
      const charsToDelete = Math.max(0, (d.replace_end - d.replace_start) || 0);
      applyInlineCompletion(item.insert, d.replace_start, d.replace_end, false, charsToDelete);
    }
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  let debounceTimer = null;
  function fetchCompletionsSoon(delay = 110) {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(fetchCompletionsNow, delay);
  }

  async function fetchCompletionsNow() {
    const el = state.activeEl;
    if (!state.autoComplete || !el || !isEditableEl(el)) return hideDrop();

    let text, cursor;
    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") {
      text = el.value;
      const b = getSelectionBounds(el);
      if (b.start !== b.end) return hideDrop(); // Don't pop up over a selection.
      cursor = b.end;
    } else {
      const sel = window.getSelection();
      if (!sel || sel.rangeCount === 0 || !sel.isCollapsed) return hideDrop();
      const r0 = sel.getRangeAt(0);
      if (!el.contains(r0.commonAncestorContainer)) return hideDrop();
      // Build textBeforeCursor directly from DOM range so cursor === text.length always.
      const pre = document.createRange();
      pre.selectNodeContents(el);
      pre.setEnd(r0.startContainer, r0.startOffset);
      text = pre.toString();
      cursor = text.length;
    }
    if (!text.trim()) return hideDrop();

    const seq = ++state.compSeq;

    const resp = await api("/api/complete", { text, cursor, top_k: 5 });
    if (seq !== state.compSeq) return;
    if (!resp || !resp.ok) return hideDrop();

    state.compData = resp.data;
    state.compSelected = 0;
    renderDrop(resp.data);
  }

  // ---------------- Floating button + rewrite panel ----------------
  function updateFab() {
    if (!state.showFab || !state.activeEl || !isEditableEl(state.activeEl) || state.panelOpen) {
      hideFab();
      return;
    }
    const r = state.activeEl.getBoundingClientRect();
    if (r.width < 60 || r.height < 24 || r.bottom < 0 || r.top > window.innerHeight) return hideFab();
    fabEl.style.display = "block";
    fabEl.style.left = Math.max(8, Math.min(window.innerWidth - 110, r.right - 106)) + "px";
    fabEl.style.top = Math.max(8, Math.min(window.innerHeight - 30, r.bottom - 28)) + "px";
  }

  function hideFab() {
    fabEl.style.display = "none";
  }

  fabEl.addEventListener("mousedown", (ev) => {
    ev.preventDefault(); // Don't steal focus from the text box before opening.
  });
  fabEl.addEventListener("click", (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    openPanel(false);
  });

  async function ensureModes() {
    if (state.modes.length) return;
    const r = await api("/api/status");
    if (r.ok && r.data.rewriter && r.data.rewriter.modes) {
      state.modes = r.data.rewriter.modes;
    }
  }

  async function openPanel(fromKeyboard = false) {
    const el = state.activeEl || document.activeElement;
    if (el && isEditableEl(el)) state.activeEl = el;
    if (!state.activeEl) {
      // Fallback: find first big textarea on page.
      const ta = document.querySelector("textarea") || document.querySelector('[contenteditable="true"]');
      if (ta && isEditableEl(ta)) {
        state.activeEl = ta;
      } else {
        return;
      }
    }
    hideDrop();
    hideFab();
    mountShadowHost();
    state.panelOpen = true;
    await ensureModes();

    const selInfo = getPanelSelectionInfo(state.activeEl);
    renderPanelShell(selInfo);
    positionPanel();
    if (selInfo.text.trim()) {
      runMode("grammar");
    }
  }

  function getPanelSelectionInfo(el) {
    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") {
      const s = el.selectionStart || 0, e = el.selectionEnd || 0;
      if (e > s && el.value.slice(s, e).trim()) {
        return { text: el.value.slice(s, e), start: s, end: e, label: "selected text" };
      }
      return { text: el.value, start: 0, end: el.value.length, label: "whole text box" };
    }
    // contenteditable: use selection if non-collapsed inside element.
    const sel = window.getSelection();
    if (sel && !sel.isCollapsed && sel.rangeCount) {
      const r = sel.getRangeAt(0);
      if (el.contains(r.commonAncestorContainer) && r.toString().trim()) {
        state._ceSavedRange = r.cloneRange();
        return { text: r.toString(), start: 0, end: 0, label: "selected text" };
      }
    }
    return { text: getFullText(el), start: 0, end: 0, label: "whole text box", fullCE: true };
  }

  function positionPanel() {
    const el = state.activeEl;
    const r = el.getBoundingClientRect();
    const pw = 430;
    let x = Math.min(Math.max(10, r.left), window.innerWidth - pw - 12);
    let y = r.bottom + 10;
    if (y + 340 > window.innerHeight) {
      y = Math.max(10, r.top - Math.min(380, window.innerHeight - 20));
    }
    panelEl.style.left = x + "px";
    panelEl.style.top = y + "px";
  }

  function closePanel() {
    state.panelOpen = false;
    panelEl.classList.remove("open");
    updateFab();
  }

  function renderPanelShell(selInfo) {
    panelEl.classList.add("open");
    const modesHtml = state.modes.map(m =>
      `<button class="sw-mode" data-mode="${m.id}" title="${escapeHtml(m.desc)}">${m.emoji} ${escapeHtml(m.label)}</button>`
    ).join("");

    panelEl.innerHTML = `
      <div class="sw-head">
        <div class="sw-title">✨ SmartWrite <span style="font-weight:400;font-size:11px;color:#8d97b0">(${escapeHtml(selInfo.label)})</span></div>
        <button class="sw-close" id="swCloseBtn" title="Close">×</button>
      </div>
      <div class="sw-body">
        <div class="sw-src" id="swSrcText">${escapeHtml(selInfo.text || "(empty text box)")}</div>
        <div class="sw-modes" id="swModeBtns">${modesHtml || '<div style="color:#8d97b0;font-size:12px">Loading modes…</div>'}</div>
        <div id="swResultArea"></div>
      </div>
    `;

    panelEl.querySelector("#swCloseBtn").addEventListener("click", closePanel);
    panelEl.querySelectorAll(".sw-mode").forEach(b => {
      b.addEventListener("click", () => runMode(b.getAttribute("data-mode")));
    });

    const area = panelEl.querySelector("#swResultArea");
    if (!selInfo.text.trim()) {
      area.innerHTML = `<div style="color:#8d97b0;font-size:12.5px;padding:8px 0">Type or paste some text into the text box first, then click a mode above. Or select a phrase inside it to rewrite just that phrase.</div>`;
    }
  }

  async function runMode(mode) {
    if (!state.activeEl) return;
    const selInfo = getPanelSelectionInfo(state.activeEl);
    state.panelSel = selInfo;

    panelEl.querySelectorAll(".sw-mode").forEach(b => {
      b.classList.toggle("active", b.getAttribute("data-mode") === mode);
      b.disabled = true;
    });
    const area = panelEl.querySelector("#swResultArea");
    area.innerHTML = `<div style="color:#8d97b0;font-size:12.5px;padding:10px 0">✍ Rewriting in <b>${escapeHtml(mode)}</b> mode on your GPU…</div>`;

    const r = await api("/api/rewrite", { text: selInfo.text, mode, num_beams: 2 });

    panelEl.querySelectorAll(".sw-mode").forEach(b => b.disabled = false);
    if (!r || !r.ok) {
      const msg = (r && r.data && r.data.message) ? r.data.message : (r && r.error) || "Could not reach local SmartWrite server.";
      area.innerHTML = `<div class="sw-err">${escapeHtml(msg)}<br><br>If the server isn't running, start it with:<span class="sw-code">cd ~/Desktop/SmartWrite && .venv/bin/python server/app.py</span><br><br><button class="sw-btn sec" id="swRetry">Retry</button></div>`;
      area.querySelector("#swRetry").addEventListener("click", () => runMode(mode));
      return;
    }

    const d = r.data;
    state.lastRewrite = d;
    let html = `<div class="sw-meta"><span><b>${escapeHtml(d.mode_label)}</b> — ${d.changed_count} change(s)</span><span>${d.latency_ms} ms</span></div>`;
    html += `<div class="sw-diff">${d.html_diff || escapeHtml(d.result)}</div>`;

    if (!d.changed_count) {
      html += `<div class="sw-ok">✓ Looks good! No changes needed for this mode.</div>`;
    } else {
      html += `<div class="sw-fixes">`;
      d.edits.forEach((ed, i) => {
        const o = escapeHtml(ed.original.trim() || "(empty)");
        const n = escapeHtml(ed.replacement.trim() || "(remove)");
        html += `<label class="sw-fix"><input type="checkbox" checked data-fi="${i}"><span><span class="sw-old">${o}</span> → <span class="sw-new">${n}</span></span></label>`;
      });
      html += `</div>`;
      html += `<div class="sw-actions">
        <button class="sw-btn" id="swApplyAll">Use full rewrite</button>
        <button class="sw-btn sec" id="swApplySel">Apply checked fixes</button>
        <button class="sw-btn sec" id="swCopy">Copy</button>
      </div>`;
    }
    html += `<div class="sw-meta"><span>100% local &amp; private — runs on your GPU</span></div>`;
    area.innerHTML = html;

    area.querySelector("#swApplyAll")?.addEventListener("click", () => writeBackToPage(d.result, selInfo));
    area.querySelector("#swCopy")?.addEventListener("click", () => {
      navigator.clipboard.writeText(d.result);
      const btn = area.querySelector("#swCopy");
      btn.textContent = "Copied ✓";
      setTimeout(() => { btn.textContent = "Copy"; }, 1200);
    });
    area.querySelector("#swApplySel")?.addEventListener("click", () => {
      const boxes = Array.from(area.querySelectorAll("#swResultArea input[data-fi], .sw-fix input[data-fi]"));
      const checkedIdx = boxes.filter(b => b.checked).map(b => parseInt(b.getAttribute("data-fi"), 10));
      if (checkedIdx.length === d.edits.length) {
        writeBackToPage(d.result, selInfo);
        return;
      }
      let t = selInfo.text;
      const chosen = checkedIdx.map(i => d.edits[i]).sort((a, b) => b.start - a.start);
      for (const ed of chosen) {
        if (ed.start >= 0 && ed.end <= t.length && ed.start <= ed.end) {
          t = t.slice(0, ed.start) + ed.replacement + t.slice(ed.end);
        }
      }
      t = t.replace(/ {2,}/g, " ").replace(/ +([,.!?;:])/g, "$1").trim();
      writeBackToPage(t, selInfo);
    });
  }

  function writeBackToPage(newText, selInfo) {
    const el = state.activeEl;
    if (!el) return;
    el.focus();
    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") {
      const s = selInfo.start || 0, e = selInfo.end !== undefined ? selInfo.end : el.value.length;
      const full = el.value;
      const updated = full.slice(0, s) + newText + full.slice(e);
      const caret = s + newText.length;
      setNativeValue(el, updated, caret, caret);
    } else {
      const sel = window.getSelection();
      if (state._ceSavedRange && selInfo.label === "selected text" && state._ceSavedRange.commonAncestorContainer.isConnected) {
        const r = state._ceSavedRange;
        r.deleteContents();
        r.insertNode(document.createTextNode(newText));
        sel.removeAllRanges();
        sel.addRange(r);
        state._ceSavedRange = null;
      } else {
        el.innerText = newText;
      }
      el.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "insertText", data: newText }));
    }
    closePanel();
    updateFab();
  }

  // ---------------- Global event listeners ----------------
  document.addEventListener("focusin", (e) => {
    const el = e.target;
    if (isEditableEl(el)) {
      state.activeEl = el;
      setTimeout(updateFab, 40);
    } else {
      setTimeout(() => {
        if (document.activeElement !== el && !isEditableEl(document.activeElement)) {
          hideDrop();
          if (state.activeEl && !isEditableEl(state.activeEl)) state.activeEl = null;
          updateFab();
        }
      }, 120);
    }
  }, true);

  document.addEventListener("input", (e) => {
    const el = e.target;
    if (isEditableEl(el)) {
      state.activeEl = el;
      fetchCompletionsSoon(110);
    }
  }, true);

  document.addEventListener("keydown", (e) => {
    const el = e.target;
    if (state.panelOpen && e.key === "Escape") {
      closePanel();
      return;
    }
    if (!isEditableEl(el) || el !== state.activeEl) return;

    if (state.compVisible && state.compFlat && state.compFlat.length) {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        hideDrop();
        return;
      }
      if (e.key === "Tab" && state.tabAccept) {
        e.preventDefault();
        e.stopPropagation();
        acceptItem(state.compSelected || 0);
        return;
      }
      if (e.key === "ArrowDown" && !e.shiftKey) {
        e.preventDefault();
        state.compSelected = (state.compSelected + 1) % state.compFlat.length;
        if (state.compData) renderDrop(state.compData);
        return;
      }
      if (e.key === "ArrowUp" && !e.shiftKey) {
        e.preventDefault();
        state.compSelected = (state.compSelected - 1 + state.compFlat.length) % state.compFlat.length;
        if (state.compData) renderDrop(state.compData);
        return;
      }
      if (e.altKey && ["1", "2", "3", "4", "5"].includes(e.key)) {
        const idx = parseInt(e.key, 10) - 1;
        if (state.compFlat[idx]) {
          e.preventDefault();
          acceptItem(idx);
          return;
        }
      }
    }
  }, true);

  document.addEventListener("mousedown", (e) => {
    // Close panel when clicking outside both panel and active textbox.
    if (state.panelOpen) {
      const path = e.composedPath ? e.composedPath() : [];
      if (path.includes(panelEl) || path.includes(fabEl) || e.target === state.activeEl || (state.activeEl && state.activeEl.contains && state.activeEl.contains(e.target))) {
        return;
      }
      closePanel();
    }
    if (state.compVisible) {
      const path = e.composedPath ? e.composedPath() : [];
      if (!path.includes(dropEl) && e.target !== state.activeEl) hideDrop();
    }
  }, true);

  window.addEventListener("scroll", () => {
    hideDrop();
    if (state.panelOpen) positionPanel();
    else updateFab();
  }, true);
  window.addEventListener("resize", () => {
    hideDrop();
    if (state.panelOpen) positionPanel();
    else updateFab();
  });

  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (msg && msg.type === "SW_OPEN_PANEL") {
      openPanel(true);
      sendResponse({ ok: true });
    }
    return false;
  });
})();
