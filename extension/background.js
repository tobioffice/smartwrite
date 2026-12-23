// SmartWrite background service worker.
// Routes requests to the local Python server from the extension origin with host_permissions,
// which avoids page CSP, CORS and Private Network Access restrictions.

const DEFAULT_BASE_URL = "http://127.0.0.1:8756";

async function getBaseUrl() {
  const cfg = await chrome.storage.local.get(["swServerUrl"]);
  return (cfg.swServerUrl || DEFAULT_BASE_URL).replace(/\/+$/, "");
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || msg.type !== "SW_API") return false;

  (async () => {
    try {
      const base = await getBaseUrl();
      const url = base + msg.path;
      const opts = {
        method: msg.body !== undefined ? "POST" : "GET",
        headers: { "Content-Type": "application/json" },
        cache: "no-store",
      };
      if (msg.body !== undefined) opts.body = JSON.stringify(msg.body);

      const ctrl = new AbortController();
      const timeoutMs = msg.path === "/api/complete" ? 5000 : 60000;
      const timer = setTimeout(() => ctrl.abort(), timeoutMs);
      opts.signal = ctrl.signal;

      const resp = await fetch(url, opts);
      clearTimeout(timer);
      let data = null;
      try { data = await resp.json(); } catch (_) { data = { raw: await resp.text() }; }
      sendResponse({ ok: resp.ok, status: resp.status, data });
    } catch (e) {
      sendResponse({ ok: false, status: 0, error: String(e && e.message ? e.message : e) });
    }
  })();

  return true; // Keep message channel open for async sendResponse.
});

chrome.commands.onCommand.addListener(async (command) => {
  if (command === "open-smartwrite") {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (tab && tab.id) {
      try {
        await chrome.tabs.sendMessage(tab.id, { type: "SW_OPEN_PANEL" });
      } catch (_) {
        // Page might not allow content scripts (chrome:// pages, web store, etc.).
      }
    }
  }
});
