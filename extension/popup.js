const DEFAULT_URL = "http://127.0.0.1:8756";

function checkServer(baseUrl) {
  const box = document.getElementById("statusBox");
  const play = document.getElementById("playLink");
  play.href = baseUrl + "/";

  chrome.runtime.sendMessage({ type: "SW_API", path: "/api/status" }, (resp) => {
    if (!resp || !resp.ok) {
      box.className = "status err";
      box.innerHTML = `<b>Local server not reachable</b><br>Start it in a terminal:<br><code>cd ~/Desktop/SmartWrite</code><br><code>.venv/bin/python server/app.py</code>`;
      return;
    }
    const s = resp.data;
    box.className = "status ok";
    const rw = s.rewriter.ready
      ? `✅ Grammar &amp; rewriter ready (${s.rewriter.param_count.toLocaleString()} params)`
      : `⏳ Grammar rewriter still training… (word completion works now)`;
    box.innerHTML = `<b>● Connected to local GPU server</b><br>GPU: ${s.gpu}<br>✅ Word completion &amp; spell check ready<br>${rw}`;
  });
}

chrome.storage.local.get(["swAutoComplete", "swTabAccept", "swShowFab", "swServerUrl"], (cfg) => {
  document.getElementById("chkAuto").checked = cfg.swAutoComplete !== undefined ? cfg.swAutoComplete : true;
  document.getElementById("chkTab").checked = cfg.swTabAccept !== undefined ? cfg.swTabAccept : true;
  document.getElementById("chkFab").checked = cfg.swShowFab !== undefined ? cfg.swShowFab : true;
  document.getElementById("serverUrl").value = cfg.swServerUrl || DEFAULT_URL;
  checkServer(cfg.swServerUrl || DEFAULT_URL);
});

document.getElementById("chkAuto").addEventListener("change", (e) => {
  chrome.storage.local.set({ swAutoComplete: e.target.checked });
});
document.getElementById("chkTab").addEventListener("change", (e) => {
  chrome.storage.local.set({ swTabAccept: e.target.checked });
});
document.getElementById("chkFab").addEventListener("change", (e) => {
  chrome.storage.local.set({ swShowFab: e.target.checked });
});
document.getElementById("saveBtn").addEventListener("click", (e) => {
  const url = document.getElementById("serverUrl").value.trim().replace(/\/+$/, "") || DEFAULT_URL;
  chrome.storage.local.set({ swServerUrl: url }, () => {
    e.target.textContent = "Saved ✓";
    checkServer(url);
    setTimeout(() => { e.target.textContent = "Save server URL"; }, 1200);
  });
});
