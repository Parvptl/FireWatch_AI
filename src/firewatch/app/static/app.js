"use strict";
// FireWatch dashboard. Every value shown comes from the backend API (src/firewatch/app/server.py);
// nothing is hard-coded. Stream URLs are never stored, logged or displayed with credentials.
(() => {
  const $ = (id) => document.getElementById(id);
  const ACTIVE = new Set(["queued", "running"]);
  const PROBLEM = new Set(["failed", "cancelled", "interrupted"]);
  const POLL_MS = 2000;
  const POLL_HIDDEN_MS = 10000;
  const JOB_LIMIT = 200;       // server maximum is 500
  const ALERT_LIMIT = 1000;    // server maximum is 1000
  const ALERT_EVERY = 3;       // refresh the alert history every 3rd poll
  const DET_PAGE = 50;
  const DET_KEEP = 500;        // positive-frame rows kept in the page; older ones via "Load older"

  const state = {
    token: loadToken(),
    health: null,
    config: null,
    connection: "connecting",  // connecting | online | offline | auth
    lastContact: null,
    jobs: [], jobsLoaded: false, jobsError: null,
    alerts: [], alertsLoaded: false, alertsError: null,
    videos: [], videosLoaded: false, videosError: null, inputDir: "",
    selectedVideo: null, file: null, uploading: false,
    route: { view: "overview", id: null },
    detail: { id: null, job: null, events: [], dets: [], detTotal: 0, detStatus: null, mediaKey: null, loading: false, error: null },
    jobFilter: "all",
    alertFilter: { cls: "all", source: "", minConf: 0, sort: "newest" },
    authFailed: false,        // a protected call returned 401
    tokenDismissed: false,    // user closed the token dialog; do not re-open it on every poll
    userBanner: "", modelBanner: "",
    knownAlertIds: null,      // ids seen so far (for "new alert" toasts)
    jobStatus: new Map(),     // id -> last seen status (for completion toasts)
    tickCount: 0,
    ticking: false,
    timer: null,
  };

  // ------------------------------------------------------------------ helpers
  function loadToken() { try { return localStorage.getItem("firewatch_token") || ""; } catch (e) { return ""; } }
  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  // Remove credentials and query strings from anything that looks like a URL (defence in depth:
  // the server already labels streams by scheme, host and path only).
  function maskSecrets(s) {
    return String(s ?? "")
      .replace(/([a-z][a-z0-9+.-]*:\/\/)[^\s/@]+@/gi, "$1\u2022\u2022\u2022@")
      .replace(/([a-z][a-z0-9+.-]*:\/\/[^\s?#]*)\?[^\s#]*/gi, "$1?\u2022\u2022\u2022");
  }
  function fmtClock(s) {
    if (s === null || s === undefined || Number.isNaN(Number(s))) return "\u2013";
    s = Math.max(0, Number(s));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
    const ss = sec.toFixed(1).padStart(4, "0");
    return h ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
  }
  function fmtSpan(s) {
    if (s === null || s === undefined) return "\u2013";
    if (s < 60) return `${Number(s).toFixed(1)} s`;
    if (s < 3600) return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
    const hh = Math.floor(s / 3600), mm = Math.round((s % 3600) / 60);
    return mm ? `${hh} h ${mm} min` : `${hh} h`;
  }
  function fmtDate(iso) { return iso ? new Date(iso).toLocaleString() : "\u2013"; }
  function fmtRel(iso) {
    if (!iso) return "";
    const d = (Date.now() - new Date(iso).getTime()) / 1000;
    if (d < 45) return "just now";
    if (d < 3600) return `${Math.round(d / 60)} min ago`;
    if (d < 86400) return `${Math.round(d / 3600)} h ago`;
    return `${Math.round(d / 86400)} d ago`;
  }
  function fmtBytes(n) {
    if (n === null || n === undefined) return "\u2013";
    if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`;
    if (n >= 1e6) return `${(n / 1e6).toFixed(1)} MB`;
    return `${Math.max(1, Math.round(n / 1e3))} kB`;
  }
  function plural(n, word) { return `${n} ${word}${n === 1 ? "" : "s"}`; }
  function fmtConf(c) { return c === null || c === undefined ? "\u2013" : Number(c).toFixed(2); }
  function shortPath(p, n = 3) { return p ? String(p).split(/[\\/]/).slice(-n).join("/") : "\u2013"; }
  function deviceLabel(d) { return d === null || d === undefined ? "\u2013" : /^\d+$/.test(String(d)) ? `GPU ${d} (CUDA)` : String(d).toUpperCase(); }
  function icon(name, cls = "") { return `<svg class="${cls}" aria-hidden="true"><use href="#i-${name}"/></svg>`; }
  function clsKey(c) { return c === "fire" || c === "smoke" ? c : "other"; }
  function clsLabel(c) { return c ? c.charAt(0).toUpperCase() + c.slice(1) : "Unknown"; }
  function detBadge(c, suffix = " detection") {
    const k = clsKey(c);
    return `<span class="det ${k}">${k === "other" ? "" : icon(k === "fire" ? "flame" : "smoke")}${esc(clsLabel(c))}${esc(suffix)}</span>`;
  }
  function headers(extra = {}) { return state.token ? { ...extra, Authorization: `Bearer ${state.token}` } : extra; }
  function withToken(url) { return state.token ? `${url}${url.includes("?") ? "&" : "?"}token=${encodeURIComponent(state.token)}` : url; }
  function fileUrl(id, name) { return withToken(`/api/jobs/${id}/files/${encodeURIComponent(name)}`); }
  function setHTML(el, html) { if (el && el._html !== html) { el.innerHTML = html; el._html = html; } }
  function show(el, on) { el.classList.toggle("hidden", !on); }
  function isActive(j) { return ACTIVE.has(j.status); }

  // ------------------------------------------------------------------ API
  class ApiError extends Error {
    constructor(status, code, message) { super(message); this.status = status; this.code = code; }
  }
  async function api(path, opts = {}) {
    let res;
    try {
      res = await fetch(path, { ...opts, headers: headers(opts.headers || {}) });
    } catch (e) {
      throw new ApiError(0, "network", "Cannot reach the FireWatch server");
    }
    let body = null;
    try { body = await res.json(); } catch (e) { body = null; }
    if (!res.ok) {
      const err = body && body.error ? body.error : { code: `http_${res.status}`, message: `HTTP ${res.status}` };
      if (res.status === 401) onUnauthorised();
      throw new ApiError(res.status, err.code, err.message);
    }
    if (path !== "/api/health") state.authFailed = false;
    return body;
  }
  function friendly(e) {
    const maxMb = state.config ? state.config.video.max_upload_mb : null;
    const msg = maskSecrets(e.message || String(e));
    switch (e.code) {
      case "network": return `${msg}. Check that scripts/serve.py is running and reachable at ${location.host}.`;
      case "unauthorised": return "The API token is missing or invalid. Enter the server's token to continue.";
      case "queue_full": return `${msg}. Wait for a running job to finish, then try again.`;
      case "model_unavailable": return `Model unavailable: ${msg}. Check model.weights in configs/app.yaml and restart the server.`;
      case "too_large": return maxMb ? `The file exceeds the ${maxMb} MB upload limit (video.max_upload_mb).` : msg;
      case "shutting_down": return "The server is shutting down; new jobs are not accepted.";
      case "conflict": return msg.replace(/^job \w+ is already/, "This job is already");
      default: return msg;
    }
  }
  function onUnauthorised() {
    state.authFailed = true;
    if (!state.tokenDismissed) openTokenDialog();
  }

  // ------------------------------------------------------------------ banner, inline messages, toasts
  function paintBanner() {
    const msg = state.userBanner || state.modelBanner;
    $("banner-text").textContent = msg;
    show($("banner"), !!msg);
  }
  function banner(msg) { state.userBanner = msg || ""; paintBanner(); }
  function inlineMsg(id, kind, msg) {
    const el = $(id);
    el.className = `inline-msg ${kind}`;
    el.textContent = msg || "";
    show(el, !!msg);
  }
  function toast(kind, title, sub, href) {
    const box = $("toasts");
    while (box.children.length >= 3) box.firstElementChild.remove();
    const el = document.createElement(href ? "a" : "div");
    el.className = `toast ${kind}`;
    if (href) { el.href = href; el.style.textDecoration = "none"; el.style.color = "inherit"; }
    const ic = kind === "fire" ? "flame" : kind === "smoke" ? "smoke" : kind === "ok" ? "check" : "alert";
    el.innerHTML = `${icon(ic)}<div class="toast-body"><strong>${esc(title)}</strong><span>${esc(sub || "")}</span></div>`;
    box.appendChild(el);
    setTimeout(() => el.remove(), 8000);
  }

  // ------------------------------------------------------------------ token dialog
  function openTokenDialog() {
    const d = $("token-dialog");
    if (!d.open) { $("token").value = state.token; try { d.showModal(); } catch (e) { d.setAttribute("open", ""); } }
  }
  $("token-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    state.token = $("token").value.trim();
    try { localStorage.setItem("firewatch_token", state.token); } catch (e) { /* storage unavailable */ }
    $("token-dialog").close();
    state.tokenDismissed = false;
    state.authFailed = false;
    state.config = null;
    tick(true);
    refreshVideos();
  });

  // ------------------------------------------------------------------ data loading
  async function refreshHealth() {
    try {
      const h = await api("/api/health");
      state.health = h;
      state.lastContact = new Date();
      state.connection = h.auth_required && !state.token ? "auth" : "online";
      if (state.connection === "auth" && !state.tokenDismissed) openTokenDialog();
      const m = h.model;
      state.modelBanner = m.state === "missing" || m.state === "error"
        ? `Model unavailable: ${m.error || `checkpoint not found: ${m.weights}`}. New analyses are refused until this is fixed.` : "";
      paintBanner();
    } catch (e) {
      if (e.code === "network") state.connection = "offline";
    }
  }
  async function refreshConfig() {
    if (state.config) return;
    try { state.config = await api("/api/config"); } catch (e) { /* retried next poll */ }
  }
  async function refreshJobs() {
    try {
      const r = await api(`/api/jobs?limit=${JOB_LIMIT}`);
      state.jobs = r.jobs; state.jobsLoaded = true; state.jobsError = null;
      for (const j of r.jobs) {
        const prev = state.jobStatus.get(j.id);
        if (prev && ACTIVE.has(prev) && !ACTIVE.has(j.status)) {
          const name = maskSecrets(j.source_name);
          if (j.status === "completed") toast("ok", "Analysis completed", `${name} \u00b7 ${plural(j.summary.events ?? 0, "event")}, ${plural(j.summary.alerts ?? 0, "alert")}`, `#job/${j.id}`);
          else if (j.status === "cancelled") toast("ok", j.kind === "stream" ? "Stream stopped" : "Analysis cancelled", name, `#job/${j.id}`);
          else toast("err", `Job ${j.status}`,`${name}${j.error ? ` \u00b7 ${maskSecrets(j.error)}` : ""}`, `#job/${j.id}`);
        }
        state.jobStatus.set(j.id, j.status);
      }
    } catch (e) { state.jobsError = friendly(e); }
  }
  async function refreshAlerts() {
    try {
      const r = await api(`/api/alerts?limit=${ALERT_LIMIT}`);
      const ids = new Set(r.alerts.map((a) => a.id));
      if (state.knownAlertIds) {
        const fresh = r.alerts.filter((a) => !state.knownAlertIds.has(a.id)).slice(0, 3);
        for (const a of fresh.reverse()) {
          toast(clsKey(a.class_name), `${clsLabel(a.class_name)} detection`,
                `${maskSecrets(a.source_name)} \u00b7 conf ${fmtConf(a.confidence)} \u00b7 at ${fmtClock(a.time_s)}`, `#job/${a.job_id}`);
        }
        for (const id of state.knownAlertIds) ids.add(id);
      }
      state.knownAlertIds = ids;
      state.alerts = r.alerts; state.alertsLoaded = true; state.alertsError = null;
      try {
        if (localStorage.getItem("firewatch_alerts_seen") === null) {
          localStorage.setItem("firewatch_alerts_seen", r.alerts.length ? r.alerts[0].created_at : new Date().toISOString());
        }
      } catch (e) { /* storage unavailable */ }
    } catch (e) { state.alertsError = friendly(e); }
  }
  async function refreshVideos() {
    const btn = document.querySelector('[data-action="refresh-videos"]');
    btn.classList.add("loading"); btn.disabled = true;
    try {
      const r = await api("/api/videos");
      state.videos = r.videos; state.inputDir = r.input_dir; state.videosLoaded = true; state.videosError = null;
      if (state.selectedVideo && !r.videos.some((v) => v.path === state.selectedVideo)) state.selectedVideo = null;
    } catch (e) { state.videosError = friendly(e); }
    finally { btn.classList.remove("loading"); btn.disabled = false; renderVideos(); }
  }
  async function loadDetail(id, force = false) {
    const d = state.detail;
    if (d.id !== id) {
      Object.assign(d, { id, job: null, events: [], dets: [], detTotal: 0, detStatus: null, mediaKey: null, error: null, loading: false,
        newestFrame: null, eventsSig: null, detHasMore: false, keep: DET_KEEP });
      renderDetail();
    }
    if (d.loading) return;  // a request for this job is already in flight
    const known = state.jobs.find((j) => j.id === id);
    if (!force && d.job && !isActive(d.job) && known && known.status === d.job.status) return;
    d.loading = true;
    try {
      const [job, ev] = await Promise.all([api(`/api/jobs/${id}`), api(`/api/jobs/${id}/events`)]);
      if (d.id !== id) return;
      d.job = job; d.events = ev.events; d.error = null;
      // Positive frames, newest first. While the job runs only frames newer than the newest one
      // shown are fetched (since_frame). When an incident is confirmed or closes, the visible
      // window is reloaded so frames recorded while it was a candidate show their incident.
      const sig = ev.events.map((e) => `${e.event_id}:${e.status}`).join(",");
      if (d.newestFrame === null || sig !== d.eventsSig) {
        const r = await api(`/api/jobs/${id}/detections?order=desc&limit=${Math.min(d.keep || DET_KEEP, Math.max(DET_PAGE, d.dets.length))}`);
        if (d.id !== id) return;
        d.dets = r.items; d.detHasMore = r.has_more; d.detTotal = r.frames_with_detections;
        d.newestFrame = r.items.length ? r.items[0].frame : -1;
        d.eventsSig = sig; d.detStatus = job.status;
      } else if (isActive(job) || d.detStatus !== job.status) {
        const r = await api(`/api/jobs/${id}/detections?since_frame=${d.newestFrame}&limit=500`);
        if (d.id !== id) return;
        if (r.items.length) {
          d.dets = r.items.slice().reverse().concat(d.dets);
          d.newestFrame = r.items[r.items.length - 1].frame;
          const keep = d.keep || DET_KEEP;
          if (d.dets.length > keep) { d.dets = d.dets.slice(0, keep); d.detHasMore = true; }
        }
        d.detTotal = r.frames_with_detections; d.detStatus = job.status;
      }
    } catch (e) {
      if (d.id === id) d.error = e.status === 404 ? "This job does not exist (it may belong to another data directory)." : friendly(e);
    } finally { if (d.id === id) d.loading = false; }
    if (d.id === id) renderDetail();
  }
  async function loadMoreDets() {
    const d = state.detail;
    if (!d.id) return;
    const btn = $("job-dets-more");
    btn.disabled = true;
    try {
      // page backwards by frame index (offsets would shift while new frames arrive)
      const oldest = d.dets.length ? d.dets[d.dets.length - 1].frame : d.newestFrame + 1;
      const r = await api(`/api/jobs/${d.id}/detections?order=desc&before_frame=${oldest}&limit=${DET_PAGE}`);
      d.dets = d.dets.concat(r.items); d.detTotal = r.frames_with_detections; d.detHasMore = r.has_more;
      d.keep = Math.max(d.keep || DET_KEEP, d.dets.length);  // do not trim rows the user asked for
      renderDets();
    } catch (e) { banner(`Cannot load detections: ${friendly(e)}`); }
    finally { btn.disabled = false; }
  }

  // ------------------------------------------------------------------ actions
  async function submitVideo() {
    const v = state.selectedVideo;
    if (!v) return;
    const btn = $("analyse-btn");
    btn.disabled = true; btn.classList.add("loading");
    inlineMsg("analyse-msg", "info", `Submitting ${v}\u2026`);
    try {
      const job = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ video: v }) });
      inlineMsg("analyse-msg", "ok", `Queued ${job.source_name}. Opening the job\u2026`);
      state.jobStatus.set(job.id, job.status);
      await refreshJobs();
      location.hash = `#job/${job.id}`;
    } catch (e) {
      inlineMsg("analyse-msg", "err", `Could not start the analysis: ${friendly(e)}`);
    } finally { btn.classList.remove("loading"); renderVideos(); }
  }

  function uploadRequest(file, submit, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `/api/uploads?submit=${submit ? 1 : 0}&filename=${encodeURIComponent(file.name)}`);
      for (const [k, v] of Object.entries(headers({ "Content-Type": "application/octet-stream" }))) xhr.setRequestHeader(k, v);
      xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
      xhr.upload.onload = () => onProgress(1);
      xhr.onload = () => {
        let body = null;
        try { body = JSON.parse(xhr.responseText); } catch (e) { body = null; }
        if (xhr.status >= 200 && xhr.status < 300) return resolve(body);
        const err = body && body.error ? body.error : { code: `http_${xhr.status}`, message: `HTTP ${xhr.status}` };
        if (xhr.status === 401) onUnauthorised();
        reject(new ApiError(xhr.status, err.code, err.message));
      };
      xhr.onerror = () => reject(new ApiError(0, "network", "The upload was interrupted (connection lost)"));
      xhr.send(file);
    });
  }
  async function uploadVideo() {
    const f = state.file;
    if (!f || state.uploading) return;
    const cfg = state.config;
    const maxMb = cfg ? cfg.video.max_upload_mb : null;
    if (maxMb && f.size > maxMb * 1024 * 1024) {
      inlineMsg("upload-msg", "err", `${f.name} is ${fmtBytes(f.size)}; the upload limit is ${maxMb} MB (video.max_upload_mb).`);
      return;
    }
    const autostart = $("upload-autostart").checked;
    state.uploading = true; renderUpload();
    inlineMsg("upload-msg", "", "");
    const bar = $("upload-bar"), text = $("upload-text"), prog = bar.parentElement;
    show($("upload-progress"), true);
    prog.classList.remove("indeterminate");
    const t0 = performance.now();
    try {
      const r = await uploadRequest(f, autostart, (p) => {
        bar.style.width = `${Math.round(p * 100)}%`;
        if (p >= 1) {
          prog.classList.add("indeterminate");
          text.textContent = "Upload complete \u00b7 the server is checking that the file is a readable video\u2026";
        } else {
          const secs = (performance.now() - t0) / 1000;
          const rate = secs > 0 ? (p * f.size) / secs : 0;
          text.textContent = `Uploading ${Math.round(p * 100)}% \u00b7 ${fmtBytes(p * f.size)} of ${fmtBytes(f.size)}${rate ? ` \u00b7 ${fmtBytes(rate)}/s` : ""}`;
        }
      });
      prog.classList.remove("indeterminate"); bar.style.width = "100%";
      const meta = r.meta || {};
      const desc = [meta.width ? `${meta.width}\u00d7${meta.height}` : "", meta.duration_s ? fmtSpan(meta.duration_s) : ""].filter(Boolean).join(", ");
      state.file = null; $("upload-file").value = "";
      await refreshVideos();
      if (r.job) {
        text.textContent = "Analysis queued.";
        inlineMsg("upload-msg", "ok", `Uploaded as ${r.video}${desc ? ` (${desc})` : ""}. Analysis queued; opening the job\u2026`);
        state.jobStatus.set(r.job.id, r.job.status);
        await refreshJobs();
        location.hash = `#job/${r.job.id}`;
      } else {
        text.textContent = "Saved to the input directory.";
        state.selectedVideo = r.video;
        inlineMsg("upload-msg", "ok", `Uploaded as ${r.video}${desc ? ` (${desc})` : ""}. It is selected in the input-directory list; press Start analysis when ready.`);
        renderVideos();
      }
    } catch (e) {
      show($("upload-progress"), false);
      inlineMsg("upload-msg", "err", `Upload failed: ${friendly(e)}`);
    } finally { state.uploading = false; renderUpload(); }
  }

  async function cancelJob(id, label) {
    try {
      await api(`/api/jobs/${id}/cancel`, { method: "POST" });
      toast("ok", label === "stream" ? "Stop requested" : "Cancellation requested", "The job stops after the current frame.");
      await refreshJobs();
      if (state.detail.id === id) await loadDetail(id, true);
      render();
    } catch (e) { banner(`Could not stop the job: ${friendly(e)}`); }
  }

  function streamDuration() {
    const sel = $("stream-duration").value;
    if (sel !== "custom") return { value: Number(sel) };
    const raw = $("stream-custom").value.trim();
    const n = Number(raw);
    if (!raw || !Number.isInteger(n) || n < 1) return { error: "Enter a whole number of seconds (1 or more)." };
    return { value: n };
  }
  function fieldError(inputId, errId, msg) {
    const err = $(errId);
    err.textContent = msg || ""; show(err, !!msg);
    $(inputId).setAttribute("aria-invalid", msg ? "true" : "false");
  }
  function validateStream() {
    const url = $("stream-url").value.trim();
    const name = $("stream-name").value.trim();
    const allowed = state.config ? state.config.stream.allowed_schemes : ["rtsp", "rtsps", "http", "https"];
    let urlErr = "", parsed = null;
    if (!url) urlErr = "Enter the stream URL.";
    else {
      try { parsed = new URL(url); } catch (e) { urlErr = "This is not a valid URL. Example: rtsp://192.168.1.20:554/stream1"; }
      if (parsed) {
        const scheme = parsed.protocol.replace(":", "").toLowerCase();
        if (!allowed.includes(scheme)) urlErr = `Scheme "${scheme}" is not allowed. Use one of: ${allowed.join(", ")}.`;
        else if (!parsed.hostname) urlErr = "The URL needs a host name or IP address.";
      }
    }
    let nameErr = "";
    if (name && (/:\/\//.test(name) || name.includes("@"))) nameErr = "Do not put URLs or credentials in the name; it is shown in job lists and alerts.";
    const dur = streamDuration();
    fieldError("stream-url", "stream-url-err", urlErr);
    fieldError("stream-name", "stream-name-err", nameErr);
    fieldError("stream-custom", "stream-custom-err", dur.error || "");
    return urlErr || nameErr || dur.error ? null : { url, name: name || null, max_duration_s: dur.value };
  }
  async function startStream(ev) {
    ev.preventDefault();
    const body = validateStream();
    if (!body) { const bad = document.querySelector('#stream-form [aria-invalid="true"]'); if (bad) bad.focus(); return; }
    const btn = $("stream-start");
    btn.disabled = true; btn.classList.add("loading");
    inlineMsg("stream-msg", "info", "Submitting stream job\u2026");
    try {
      const job = await api("/api/streams", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      $("stream-url").value = "";  // do not leave credentials in the page
      state.jobStatus.set(job.id, job.status);
      inlineMsg("stream-msg", "ok", `Stream job started for ${maskSecrets(job.source_name)}. The status shows "Receiving frames" once the server has analysed the first frame.`);
      await refreshJobs(); render();
    } catch (e) {
      inlineMsg("stream-msg", "err", `Could not start the stream: ${friendly(e)}`);
    } finally { btn.classList.remove("loading"); renderStreams(); }
  }

  // ------------------------------------------------------------------ rendering: shell
  const VIEWS = {
    overview: ["Overview", "Live status of analysis jobs and model detections"],
    analysis: ["Video analysis", "Analyse recorded footage for fire and visible smoke"],
    streams: ["Live streams", "Analyse RTSP / HTTP camera streams"],
    alerts: ["Alerts & event history", "Alerts raised for confirmed model-detection events"],
    job: ["Job", ""],
  };
  function renderSidebar() {
    const h = state.health, dot = $("sys-dot");
    let st = "unknown", label = "Connecting\u2026";
    const rows = [];
    if (state.connection === "offline") {
      st = "error"; label = "Disconnected";
      rows.push(["Server", "unreachable", "err"]);
      rows.push(["Last contact", state.lastContact ? state.lastContact.toLocaleTimeString() : "never", ""]);
    } else if (state.connection === "auth" || state.authFailed) {
      st = "warn"; label = state.token ? "Token rejected" : "Token required";
    }
    if (h && state.connection !== "offline") {
      const m = h.model, running = h.queue.running.length, waiting = h.queue.waiting;
      const modelBad = m.state === "missing" || m.state === "error";
      if (state.connection !== "auth" && !state.authFailed) {
        if (modelBad) { st = "error"; label = "Model unavailable"; }
        else if (h.status !== "ok") { st = "warn"; label = "Degraded"; }
        else if (running || waiting) { st = "busy"; label = `Analysing \u00b7 ${running} running`; }
        else { st = "ok"; label = "Online \u00b7 idle"; }
      }
      const mLabel = { loaded: ["Loaded", "ok"], not_loaded: ["Not loaded yet", "warn"], missing: ["Missing", "err"], error: ["Load error", "err"] }[m.state] || [m.state, ""];
      rows.push(["Service", h.status === "ok" ? "OK" : h.status, h.status === "ok" ? "ok" : "warn"]);
      rows.push(["Model", mLabel[0], mLabel[1]]);
      rows.push(["Device", deviceLabel(m.device), ""]);
      rows.push(["Input size", `${m.imgsz} px`, ""]);
      rows.push(["Queue", `${waiting} / ${h.queue.max_queued}`, waiting ? "busy" : ""]);
      rows.push(["Running", String(running), running ? "busy" : ""]);
      rows.push(["Streams", h.stream_enabled ? "enabled" : "disabled", ""]);
      rows.push(["Storage", h.storage.writable ? "writable" : "not writable", h.storage.writable ? "" : "err"]);
      rows.push(["Uptime", fmtSpan(h.uptime_s), ""]);
    }
    dot.dataset.state = st;
    $("sys-state").textContent = label;
    dot.title = label;
    setHTML($("sys-list"), rows.map(([k, v, c]) => `<dt>${esc(k)}</dt><dd class="${c}" title="${esc(v)}">${esc(v)}</dd>`).join(""));
    show($("sys-token-btn"), !!(h && h.auth_required));

    // unseen-alert badge
    let seen = "";
    try { seen = localStorage.getItem("firewatch_alerts_seen") || ""; } catch (e) { seen = ""; }
    const unseen = state.alerts.filter((a) => a.created_at > seen).length;
    const badge = $("alerts-badge");
    badge.textContent = unseen > 99 ? "99+" : String(unseen);
    badge.setAttribute("aria-label", `${unseen} new alerts`);
    show(badge, unseen > 0 && state.route.view !== "alerts" && !!seen);
  }
  function markAlertsSeen() {
    if (!state.alertsLoaded) return;
    const newest = state.alerts.length ? state.alerts[0].created_at : new Date().toISOString();
    try { localStorage.setItem("firewatch_alerts_seen", newest); } catch (e) { /* ignore */ }
  }

  function render() {
    renderSidebar();
    const v = state.route.view;
    if (v === "overview") renderOverview();
    else if (v === "analysis") { renderUpload(); renderVideos(); renderJobsTable(); }
    else if (v === "streams") renderStreams();
    else if (v === "alerts") { renderAlerts(); markAlertsSeen(); }
    else if (v === "job") renderDetail();
  }

  // ------------------------------------------------------------------ overview
  function stat(label, ic, value, foot, cls = "") {
    const na = value === null || value === undefined;
    return `<div class="stat ${cls}"><div class="stat-label">${icon(ic)}${esc(label)}</div>` +
      `<div class="stat-value${na ? " na" : ""}">${na ? "Unavailable" : esc(value)}</div><div class="stat-foot">${esc(foot)}</div></div>`;
  }
  function jobRow(j) {
    const name = maskSecrets(j.source_name);
    const s = j.summary || {};
    const prog = j.status === "running" && j.progress !== null && j.progress !== undefined && j.kind === "video" ? ` \u00b7 ${Math.round(j.progress * 100)}%` : "";
    const counts = s.events !== undefined ? `${plural(s.events, "event")} \u00b7 ${plural(s.alerts, "alert")}` : isActive(j) ? plural(j.frames_done, "frame") : "";
    return `<a class="row-item" href="#job/${esc(j.id)}"><span class="kind-icon">${icon(j.kind === "stream" ? "camera" : "video")}</span>` +
      `<span class="row-main"><span class="row-title" title="${esc(name)}">${esc(name)}</span>` +
      `<span class="row-sub">${statusPill(j)}${esc(prog)}<span>${esc(fmtRel(j.created_at))}</span></span></span>` +
      `<span class="row-side">${esc(counts)}</span></a>`;
  }
  function alertRow(a) {
    const k = clsKey(a.class_name);
    return `<a class="row-item" href="#job/${esc(a.job_id)}"><span class="kind-icon ${k}">${icon(k === "fire" ? "flame" : "smoke")}</span>` +
      `<span class="row-main"><span class="row-title">${esc(clsLabel(a.class_name))} detection \u00b7 conf ${fmtConf(a.confidence)}</span>` +
      `<span class="row-sub"><span>${esc(maskSecrets(a.source_name))}</span><span>at ${fmtClock(a.time_s)}</span></span></span>` +
      `<span class="row-side"><span title="${esc(fmtDate(a.created_at))}">${esc(fmtRel(a.created_at))}</span></span></a>`;
  }
  function empty(ic, title, text) { return `<div class="empty">${icon(ic)}<strong>${esc(title)}</strong><span>${esc(text)}</span></div>`; }
  function renderOverview() {
    const h = state.health, jobs = state.jobs, alerts = state.alerts;
    const active = h ? h.queue.running.length + h.queue.waiting : state.jobsLoaded ? jobs.filter(isActive).length : null;
    const activeFoot = h ? `${h.queue.running.length} running \u00b7 ${h.queue.waiting} queued` : "from job list";
    const summarised = jobs.filter((j) => j.summary && j.summary.events !== undefined);
    const events = state.jobsLoaded ? summarised.reduce((n, j) => n + j.summary.events, 0) : null;
    const jobsCap = jobs.length >= JOB_LIMIT ? ` (latest ${JOB_LIMIT})` : "";
    const evFoot = summarised.length ? `across ${summarised.length} analysed job${summarised.length === 1 ? "" : "s"}${jobsCap}` : "no analysis has finished yet";
    const cap = alerts.length >= ALERT_LIMIT ? `latest ${ALERT_LIMIT} alerts` : "from alert history";
    const fire = state.alertsLoaded ? alerts.filter((a) => a.class_name === "fire").length : null;
    const smoke = state.alertsLoaded ? alerts.filter((a) => a.class_name === "smoke").length : null;
    const dayAgo = new Date(Date.now() - 86400000).toISOString();
    const recent = state.alertsLoaded ? alerts.filter((a) => new Date(a.created_at).toISOString() > dayAgo).length : null;
    const lastFoot = alerts.length ? `last 24 h \u00b7 latest ${fmtRel(alerts[0].created_at)}` : "last 24 h";
    setHTML($("ov-stats"),
      stat("Active jobs", "cpu", active, activeFoot, active ? "busy" : "") +
      stat("Detected events", "overview", state.jobsLoaded && summarised.length ? events : state.jobsLoaded ? 0 : null, evFoot) +
      stat("Fire alerts", "flame", fire, cap, "fire") +
      stat("Smoke alerts", "smoke", smoke, cap, "smoke") +
      stat("Recent alerts", "bell", recent, lastFoot));
    setHTML($("ov-jobs"), !state.jobsLoaded ? (state.jobsError ? empty("alert", "Jobs unavailable", state.jobsError) : skeleton(4))
      : jobs.length ? jobs.slice(0, 6).map(jobRow).join("")
        : empty("video", "No jobs yet", "Upload a video or pick one from the input directory to start an analysis."));
    setHTML($("ov-alerts"), !state.alertsLoaded ? (state.alertsError ? empty("alert", "Alerts unavailable", state.alertsError) : skeleton(4))
      : alerts.length ? alerts.slice(0, 6).map(alertRow).join("")
        : empty("bell", "No alerts", "Alerts appear here when the model confirms a fire or smoke event."));
    const c = state.config;
    const m = h ? h.model : null;
    const pairs = [];
    if (m) {
      pairs.push(["Checkpoint", shortPath(m.weights, 2)], ["SHA-256", m.sha256 ? `${m.sha256.slice(0, 16)}\u2026` : "computed on load"],
        ["Device", deviceLabel(m.device)], ["Input size", `${m.imgsz} px`]);
    }
    if (c) {
      const e = c.events;
      pairs.push(["Classes", c.model.class_names.join(", ")], ["Detection threshold", fmtConf(c.model.conf_threshold)],
        ["Event threshold", fmtConf(e.min_confidence)], ["Confirmation", `${e.activate_hits} detections within ${e.activate_window_s} s`],
        ["Event ends after", `${e.resolve_gap_s} s without detection`],
        ["Video sampling", c.video.sample_fps ? `${c.video.sample_fps} frames/s` : "every frame"],
        ["Stream sampling", c.stream.sample_fps ? `${c.stream.sample_fps} frames/s` : "every frame"]);
    }
    setHTML($("ov-model"), pairs.length ? pairs.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("") : `<dt>Status</dt><dd>Waiting for the server\u2026</dd>`);
  }
  function skeleton(n) { return Array.from({ length: n }, () => `<div class="row-item"><span class="kind-icon"></span><span class="row-main"><span class="skeleton" style="width:60%"></span><span class="skeleton" style="width:35%"></span></span><span></span></div>`).join(""); }

  // ------------------------------------------------------------------ status helpers
  function streamPhase(j) {
    if (j.kind !== "stream" || j.status !== "running") return null;
    return j.frames_done > 0 ? "receiving" : "connecting";
  }
  function statusPill(j) {
    const phase = streamPhase(j);
    if (phase === "connecting") return `<span class="pill connecting" title="The server is opening the stream; no frame has been analysed yet">Connecting\u2026</span>`;
    if (phase === "receiving") return `<span class="pill receiving" title="The server is analysing frames from this stream">Receiving frames</span>`;
    const labels = { queued: "Queued", running: "Running", completed: "Completed", failed: "Failed", cancelled: "Cancelled", interrupted: "Interrupted" };
    return `<span class="pill ${esc(j.status)}">${esc(labels[j.status] || j.status)}</span>`;
  }
  function progressCell(j) {
    if (j.status === "completed") return `<div class="prog-cell"><div class="progress"><span style="width:100%;background:var(--ok)"></span></div>100%</div>`;
    if (j.kind === "stream" || j.progress === null || j.progress === undefined) return `<span class="muted small">${esc(j.frames_done)} frames \u00b7 ${fmtClock(j.video_time_s)}</span>`;
    const p = Math.round(j.progress * 100);
    return `<div class="prog-cell"><div class="progress"><span style="width:${p}%"></span></div>${p}%</div>`;
  }
  function whenCell(iso) { return `<td class="when" title="${esc(fmtDate(iso))}">${esc(fmtRel(iso))}<small>${esc(iso ? new Date(iso).toLocaleTimeString() : "")}</small></td>`; }

  // ------------------------------------------------------------------ analysis view
  function renderUpload() {
    const c = state.config;
    const input = $("upload-file");
    if (c) {
      const v = c.video;
      input.accept = v.allowed_extensions.join(",");
      const dur = v.max_duration_s ? ` \u00b7 up to ${fmtSpan(v.max_duration_s)} long` : "";
      $("upload-hint").textContent = `${v.allowed_extensions.map((e) => e.replace(".", "").toUpperCase()).join(", ")} \u00b7 max ${v.max_upload_mb} MB${dur} \u00b7 analysed at ${v.sample_fps ? `${v.sample_fps} frames/s` : "every frame"}`;
    } else $("upload-hint").textContent = "Upload limits are shown once the server responds.";
    const f = state.file;
    show($("file-card"), !!f);
    if (f) { $("file-name").textContent = f.name; $("file-size").textContent = fmtBytes(f.size); }
    const btn = $("upload-btn");
    btn.disabled = !f || state.uploading;
    btn.classList.toggle("loading", state.uploading);
    btn.querySelector("span").textContent = state.uploading ? "Uploading\u2026" : $("upload-autostart").checked ? "Upload & analyse" : "Upload";
    $("dropzone").classList.toggle("disabled", state.uploading);
  }
  function selectFile(f) {
    if (!f) return;
    const c = state.config;
    if (c) {
      const ext = (f.name.match(/\.[^.]+$/) || [""])[0].toLowerCase();
      if (!c.video.allowed_extensions.map((e) => e.toLowerCase()).includes(ext)) {
        inlineMsg("upload-msg", "err", `${f.name}: unsupported file type. Allowed: ${c.video.allowed_extensions.join(", ")}.`);
        return;
      }
      if (f.size > c.video.max_upload_mb * 1024 * 1024) {
        inlineMsg("upload-msg", "err", `${f.name} is ${fmtBytes(f.size)}; the upload limit is ${c.video.max_upload_mb} MB (video.max_upload_mb).`);
        return;
      }
    }
    state.file = f;
    inlineMsg("upload-msg", "", "");
    show($("upload-progress"), false);
    renderUpload();
  }
  function renderVideos() {
    $("input-dir").querySelector("span").textContent = state.inputDir ? `${state.inputDir} \u2014 only videos in this directory can be analysed` : state.videosError || "Loading\u2026";
    const q = $("video-filter").value.trim().toLowerCase();
    const list = state.videos.filter((v) => !q || v.path.toLowerCase().includes(q));
    let html;
    if (!state.videosLoaded) html = state.videosError ? empty("alert", "Cannot list videos", state.videosError) : skeleton(3);
    else if (!state.videos.length) html = empty("folder", "No videos in the input directory", "Upload a video, or copy files into the directory shown above and press Refresh.");
    else if (!list.length) html = empty("search", "No match", `No video name contains \u201c${q}\u201d.`);
    else {
      html = list.map((v) => `<button type="button" class="video-opt" role="option" data-video="${esc(v.path)}" aria-selected="${v.path === state.selectedVideo}">` +
        `${icon("video")}<span class="vname" title="${esc(v.path)}">${esc(v.path)}</span>` +
        `<span class="vmeta">${esc(fmtBytes(v.size_bytes))} \u00b7 ${esc(new Date(v.modified * 1000).toLocaleDateString())}</span></button>`).join("");
    }
    setHTML($("video-list"), html);
    $("video-selected").textContent = state.selectedVideo ? `Selected: ${state.selectedVideo}` : `${state.videos.length} video${state.videos.length === 1 ? "" : "s"} available`;
    const modelBad = state.health && ["missing", "error"].includes(state.health.model.state);
    $("analyse-btn").disabled = !state.selectedVideo || modelBad || $("analyse-btn").classList.contains("loading");
  }
  function renderJobsTable() {
    const f = state.jobFilter;
    const jobs = state.jobs.filter((j) => j.kind === "video").filter((j) =>
      f === "all" || (f === "active" && isActive(j)) || (f === "completed" && j.status === "completed") || (f === "problem" && PROBLEM.has(j.status)));
    document.querySelectorAll("#job-filter button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.filter === f)));
    setHTML(document.querySelector("#jobs-table tbody"), jobs.map((j) => {
      const s = j.summary || {};
      return `<tr class="clickable" data-href="#job/${esc(j.id)}"><td class="src"><a href="#job/${esc(j.id)}" title="${esc(j.source_name)}">${esc(j.source_name)}</a></td>` +
        `<td>${statusPill(j)}</td><td>${progressCell(j)}</td><td class="num">${esc(s.events ?? "\u2013")}</td><td class="num">${esc(s.alerts ?? "\u2013")}</td>` +
        `${whenCell(j.created_at)}<td class="num">${isActive(j) ? `<button type="button" class="btn danger sm" data-cancel="${esc(j.id)}">${icon("stop")}Cancel</button>` : ""}</td></tr>`;
    }).join(""));
    const emptyEl = $("jobs-empty");
    show(emptyEl, state.jobsLoaded && !jobs.length);
    setHTML(emptyEl, f === "all" ? `${icon("video")}<strong>No analysis jobs yet</strong><span>Jobs appear here as soon as an analysis is submitted.</span>`
      : `${icon("search")}<strong>No jobs match this filter</strong>`);
  }

  // ------------------------------------------------------------------ streams view
  function renderStreams() {
    const h = state.health, c = state.config;
    const enabled = h ? h.stream_enabled : true;
    show($("stream-disabled"), !enabled);
    $("stream-form").querySelectorAll("input, select, button").forEach((el) => { if (el.id !== "stream-start" || !el.classList.contains("loading")) el.disabled = !enabled; });
    if (c) $("stream-schemes").textContent = c.stream.allowed_schemes.join(", ");
    const streams = state.jobs.filter((j) => j.kind === "stream");
    const live = streams.filter(isActive);
    if (c) {
      const max = c.stream.max_concurrent;
      $("stream-capacity").textContent = `${live.length} of ${max} stream slot${max === 1 ? "" : "s"} in use`;
      if (live.length >= max && enabled) $("stream-start").disabled = true;
    }
    setHTML($("streams-active"), !state.jobsLoaded ? skeleton(2) : live.length ? live.map((j) => {
      const limit = j.params && j.params.max_duration_s ? `stops after ${fmtSpan(j.params.max_duration_s)}` : "runs until stopped";
      const phase = streamPhase(j);
      const note = phase === "connecting" ? "Waiting for the first frame from the camera" : phase === "receiving" ? `${j.frames_done} frames analysed \u00b7 ${fmtClock(j.video_time_s)} of stream time` : "Waiting for a free stream slot";
      return `<div class="row-item"><span class="kind-icon">${icon("camera")}</span><span class="row-main">` +
        `<a class="row-title link" href="#job/${esc(j.id)}" title="${esc(maskSecrets(j.source_name))}">${esc(maskSecrets(j.source_name))}</a>` +
        `<span class="row-sub">${statusPill(j)}<span>${esc(note)}</span></span><span class="row-sub"><span>${esc(limit)}</span><span>started ${esc(fmtRel(j.started_at || j.created_at))}</span></span></span>` +
        `<span class="row-side"><button type="button" class="btn danger sm" data-cancel="${esc(j.id)}" data-kind="stream">${icon("stop")}Stop</button></span></div>`;
    }).join("") : empty("camera", "No active streams", enabled ? "Start a stream on the left. Its connection status appears here." : "Stream analysis is disabled on this server."));
    setHTML(document.querySelector("#streams-table tbody"), streams.map((j) => {
      const s = j.summary || {};
      return `<tr class="clickable" data-href="#job/${esc(j.id)}"><td class="src"><a href="#job/${esc(j.id)}">${esc(maskSecrets(j.source_name))}</a></td><td>${statusPill(j)}</td>` +
        `<td class="num">${esc(j.frames_done)}</td><td>${fmtClock(j.video_time_s)}</td><td class="num">${esc(s.events ?? "\u2013")}</td><td class="num">${esc(s.alerts ?? "\u2013")}</td>` +
        `${whenCell(j.started_at || j.created_at)}<td class="num">${isActive(j) ? `<button type="button" class="btn danger sm" data-cancel="${esc(j.id)}" data-kind="stream">${icon("stop")}Stop</button>` : ""}</td></tr>`;
    }).join(""));
    show($("streams-empty"), state.jobsLoaded && !streams.length);
    setHTML($("streams-empty"), `${icon("camera")}<strong>No stream jobs yet</strong>`);
    $("stream-custom-wrap").classList.toggle("hidden", $("stream-duration").value !== "custom");
  }

  // ------------------------------------------------------------------ alerts view
  function renderAlerts() {
    const f = state.alertFilter;
    document.querySelectorAll("#alert-class button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.cls === f.cls)));
    const sel = $("alert-source");
    const sources = [...new Set(state.alerts.map((a) => a.source_name))].sort();
    const optHtml = `<option value="">All sources</option>` + sources.map((s) => `<option value="${esc(s)}"${s === f.source ? " selected" : ""}>${esc(maskSecrets(s))}</option>`).join("");
    if (sel._html !== optHtml) { sel.innerHTML = optHtml; sel._html = optHtml; sel.value = sources.includes(f.source) ? f.source : ""; }
    let rows = state.alerts.filter((a) => (f.cls === "all" || a.class_name === f.cls) && (!f.source || a.source_name === f.source) && a.confidence >= f.minConf);
    const sorters = {
      newest: (a, b) => (a.created_at < b.created_at ? 1 : -1),
      oldest: (a, b) => (a.created_at > b.created_at ? 1 : -1),
      confidence: (a, b) => b.confidence - a.confidence,
      videotime: (a, b) => (a.source_name === b.source_name ? a.time_s - b.time_s : a.source_name < b.source_name ? -1 : 1),
    };
    rows = rows.slice().sort(sorters[f.sort] || sorters.newest);
    const jobs = new Map(state.jobs.map((j) => [j.id, j]));
    const capped = state.alerts.length >= ALERT_LIMIT ? ` (latest ${ALERT_LIMIT} loaded)` : "";
    $("alert-count").textContent = state.alertsLoaded ? `${rows.length} of ${state.alerts.length} alerts${capped}` : "";
    setHTML(document.querySelector("#alerts-table tbody"), rows.map((a) => {
      const k = clsKey(a.class_name), j = jobs.get(a.job_id);
      const frame = a.keyframe
        ? `<a href="${esc(fileUrl(a.job_id, a.keyframe))}" target="_blank" rel="noopener" aria-label="Open frame ${esc(a.frame_index)} in a new tab"><img class="thumb" loading="lazy" alt="Frame ${esc(a.frame_index)}" src="${esc(fileUrl(a.job_id, a.keyframe))}"></a>`
        : `<span class="muted">frame ${esc(a.frame_index)}</span>`;
      const high = k === "fire" && a.confidence >= 0.7 ? " high" : "";
      return `<tr class="cls-${k}${high}"><td>${detBadge(a.class_name)}</td><td class="src" title="${esc(maskSecrets(a.source_name))}">${esc(maskSecrets(a.source_name))}</td>` +
        `<td><div class="conf ${k}"><div class="meter"><span style="width:${Math.round(a.confidence * 100)}%"></span></div>${fmtConf(a.confidence)}</div></td>` +
        `<td class="mono">${fmtClock(a.time_s)}</td><td>${frame}</td>${whenCell(a.created_at)}` +
        `<td><a class="link" href="#job/${esc(a.job_id)}">Open job</a>${j ? `<div>${statusPill(j)}</div>` : ""}</td></tr>`;
    }).join(""));
    const em = $("alerts-empty");
    show(em, state.alertsLoaded ? !rows.length : !!state.alertsError);
    setHTML(em, state.alertsError && !state.alertsLoaded ? `${icon("alert")}<strong>Alert history unavailable</strong><span>${esc(state.alertsError)}</span>`
      : state.alerts.length ? `${icon("search")}<strong>No alerts match these filters</strong>`
        : `${icon("bell")}<strong>No alerts yet</strong><span>An alert is raised when the model confirms a fire or smoke event in a video or stream.</span>`);
  }

  // ------------------------------------------------------------------ job detail
  function renderDetail() {
    const d = state.detail, j = d.job;
    if (!j) {
      setHTML($("job-head"), d.error ? `<div class="callout err">${icon("alert")}<p>${esc(d.error)}</p></div>` : `<div class="skeleton" style="width:40%;height:20px"></div>`);
      ["job-callouts", "job-media", "job-classes", "job-summary", "job-timeline", "job-meta"].forEach((id) => setHTML($(id), ""));
      setHTML(document.querySelector("#job-events tbody"), "");
      setHTML(document.querySelector("#job-dets tbody"), "");
      return;
    }
    const s = j.summary || {}, m = j.meta || {}, mod = j.model || {}, p = j.params || {};
    const name = maskSecrets(j.source_name);
    $("page-title").textContent = name;
    document.title = `${name} \u00b7 FireWatch`;
    $("page-sub").textContent = j.kind === "stream" ? "Live stream analysis" : "Recorded video analysis";
    $("job-back").href = j.kind === "stream" ? "#streams" : "#analysis";
    document.querySelectorAll(".nav a").forEach((a) => a.toggleAttribute("aria-current", a.dataset.nav === (j.kind === "stream" ? "streams" : "analysis")));
    document.querySelectorAll(".nav a[aria-current]").forEach((a) => a.setAttribute("aria-current", "page"));

    const actions = [];
    if (isActive(j)) actions.push(`<button type="button" class="btn danger" data-cancel="${esc(j.id)}" data-kind="${esc(j.kind)}">${icon("stop")}${j.kind === "stream" ? "Stop stream" : "Cancel analysis"}</button>`);
    if (s.annotated_video) actions.push(`<a class="btn" href="${esc(fileUrl(j.id, s.annotated_video))}" download>${icon("download")}Annotated video</a>`);
    actions.push(`<a class="btn ghost" href="${esc(withToken(`/api/jobs/${j.id}/events`))}" target="_blank" rel="noopener">${icon("external")}Events JSON</a>`);
    let progress = "";
    if (j.status === "running" || j.status === "queued") {
      if (j.kind === "video" && j.progress !== null && j.progress !== undefined) {
        const pc = Math.round(j.progress * 100);
        progress = `<div class="job-progress" aria-live="polite"><div class="progress"><span style="width:${pc}%"></span></div>` +
          `<span>${pc}% \u00b7 ${esc(j.frames_done)}${j.frames_total ? ` / ${esc(j.frames_total)}` : ""} frames \u00b7 analysed ${fmtClock(j.video_time_s)}${m.duration_s ? ` of ${fmtClock(m.duration_s)}` : ""}</span></div>`;
      } else {
        progress = `<div class="job-progress"><div class="progress indeterminate"><span></span></div><span>${esc(j.frames_done)} frames \u00b7 ${fmtClock(j.video_time_s)}</span></div>`;
      }
    } else if (j.status === "completed" && s.processing_s !== undefined) {
      progress = `<div class="job-progress muted">Completed in ${esc(fmtSpan(s.processing_s))} \u00b7 ${esc(s.frames_analysed)} frames analysed${s.analysed_frames_per_s ? ` at ${esc(s.analysed_frames_per_s)} frames/s` : ""}</div>`;
    }
    setHTML($("job-head"),
      `<div><div class="job-title"><span class="kind-icon">${icon(j.kind === "stream" ? "camera" : "video")}</span><h2 title="${esc(name)}">${esc(name)}</h2>${statusPill(j)}</div>` +
      `<div class="job-sub"><span>${j.kind === "stream" ? "Live stream" : "Recorded video"}</span><span class="mono">job ${esc(j.id)}</span>` +
      `<span>created ${esc(fmtDate(j.created_at))}</span>${j.finished_at ? `<span>finished ${esc(fmtDate(j.finished_at))}</span>` : ""}</div></div>` +
      `<div class="job-actions">${actions.join("")}</div>${progress}`);

    const callouts = [];
    if (j.error) callouts.push(`<div class="callout ${j.status === "cancelled" ? "warn" : "err"}">${icon("alert")}<p><strong>${j.status === "cancelled" ? "Stopped" : "Error"}:</strong> ${esc(maskSecrets(j.error))}</p></div>`);
    if (j.warning) callouts.push(`<div class="callout warn">${icon("alert")}<p>${esc(maskSecrets(j.warning))}</p></div>`);
    setHTML($("job-callouts"), callouts.join(""));

    renderMedia(j);
    // per-class summary
    const per = s.per_class || {};
    const clsHtml = Object.keys(per).length ? `<div class="cls-grid">${Object.entries(per).map(([c, v]) => `<div class="cls-card ${clsKey(c)}">${detBadge(c, "")}` +
      `<dl><dt>Frames with detections</dt><dd>${esc(v.frames_with_detections)}</dd><dt>Boxes</dt><dd>${esc(v.boxes)}</dd>` +
      `<dt>Max confidence</dt><dd>${v.max_confidence ? fmtConf(v.max_confidence) : "\u2013"}</dd></dl></div>`).join("")}</div>`
      : `<p class="muted small">${isActive(j) ? "Per-class totals are reported when the analysis finishes." : "No per-class summary was recorded for this job."}</p>`;
    setHTML($("job-classes"), clsHtml);
    const sum = [["Events", s.events], ["Alerts", s.alerts], ["Alerts suppressed (cooldown, older jobs)", s.suppressed_alerts || undefined],
      ["Discarded candidates", s.discarded_candidates], ["Processing time", s.processing_s !== undefined ? fmtSpan(s.processing_s) : undefined],
      ["Analysis speed", s.analysed_frames_per_s ? `${s.analysed_frames_per_s} frames/s` : undefined], ["Frame stride", s.stride], ["Reconnects", s.reconnects]];
    setHTML($("job-summary"), dl(sum));

    renderEvents(j);
    const meta = [["Input", name], ["Resolution", m.width ? `${m.width} \u00d7 ${m.height}` : undefined], ["Frame rate", m.fps ? `${Number(m.fps).toFixed(2)} fps` : undefined],
      ["Duration", m.duration_s !== undefined ? fmtClock(m.duration_s) : undefined], ["Sampling", p.sample_fps !== undefined ? (p.sample_fps ? `${p.sample_fps} frames/s` : "every frame") : undefined],
      ["Stream duration limit", j.kind === "stream" ? (p.max_duration_s ? fmtSpan(p.max_duration_s) : "until stopped") : undefined],
      ["Analysed until", fmtClock(j.video_time_s)], ["Frames analysed", j.frames_done],
      ["Checkpoint", mod.weights ? shortPath(mod.weights) : undefined], ["Checkpoint SHA-256", mod.sha256 ? `${mod.sha256.slice(0, 16)}\u2026` : undefined],
      ["Device", mod.device !== undefined ? deviceLabel(mod.device) : undefined], ["Input size", mod.imgsz ? `${mod.imgsz} px` : undefined],
      ["Detection threshold", mod.conf_threshold !== undefined ? fmtConf(mod.conf_threshold) : undefined],
      ["Event threshold", p.events ? fmtConf(p.events.min_confidence) : undefined],
      ["Started", j.started_at ? fmtDate(j.started_at) : undefined], ["Finished", j.finished_at ? fmtDate(j.finished_at) : undefined]];
    setHTML($("job-meta"), dl(meta));
    renderDets();
  }
  function dl(pairs) {
    return pairs.filter(([, v]) => v !== undefined && v !== null && v !== "").map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
  }
  function renderMedia(j) {
    const s = j.summary || {}, d = state.detail;
    const key = `${j.id}|${j.status}|${s.annotated_video || ""}|${d.events.length}`;
    if (d.mediaKey === key) return;
    d.mediaKey = key;
    const el = $("job-media");
    el._html = undefined;  // written directly below; keep setHTML() from skipping a later reset
    if (s.annotated_video) {
      const codec = s.annotated_video_codec;
      const note = codec && codec !== "avc1"
        ? `<p class="callout warn">${icon("alert")}<span>Encoded with <code>${esc(codec)}</code>, which most browsers cannot play. Use the download button and a desktop player.</span></p>` : "";
      el.innerHTML = `<header class="panel-head"><h2>Annotated video</h2><span class="muted small">analysed frames only${codec ? ` \u00b7 ${esc(codec)}` : ""}</span></header>${note}` +
        `<video class="player" id="player" controls preload="metadata" src="${esc(fileUrl(j.id, s.annotated_video))}"></video>`;
      return;
    }
    const withFrame = d.events.slice().sort((a, b) => b.peak_confidence - a.peak_confidence).find((e) => e.peak_keyframe || e.alert_keyframe || e.keyframe);
    let msg;
    if (j.kind === "stream") msg = "Annotated video is not recorded for live streams; key frames of events are shown below.";
    else if (isActive(j)) msg = state.config && !state.config.video.write_annotated_video ? "Annotated video output is disabled (video.write_annotated_video)." : "The annotated video becomes available when the analysis completes.";
    else msg = "No annotated video was produced for this job.";
    if (withFrame) {
      const name = withFrame.peak_keyframe || withFrame.alert_keyframe || withFrame.keyframe;
      el.innerHTML = `<header class="panel-head"><h2>Key frame preview</h2><span class="muted small">${esc(clsLabel(withFrame.class_name))} \u00b7 peak ${fmtConf(withFrame.peak_confidence)}</span></header>` +
        `<a href="${esc(fileUrl(j.id, name))}" target="_blank" rel="noopener"><img class="player" alt="Annotated key frame of the highest-confidence event" src="${esc(fileUrl(j.id, name))}"></a><p class="muted small">${esc(msg)}</p>`;
    } else {
      el.innerHTML = `<header class="panel-head"><h2>Annotated output</h2></header><div class="media-empty">${icon("video")}<span>${esc(msg)}</span></div>`;
    }
  }
  function renderEvents(j) {
    const evs = state.detail.events;
    const hasVideo = !!(j.summary && j.summary.annotated_video && (j.summary.annotated_video_codec || "avc1") === "avc1");
    const fires = evs.filter((e) => e.class_name === "fire").length, smokes = evs.filter((e) => e.class_name === "smoke").length;
    $("job-events-count").textContent = evs.length ? `${evs.length} event${evs.length === 1 ? "" : "s"} \u00b7 ${fires} fire \u00b7 ${smokes} smoke` : "";
    const lastEnd = evs.reduce((mx, e) => Math.max(mx, e.end_s ?? e.last_seen_s ?? 0), 0);
    const total = Math.max((j.meta && j.meta.duration_s) || 0, j.video_time_s || 0, lastEnd);
    if (evs.length && total > 0) {
      const seg = (e) => {
        const end = e.end_s ?? e.last_seen_s ?? e.start_s;
        const left = (e.start_s / total) * 100, width = Math.max(((end - e.start_s) / total) * 100, 0.4);
        return `<button type="button" class="seg-ev ${clsKey(e.class_name)} ${esc(e.status)}" style="left:${left.toFixed(3)}%;width:${width.toFixed(3)}%" data-seek="${e.start_s}" data-event="${esc(e.event_id)}"` +
          ` aria-label="${esc(clsLabel(e.class_name))} event ${fmtClock(e.start_s)} to ${fmtClock(end)}, peak confidence ${fmtConf(e.peak_confidence)}" title="${esc(clsLabel(e.class_name))} ${fmtClock(e.start_s)}\u2013${fmtClock(end)} \u00b7 peak ${fmtConf(e.peak_confidence)}"></button>`;
      };
      setHTML($("job-timeline"), `<div class="timeline-legend"><span class="l-smoke">Smoke</span><span class="l-fire">Fire</span><span>${hasVideo ? "Click an event to jump to it in the video" : "Event positions in the video"}</span></div>` +
        `<div class="timeline" role="group" aria-label="Event timeline"><div class="lane smoke">${evs.filter((e) => e.class_name === "smoke").map(seg).join("")}</div>` +
        `<div class="lane fire">${evs.filter((e) => e.class_name !== "smoke").map(seg).join("")}</div></div>` +
        `<div class="timeline-scale"><span>0:00</span><span>${fmtClock(total / 2)}</span><span>${fmtClock(total)}${j.kind === "stream" || !(j.meta && j.meta.duration_s) ? " analysed" : ""}</span></div>`);
    } else setHTML($("job-timeline"), "");
    const statusLabel = { active: "Ongoing", resolved: "Cleared", interrupted: "Interrupted", discarded: "Discarded", candidate: "Candidate" };
    const endedBy = { gap: "cleared: no qualifying detection for the clearance period", end_of_input: "the recorded video ended",
      stopped: "analysis was stopped while the incident was active", error: "analysis failed while the incident was active",
      stream_lost: "the stream was lost while the incident was active", stream_ended: "stream monitoring ended while the incident was active",
      server_restart: "the server stopped while the incident was active" };
    setHTML(document.querySelector("#job-events tbody"), evs.map((e) => {
      const end = e.end_s ?? e.last_seen_s;
      const img = (name, label) => name ? `<a href="${esc(fileUrl(j.id, name))}" target="_blank" rel="noopener" aria-label="Open ${label} frame"><img class="thumb" loading="lazy" alt="${label} frame" src="${esc(fileUrl(j.id, name))}"><span>${label}</span></a>` : "";
      const thumbs = [img(e.alert_keyframe || e.keyframe, "alert"), img(e.peak_keyframe, "peak")].filter(Boolean).join("");
      const seekBtn = hasVideo ? `<button type="button" class="icon-btn" data-seek="${e.start_s}" aria-label="Play from ${fmtClock(e.start_s)}">${icon("play")}</button>` : "";
      const label = e.status === "resolved" && e.ended_by === "end_of_input" ? "Video ended" : statusLabel[e.status] || e.status;
      return `<tr id="ev-${esc(e.event_id)}"><td>${detBadge(e.class_name)}<div class="muted small mono">${esc(e.event_id)}</div></td>` +
        `<td><span class="pill ${esc(e.status)}" title="${esc(endedBy[e.ended_by] || "")}">${esc(label)}</span>` +
        `${e.alert_suppressed ? `<div class="muted small">alert suppressed (cooldown)</div>` : ""}</td>` +
        `<td class="mono">${seekBtn}${fmtClock(e.start_s)}</td><td class="mono">${e.alert_s !== null && e.alert_s !== undefined ? fmtClock(e.alert_s) : "\u2013"}</td>` +
        `<td class="mono">${e.end_s !== null && e.end_s !== undefined ? fmtClock(e.end_s) : "ongoing"}</td><td>${end !== undefined ? fmtSpan(end - e.start_s) : "\u2013"}</td>` +
        `<td class="num">${esc(e.hit_frames)}</td><td class="mono">${fmtConf(e.peak_confidence)} / ${fmtConf(e.mean_confidence)}</td>` +
        `<td>${thumbs ? `<div class="thumbs">${thumbs}</div>` : `<span class="muted">\u2013</span>`}</td></tr>`;
    }).join(""));
    const em = $("job-events-empty");
    show(em, !evs.length);
    setHTML(em, isActive(j) ? `${icon("refresh")}<strong>No confirmed events so far</strong><span>Events appear here while the analysis runs.</span>`
      : `${icon("check")}<strong>No events were confirmed</strong><span>The model did not report enough consecutive detections to confirm a fire or smoke event.</span>`);
  }
  function renderDets() {
    const d = state.detail;
    if (!d.id) return;
    const shortId = (eid) => eid.slice(eid.lastIndexOf("-") + 1);
    setHTML(document.querySelector("#job-dets tbody"), d.dets.map((it) => {
      const chips = it.detections.map((x) => {
        const low = x.qualifying === false;
        const tip = `box ${x.bbox.map((v) => Math.round(v)).join(", ")}${low ? " \u00b7 below the event threshold" : ""}${x.event_id ? ` \u00b7 incident ${x.event_id}` : ""}`;
        return `<span class="det ${clsKey(x.class_name)}${low ? " low" : ""}" title="${esc(tip)}">${esc(x.class_name)} ${fmtConf(x.confidence)}</span>`;
      }).join(" ");
      const incidents = [...new Set(it.detections.map((x) => x.event_id).filter(Boolean))];
      const inc = incidents.length
        ? incidents.map((e) => `<button type="button" class="link-btn mono" data-incident="${esc(e)}" title="Show incident ${esc(e)}">${esc(shortId(e))}</button>`).join(" ")
        : `<span class="muted">\u2013</span>`;
      const rec = it.ts ? `<span title="${esc(fmtDate(it.ts))}">${esc(new Date(it.ts).toLocaleTimeString())}</span>` : `<span class="muted">\u2013</span>`;
      return `<tr><td class="num">${esc(it.frame)}</td><td class="mono">${fmtClock(it.time_s)}</td><td class="when">${rec}</td><td>${chips}</td><td>${inc}</td></tr>`;
    }).join(""));
    const live = d.job && isActive(d.job) ? `<span class="pill running">live</span> ` : "";
    setHTML($("job-dets-count"), d.detTotal ? `${live}${esc(plural(d.detTotal, "positive frame"))} \u00b7 showing newest ${esc(d.dets.length)}` : live);
    $("job-dets-json").href = withToken(`/api/jobs/${d.id}/detections`);
    show($("job-dets-more"), !!d.detHasMore && d.dets.length < d.detTotal);
    if (!d.dets.length && d.job) setHTML(document.querySelector("#job-dets tbody"), `<tr><td colspan="5" class="muted">No analysed frame contains a detection${isActive(d.job) ? " yet" : ""}.</td></tr>`);
  }
  function seek(t) {
    const v = $("player");
    if (!v) return;
    v.currentTime = Math.max(0, Number(t) - 0.5);
    v.play().catch(() => { /* autoplay may be blocked; position is still set */ });
    v.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  // ------------------------------------------------------------------ router
  function parseRoute() {
    const h = location.hash.replace(/^#/, "");
    const m = h.match(/^job\/([0-9a-f]{16})$/);
    if (m) return { view: "job", id: m[1] };
    return { view: VIEWS[h] && h !== "job" ? h : "overview", id: null };
  }
  function applyRoute(focus) {
    const r = parseRoute();
    state.route = r;
    document.querySelectorAll(".view").forEach((v) => { v.hidden = v.dataset.view !== r.view; });
    document.querySelectorAll(".nav a").forEach((a) => {
      if (a.dataset.nav === r.view) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    const [title, sub] = VIEWS[r.view];
    $("page-title").textContent = title;
    $("page-sub").textContent = sub;
    document.title = `${title} \u00b7 FireWatch`;
    if (r.view === "job") loadDetail(r.id, true);
    if (r.view === "analysis" && !state.videosLoaded) refreshVideos();
    render();
    if (focus) $("main").focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }
  window.addEventListener("hashchange", () => applyRoute(true));

  // ------------------------------------------------------------------ events
  document.addEventListener("click", (ev) => {
    const cancel = ev.target.closest("[data-cancel]");
    if (cancel) {
      ev.preventDefault(); ev.stopPropagation();
      const label = cancel.dataset.kind === "stream" ? "stream" : "job";
      if (label === "job" && !confirm("Cancel this analysis? Results obtained so far are kept.")) return;
      cancelJob(cancel.dataset.cancel, label);
      return;
    }
    const incEl = ev.target.closest("[data-incident]");
    if (incEl) {
      const row = $(`ev-${incEl.dataset.incident}`);
      if (row) { row.scrollIntoView({ block: "center", behavior: "smooth" }); row.style.outline = "1px solid var(--info)"; setTimeout(() => { row.style.outline = ""; }, 1600); }
      return;
    }
    const seekEl = ev.target.closest("[data-seek]");
    if (seekEl) {
      if ($("player")) seek(seekEl.dataset.seek);
      if (seekEl.dataset.event) {
        const row = $(`ev-${seekEl.dataset.event}`);
        if (row) { row.scrollIntoView({ block: "center", behavior: "smooth" }); row.style.outline = "1px solid var(--info)"; setTimeout(() => { row.style.outline = ""; }, 1600); }
      }
      return;
    }
    const opt = ev.target.closest("[data-video]");
    if (opt) { state.selectedVideo = opt.dataset.video; inlineMsg("analyse-msg", "", ""); renderVideos(); return; }
    const row = ev.target.closest("tr[data-href]");
    if (row && !ev.target.closest("a, button")) { location.hash = row.dataset.href; return; }
    const act = ev.target.closest("[data-action]");
    if (!act) return;
    switch (act.dataset.action) {
      case "dismiss-banner": banner(""); break;
      case "refresh-videos": refreshVideos(); break;
      case "analyse-selected": submitVideo(); break;
      case "upload": uploadVideo(); break;
      case "clear-file": state.file = null; $("upload-file").value = ""; inlineMsg("upload-msg", "", ""); show($("upload-progress"), false); renderUpload(); break;
      case "more-dets": loadMoreDets(); break;
      case "open-token": openTokenDialog(); break;
      case "close-token": state.tokenDismissed = true; $("token-dialog").close(); break;
      default: break;
    }
  });
  $("video-list").addEventListener("dblclick", (ev) => { const o = ev.target.closest("[data-video]"); if (o) { state.selectedVideo = o.dataset.video; submitVideo(); } });
  $("video-list").addEventListener("keydown", (ev) => {
    if (ev.key !== "ArrowDown" && ev.key !== "ArrowUp") return;
    const opts = [...$("video-list").querySelectorAll("[data-video]")];
    if (!opts.length) return;
    ev.preventDefault();
    const i = opts.indexOf(document.activeElement);
    const next = opts[Math.min(opts.length - 1, Math.max(0, i + (ev.key === "ArrowDown" ? 1 : -1)))] || opts[0];
    next.focus();
  });
  $("video-filter").addEventListener("input", renderVideos);
  $("upload-file").addEventListener("change", (ev) => selectFile(ev.target.files[0]));
  $("upload-autostart").addEventListener("change", renderUpload);
  const dz = $("dropzone");
  ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (ev) => { ev.preventDefault(); if (!state.uploading) dz.classList.add("drag"); }));
  ["dragleave", "dragend"].forEach((t) => dz.addEventListener(t, () => dz.classList.remove("drag")));
  dz.addEventListener("drop", (ev) => {
    ev.preventDefault(); dz.classList.remove("drag");
    if (state.uploading) return;
    const files = ev.dataTransfer && ev.dataTransfer.files;
    if (files && files.length > 1) inlineMsg("upload-msg", "info", "Only one file can be uploaded at a time; the first file was selected.");
    if (files && files.length) selectFile(files[0]);
  });
  window.addEventListener("dragover", (ev) => ev.preventDefault());  // dropping outside the zone must not navigate away
  window.addEventListener("drop", (ev) => ev.preventDefault());
  $("job-filter").addEventListener("click", (ev) => { const b = ev.target.closest("[data-filter]"); if (b) { state.jobFilter = b.dataset.filter; renderJobsTable(); } });
  $("alert-class").addEventListener("click", (ev) => { const b = ev.target.closest("[data-cls]"); if (b) { state.alertFilter.cls = b.dataset.cls; renderAlerts(); } });
  $("alert-source").addEventListener("change", (ev) => { state.alertFilter.source = ev.target.value; renderAlerts(); });
  $("alert-minconf").addEventListener("change", (ev) => { state.alertFilter.minConf = Number(ev.target.value); renderAlerts(); });
  $("alert-sort").addEventListener("change", (ev) => { state.alertFilter.sort = ev.target.value; renderAlerts(); });
  $("stream-form").addEventListener("submit", startStream);
  $("stream-duration").addEventListener("change", () => { renderStreams(); if ($("stream-duration").value === "custom") $("stream-custom").focus(); });
  ["stream-url", "stream-name", "stream-custom"].forEach((id) => $(id).addEventListener("input", () => { if ($(id).getAttribute("aria-invalid") === "true") validateStream(); }));
  $("token-dialog").addEventListener("cancel", () => { state.tokenDismissed = true; });
  document.addEventListener("visibilitychange", () => { if (!document.hidden) tick(true); });

  // ------------------------------------------------------------------ polling
  async function tick(force = false) {
    if (state.ticking) return;  // never overlap polls
    state.ticking = true;
    clearTimeout(state.timer);
    try {
      await refreshHealth();
      if (state.connection === "online") {
        await refreshConfig();
        await refreshJobs();
        if (force || state.tickCount % ALERT_EVERY === 0 || state.route.view === "alerts") await refreshAlerts();
        if (state.route.view === "job" && state.route.id) await loadDetail(state.route.id);
        if (state.route.view === "analysis" && state.tickCount % 8 === 0) await refreshVideos();
      }
      state.tickCount += 1;
      render();
    } finally {
      state.ticking = false;
      state.timer = setTimeout(tick, document.hidden ? POLL_HIDDEN_MS : POLL_MS);
    }
  }

  applyRoute(false);
  tick(true);
})();
