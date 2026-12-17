const STORAGE_KEY = "cva_studio_api_base";

export function getApiBase() {
  const q = new URLSearchParams(window.location.search).get("api");
  if (q && q.trim()) {
    const clean = q.trim().replace(/\/+$/, "");
    localStorage.setItem(STORAGE_KEY, clean);
    return clean;
  }
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved && saved.trim()) return saved.trim().replace(/\/+$/, "");
  if (window.location.pathname.startsWith("/ui")) {
    return window.location.origin.replace(/\/+$/, "");
  }
  return "";
}

export function setApiBase(url) {
  const clean = String(url || "").trim().replace(/\/+$/, "");
  if (clean) {
    localStorage.setItem(STORAGE_KEY, clean);
  } else {
    localStorage.removeItem(STORAGE_KEY);
  }
  return getApiBase();
}

export function buildWsUrl(path, params) {
  const base = getApiBase();
  let wsBase;
  if (base) {
    wsBase = base.replace(/^http:/i, "ws:").replace(/^https:/i, "wss:");
  } else {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    wsBase = `${proto}//${window.location.host}`;
  }
  const qs = params instanceof URLSearchParams ? params.toString() : String(params || "");
  return qs ? `${wsBase}${path}?${qs}` : `${wsBase}${path}`;
}

export function formatFastApiError(status, data, fallbackRaw = "") {
  if (!data || typeof data !== "object") {
    return `HTTP ${status}: ${String(fallbackRaw || "").slice(0, 300)}`;
  }
  const detail = data.detail;
  if (typeof detail === "string") return `API HTTP ${status}: ${detail}`;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        const loc = Array.isArray(item.loc) ? item.loc.join(" -> ") : "request";
        return `${loc}: ${item.msg || JSON.stringify(item)}`;
      })
      .join("\n");
  }
  return `API HTTP ${status}: ${JSON.stringify(detail ?? data)}`;
}

export async function fetchBackendStatus() {
  const base = getApiBase();
  const [healthRes, modelsRes] = await Promise.all([
    fetch(`${base}/health`),
    fetch(`${base}/models/status`),
  ]);
  if (!healthRes.ok) throw new Error(`Health check HTTP ${healthRes.status}`);
  const models = modelsRes.ok ? await modelsRes.json() : null;
  return { online: true, models };
}

async function readErrorAndThrow(res) {
  const raw = await res.text();
  let data = null;
  try {
    data = JSON.parse(raw);
  } catch {
    data = null;
  }
  throw new Error(formatFastApiError(res.status, data, raw));
}

async function fetchJson(url, options) {
  const res = await fetch(url, options);
  const raw = await res.text();
  let data = null;
  try {
    data = JSON.parse(raw);
  } catch {
    if (!res.ok) throw new Error(formatFastApiError(res.status, null, raw));
    throw new Error(`Non-JSON response (HTTP ${res.status})`);
  }
  if (!res.ok) throw new Error(formatFastApiError(res.status, data, raw));
  return data;
}

function buildDetectForm(file, { profile = "comprehensive", query = "", tiling = false }) {
  const form = new FormData();
  form.append("file", file);
  form.append("profile", profile);
  if (query && query.trim()) form.append("query", query.trim());
  if (tiling) form.append("tiling", "true");
  return form;
}

export async function warmupBackendModels() {
  return fetchJson(`${getApiBase()}/warmup`, { method: "POST" });
}

export async function detectStaticImage(file, options) {
  return fetchJson(`${getApiBase()}/detect`, {
    method: "POST",
    body: buildDetectForm(file, options),
  });
}

export async function fetchAnnotatedJpegBlob(file, options) {
  const res = await fetch(`${getApiBase()}/detect/annotated`, {
    method: "POST",
    body: buildDetectForm(file, options),
  });
  if (!res.ok) await readErrorAndThrow(res);
  return res.blob();
}
