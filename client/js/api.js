/**
 * @fileoverview Shared backend connectivity, health polling, and FastAPI error formatting
 * exposed at `window.VisionAPI`.
 */
(function (global) {
  const STORAGE_KEY = "vision_agent_api_base";

  /**
   * Resolve the default FastAPI base URL from `?api=` query param or current origin host.
   *
   * @returns {string} Sanitized backend base URL without trailing slash.
   */
  function _queryApiOverride() {
    const raw = new URLSearchParams(location.search).get("api");
    return raw ? raw.trim().replace(/\/+$/, "") : "";
  }

  function defaultApiBase() {
    const queryOverride = _queryApiOverride();
    if (queryOverride) return queryOverride;
    if (location.pathname.startsWith("/ui")) {
      return location.origin.replace(/\/+$/, "");
    }
    const proto = location.protocol === "https:" ? "https:" : "http:";
    const host = location.hostname || "127.0.0.1";
    return `${proto}//${host}:8000`;
  }

  /**
   * Read the active backend base URL (`?api=` query param takes precedence and persists across pages).
   *
   * @returns {string} Active API origin without trailing slash.
   */
  function getApiBase() {
    const queryOverride = _queryApiOverride();
    if (queryOverride) {
      localStorage.setItem(STORAGE_KEY, queryOverride);
      return queryOverride;
    }
    const saved = localStorage.getItem(STORAGE_KEY);
    return (saved || defaultApiBase()).replace(/\/+$/, "");
  }

  /**
   * Persist a custom backend base URL in `localStorage` (or clear it when empty).
   *
   * @param {string} url Candidate API URL.
   * @returns {string} Resulting active API base URL.
   */
  function setApiBase(url) {
    const cleaned = String(url || "").trim().replace(/\/+$/, "");
    if (cleaned) {
      localStorage.setItem(STORAGE_KEY, cleaned);
    } else {
      localStorage.removeItem(STORAGE_KEY);
    }
    return getApiBase();
  }

  /**
   * Convert the configured HTTP backend URL to a WebSocket endpoint.
   *
   * @param {string} path WebSocket path (for example `"/camera/ws"`).
   * @param {URLSearchParams|string} [params] Additional query string parameters.
   * @returns {string} Complete `ws://` or `wss://` endpoint URL.
   */
  function buildWsUrl(path, params) {
    const base = getApiBase();
    const wsBase = base.replace(/^http:/i, "ws:").replace(/^https:/i, "wss:");
    const effectiveParams = params instanceof URLSearchParams
      ? new URLSearchParams(params.toString())
      : new URLSearchParams(params || "");
    const qs = effectiveParams.toString();
    return qs ? `${wsBase}${path}?${qs}` : `${wsBase}${path}`;
  }

  /**
   * Escape HTML special characters before interpolating backend strings into DOM markup.
   *
   * @param {*} text Raw value to sanitize.
   * @returns {string} HTML-escaped string.
   */
  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /**
   * Format structured FastAPI `detail` payloads (string, 422 array, or object) for display.
   *
   * @param {number} status HTTP status code.
   * @param {*} data Parsed JSON error payload, if available.
   * @param {string} [fallbackRaw] Raw response text fallback.
   * @returns {string} Human-readable error message.
   */
  function formatFastApiError(status, data, fallbackRaw) {
    if (!data || typeof data !== "object") {
      return `HTTP ${status}: ${String(fallbackRaw || "").slice(0, 300)}`;
    }
    const detail = data.detail;
    let message;
    if (typeof detail === "string") {
      message = detail;
    } else if (Array.isArray(detail)) {
      message = detail.map(item => {
        const loc = Array.isArray(item.loc) ? item.loc.join(" → ") : "request";
        return `${loc}: ${item.msg || JSON.stringify(item)}`;
      }).join("\n");
    } else if (detail && typeof detail === "object") {
      message = JSON.stringify(detail, null, 2);
    } else {
      message = JSON.stringify(data);
    }
    return `API returned HTTP ${status}: ${message}`;
  }

  /**
   * Poll `/health` and `/models/status` to update compute (CPU/GPU) indicators
   * across the topbar pill and hardware strip badges.
   *
   * @param {HTMLElement|null} statusPillEl Navbar status button element.
   * @param {HTMLElement|null} [hardwareStripEl] Optional hardware badges container.
   * @returns {Promise<Object|null>} Parsed `/models/status` JSON payload, or `null` when offline.
   */
  async function checkBackendHealth(statusPillEl, hardwareStripEl) {
    const base = getApiBase();
    if (statusPillEl) {
      statusPillEl.innerHTML = `<span class="dot"></span><span>Connecting...</span>`;
      statusPillEl.className = "status-pill";
    }
    try {
      const [healthRes, modelsRes] = await Promise.all([
        fetch(`${base}/health`),
        fetch(`${base}/models/status`),
      ]);
      if (!healthRes.ok) throw new Error(`HTTP ${healthRes.status}`);
      const models = modelsRes.ok ? await modelsRes.json() : null;
      const computeTag = models
        ? (models.gpu_available ? "GPU" : "CPU")
        : "Online";
      const statusText = `${computeTag} · Online`;

      if (statusPillEl) {
        statusPillEl.innerHTML = `<span class="dot"></span><span>${escapeHtml(statusText)}</span>`;
        statusPillEl.className = "status-pill ok";
        if (models && models.gpu_available && models.gpu_name) {
          statusPillEl.title = `Using GPU (${models.gpu_name})`;
        } else {
          statusPillEl.title = `Using ${computeTag}`;
        }
      }

      if (hardwareStripEl && models) {
        const computeText = models.gpu_available
          ? (models.gpu_name ? `GPU (${models.gpu_name})` : "GPU")
          : "CPU";
        const pills = [
          ["Compute", computeText, models.gpu_available ? "ok" : "muted"],
          ["Florence-2", models.florence_enabled ? "ready" : "off", models.florence_enabled ? "ok" : "muted"],
          ["Grounding DINO", models.grounding_dino_enabled ? "ready" : "off", models.grounding_dino_enabled ? "ok" : "muted"],
          ["RT-DETR", models.rt_detr_enabled ? "ready" : "off", models.rt_detr_enabled ? "ok" : "muted"],
        ];
        hardwareStripEl.innerHTML = pills.map(([k, v, cls]) =>
          `<span class="badge ${escapeHtml(cls)}">${escapeHtml(k)}: ${escapeHtml(String(v))}</span>`
        ).join("");
      }
      return models;
    } catch {
      if (statusPillEl) {
        statusPillEl.innerHTML = `<span class="dot"></span><span>Offline</span>`;
        statusPillEl.className = "status-pill offline";
      }
      if (hardwareStripEl) {
        hardwareStripEl.innerHTML = `<span class="badge missing">Server unreachable at ${escapeHtml(base)}</span>`;
      }
      return null;
    }
  }

  /**
   * Wire the navbar API status pill, settings popover, Enter-key save, and initial health check.
   *
   * @param {HTMLElement|null} statusPillEl Status pill button.
   * @param {HTMLElement|null} popoverEl Settings popover container.
   * @param {HTMLInputElement|null} inputEl Backend URL input element.
   * @param {HTMLButtonElement|null} saveBtnEl Save & reconnect button.
   * @param {HTMLElement|null} [hardwareStripEl] Optional runtime status strip container.
   * @returns {void}
   */
  function wireApiBar(statusPillEl, popoverEl, inputEl, saveBtnEl, hardwareStripEl) {
    if (inputEl) inputEl.value = getApiBase();
    if (statusPillEl && popoverEl) {
      statusPillEl.addEventListener("click", () => {
        popoverEl.classList.toggle("open");
      });
      document.addEventListener("click", event => {
        if (!statusPillEl.contains(event.target) && !popoverEl.contains(event.target)) {
          popoverEl.classList.remove("open");
        }
      });
    }
    const apply = () => {
      if (inputEl) {
        setApiBase(inputEl.value);
        inputEl.value = getApiBase();
      }
      if (popoverEl) popoverEl.classList.remove("open");
      checkBackendHealth(statusPillEl, hardwareStripEl);
    };
    if (saveBtnEl) saveBtnEl.addEventListener("click", apply);
    if (inputEl) {
      inputEl.addEventListener("keydown", e => {
        if (e.key === "Enter") apply();
      });
    }
    checkBackendHealth(statusPillEl, hardwareStripEl);
  }

  global.VisionAPI = {
    getApiBase,
    setApiBase,
    buildWsUrl,
    formatFastApiError,
    checkBackendHealth,
    wireApiBar,
    escapeHtml,
  };
})(window);
