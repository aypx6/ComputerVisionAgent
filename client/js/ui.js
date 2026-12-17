/**
 * @fileoverview Shared side-panel result renderer exposed at `window.VisionUI`.
 *
 * Renders target match cards, interactive Detected Objects selection buttons (`Point ->` /
 * `Point All` / `Clear`), scene summaries, and raw JSON output.
 */
(function (global) {
  const { escapeHtml } = global.VisionAPI;

  /**
   * Render all side-panel output containers for a `/detect` or `/camera/ws` response.
   *
   * @param {Object} elements DOM references `{ targetsEl, detectionsEl, sceneEl, rawEl }`.
   * @param {Object|null} data Normalized vision response payload.
   * @param {Object} [options] Interactive selection state and callbacks.
   * @param {Set<number>} [options.selectedIndices] Selected detection indices.
   * @param {Set<string>} [options.selectedLabels] Selected lowercase labels for live streams.
   * @param {boolean} [options.showAll=false] Whether all open detections are currently shown.
   * @param {Object|null} [options.streamStats] Optional live stream FPS/latency summary.
   * @param {Function} [options.onSelectDetection] Callback `(idx, detection)` when an object is clicked.
   * @param {Function} [options.onClearSelection] Callback to reset selection/prompt.
   * @param {Function} [options.onPointAll] Callback to display callouts for every detection.
   * @returns {void}
   */
  function renderResultsPanel(elements, data, options = {}) {
    const { targetsEl, detectionsEl, sceneEl, rawEl } = elements;
    const selectedIndices = options.selectedIndices instanceof Set ? options.selectedIndices : new Set();
    const selectedLabels = options.selectedLabels instanceof Set ? options.selectedLabels : new Set();
    const showAll = Boolean(options.showAll);
    const onSelectDetection = typeof options.onSelectDetection === "function" ? options.onSelectDetection : null;
    const onClearSelection = typeof options.onClearSelection === "function" ? options.onClearSelection : null;
    const onPointAll = typeof options.onPointAll === "function" ? options.onPointAll : null;

    if (rawEl) {
      rawEl.textContent = JSON.stringify(data, null, 2);
    }

    if (sceneEl) {
      const sceneText = data && data.scene && data.scene.description
        ? data.scene.description
        : "No scene summary.";
      const timings = data && data.timings_ms ? data.timings_ms : null;
      const timingTag = timings && timings.total_ms != null
        ? `${Math.round(timings.total_ms)} ms`
        : "";
      const detCount = (data && Array.isArray(data.detections)) ? data.detections.length : 0;
      const countTag = `${detCount} object${detCount === 1 ? "" : "s"}`;
      const computeTarget = (data && data.compute && data.compute.compute_target)
        ? data.compute.compute_target
        : "";
      const computeLabel = computeTarget === "local_gpu"
        ? "Local GPU"
        : (computeTarget === "local_cpu" ? "CPU" : "");
      const streamStats = options && options.streamStats ? options.streamStats : null;
      if (streamStats && Number.isFinite(streamStats.analysisFps) && streamStats.analysisFps > 0) {
        const fpsLabel = `${streamStats.analysisFps.toFixed(1)} FPS analyzing`;
        const aiPart = streamStats.aiFps > 0 ? ` · AI ${streamStats.aiFps.toFixed(1)} FPS` : "";
        const latPart = Number.isFinite(streamStats.latencyMs) ? ` · ${streamStats.latencyMs} ms` : "";
        const compPart = computeLabel ? ` · ${computeLabel}` : "";
        const extraMeta = `${countTag}${aiPart}${latPart}${compPart}`;
        sceneEl.innerHTML =
          `<div>${escapeHtml(sceneText)}</div>` +
          `<div class="scene-metrics"><span class="badge ok">${escapeHtml(fpsLabel)}</span><span class="meta">${escapeHtml(extraMeta)}</span></div>`;
      } else {
        const parts = [countTag, timingTag, computeLabel].filter(Boolean);
        sceneEl.innerHTML = `<div>${escapeHtml(sceneText)}</div><div class="meta" style="margin-top:4px;">${escapeHtml(parts.join(" · "))}</div>`;
      }
    }

    if (targetsEl) {
      const results = (data && Array.isArray(data.target_results)) ? data.target_results : [];
      if (!results.length) {
        targetsEl.innerHTML = `<p class="empty-note">Open-vocabulary analysis (or type a list/sentence above).</p>`;
      } else {
        targetsEl.innerHTML = results.map(item => {
          const cls = item.found ? "is-found" : "is-missing";
          const badgeCls = item.found ? "found" : "missing";
          const conf = item.best_confidence == null ? "" : ` · ${(item.best_confidence * 100).toFixed(0)}%`;
          const spatial = item.best_spatial
            ? `${item.best_spatial.direction} · center (${item.best_spatial.center.x}, ${item.best_spatial.center.y})`
            : "Not localized in frame";
          return `
            <div class="target-card ${cls}">
              <div>
                <strong>${escapeHtml(item.target)}</strong>
                <div class="meta">${escapeHtml(spatial)}</div>
              </div>
              <div class="row" style="gap:6px;">
                <span class="badge ${badgeCls}">${item.found ? `FOUND ×${item.count}${escapeHtml(conf)}` : "NOT FOUND"}</span>
              </div>
            </div>
          `;
        }).join("");
      }
    }

    if (detectionsEl) {
      const detections = (data && Array.isArray(data.detections)) ? data.detections : [];
      if (!detections.length) {
        detectionsEl.innerHTML = `<p class="empty-note">No objects localized.</p>`;
        detectionsEl.onclick = null;
        return;
      }

      const activeTargets = (data && Array.isArray(data.targets)) ? data.targets : [];
      const hasSelection = selectedIndices.size > 0 || selectedLabels.size > 0;
      let barStatus = "Choose an object below to point to it";
      if (hasSelection) {
        const count = selectedIndices.size || selectedLabels.size;
        barStatus = `Pointing at ${count} chosen selection(s)`;
      } else if (showAll) {
        barStatus = `Pointing at all ${detections.length} objects`;
      } else if (activeTargets.length) {
        barStatus = "Pointing at prompted target(s)";
      }

      const headerHtml = onSelectDetection
        ? `
          <div class="selection-bar">
            <span class="meta">${escapeHtml(barStatus)}</span>
            <div class="row" style="gap:6px;">
              ${!showAll && onPointAll ? `<button type="button" class="chip" data-point-all="true">Point All</button>` : ""}
              ${(hasSelection || showAll || activeTargets.length) && onClearSelection
                ? `<button type="button" class="chip" data-clear-selection="true">Clear</button>`
                : ""}
            </div>
          </div>
        `
        : "";

      const itemsHtml = detections.map((d, idx) => {
        const normLabel = String(d.label || "").trim().toLowerCase();
        const isSelected = selectedIndices.has(idx) || selectedLabels.has(normLabel);
        const isTarget = Boolean(d.is_target_match) || isSelected;
        const conf = d.confidence == null ? "proposal" : `${(d.confidence * 100).toFixed(0)}%`;
        const dir = d.spatial ? `${d.spatial.direction}` : "—";
        const pointerTag = isSelected
          ? `<span class="badge found">Pointing</span>`
          : (onSelectDetection ? `<span class="meta">Point →</span>` : "");
        return `
          <button type="button" class="detection-item ${isTarget ? "is-target" : ""} ${isSelected ? "is-selected" : ""}" data-detection-index="${idx}">
            <div>
              <strong>${escapeHtml(d.label)}</strong>
              <div class="meta">${escapeHtml(dir)}</div>
            </div>
            <div class="row" style="gap:6px;">
              ${pointerTag}
              <span class="badge ${isTarget ? "found" : "ok"}">${escapeHtml(conf)}</span>
            </div>
          </button>
        `;
      }).join("");

      detectionsEl.innerHTML = headerHtml + itemsHtml;
      detectionsEl.onclick = event => {
        const pointAllBtn = event.target.closest("[data-point-all]");
        if (pointAllBtn) {
          if (onPointAll) onPointAll();
          return;
        }
        const clearBtn = event.target.closest("[data-clear-selection]");
        if (clearBtn) {
          if (onClearSelection) onClearSelection();
          return;
        }
        const itemBtn = event.target.closest("[data-detection-index]");
        if (!itemBtn || !onSelectDetection) return;
        const idx = Number(itemBtn.getAttribute("data-detection-index"));
        if (Number.isInteger(idx) && detections[idx]) {
          onSelectDetection(idx, detections[idx]);
        }
      };
    }
  }

  /**
   * Bind quick-prompt preset chip buttons to populate an input and optionally apply changes.
   *
   * @param {HTMLElement|null} containerEl Chip container element.
   * @param {HTMLInputElement|null} inputEl Target query input element.
   * @param {Function} [onSelected] Optional callback invoked with selected target text.
   * @returns {void}
   */
  function wirePresetChips(containerEl, inputEl, onSelected) {
    if (!containerEl || !inputEl) return;
    containerEl.addEventListener("click", event => {
      const btn = event.target.closest("[data-target]");
      if (!btn) return;
      inputEl.value = btn.getAttribute("data-target") || "";
      if (typeof onSelected === "function") onSelected(inputEl.value);
    });
  }

  global.VisionUI = {
    renderResultsPanel,
    wirePresetChips,
  };
})(window);
