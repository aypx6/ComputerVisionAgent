/**
 * @fileoverview Controller for the Image Analyzer page (`image_test.html`).
 *
 * Loads a local JPEG/PNG/WebP image onto `<canvas>`, submits multipart uploads to
 * `POST /detect`, draws leader-line overlays, and supports interactive object selection.
 */
(function () {
  const { getApiBase, formatFastApiError, wireApiBar } = window.VisionAPI;
  const { renderResultsPanel, wirePresetChips } = window.VisionUI;

  const fileInput = document.getElementById("imageFile");
  const fileNameLabel = document.getElementById("fileName");
  const targetInput = document.getElementById("targetQuery");
  const clearTargetBtn = document.getElementById("clearTarget");
  const profileSelect = document.getElementById("profile");
  const detectBtn = document.getElementById("detectButton");
  const statusBadge = document.getElementById("statusBadge");
  const previewStage = document.getElementById("previewStage");
  const previewPlaceholder = document.getElementById("previewPlaceholder");
  const canvas = document.getElementById("preview");
  const ctx = canvas.getContext("2d");

  const resultsEls = {
    targetsEl: document.getElementById("targetResults"),
    detectionsEl: document.getElementById("detectionsList"),
    sceneEl: document.getElementById("sceneSummary"),
    rawEl: document.getElementById("result"),
  };

  let loadedImage = null;
  let lastData = null;
  let lastStatusSummary = { text: "Ready", state: "muted" };
  let showAll = false;
  const selectedIndices = new Set();

  wireApiBar(
    document.getElementById("apiStatusPill"),
    document.getElementById("apiPopover"),
    document.getElementById("apiBase"),
    document.getElementById("saveApi")
  );
  wirePresetChips(document.getElementById("presetChips"), targetInput);

  /**
   * Update the analyzer status pill text and semantic badge style.
   *
   * @param {string} text Status message text.
   * @param {string} [state=""] Optional badge modifier (`ok`, `found`, `missing`, `muted`).
   * @returns {void}
   */
  function setStatus(text, state = "") {
    statusBadge.textContent = text;
    statusBadge.className = state ? `badge ${state}` : "badge";
  }

  /**
   * Redraw the uploaded image, canvas leader-line overlay, and side-panel result cards.
   *
   * @returns {void}
   */
  function renderCurrentView() {
    if (!loadedImage || !lastData) return;
    ctx.drawImage(loadedImage, 0, 0, canvas.width, canvas.height);
    drawDetectionsOverlay(ctx, canvas.width, canvas.height, lastData, {
      selectedIndices,
      showAll,
    });
    renderResultsPanel(resultsEls, lastData, {
      selectedIndices,
      showAll,
      onSelectDetection: idx => {
        showAll = false;
        if (selectedIndices.has(idx)) {
          selectedIndices.delete(idx);
        } else {
          selectedIndices.add(idx);
        }
        if (selectedIndices.size > 0) {
          const labels = Array.from(selectedIndices)
            .map(i => lastData.detections[i] && lastData.detections[i].label)
            .filter(Boolean);
          setStatus(`Pointing at: ${labels.join(", ")}`, "found");
        } else {
          setStatus(lastStatusSummary.text, lastStatusSummary.state);
        }
        renderCurrentView();
      },
      onPointAll: () => {
        selectedIndices.clear();
        showAll = true;
        setStatus(`Pointing at all ${lastData.detections.length} objects`, "ok");
        renderCurrentView();
      },
      onClearSelection: () => {
        selectedIndices.clear();
        showAll = false;
        setStatus(lastStatusSummary.text, lastStatusSummary.state);
        renderCurrentView();
      },
    });
  }

  /**
   * Load an image File into the preview canvas and reset previous detections.
   *
   * @param {File} file User-selected or dropped image file.
   * @returns {void}
   */
  function loadSelectedFile(file) {
    if (!file) return;
    loadedImage = new Image();
    lastData = null;
    showAll = false;
    selectedIndices.clear();
    loadedImage.onload = () => {
      canvas.width = loadedImage.naturalWidth;
      canvas.height = loadedImage.naturalHeight;
      ctx.drawImage(loadedImage, 0, 0);
      detectBtn.disabled = false;
      if (fileNameLabel) fileNameLabel.textContent = file.name;
      if (previewPlaceholder) previewPlaceholder.classList.add("hidden");
      setStatus(`${canvas.width}×${canvas.height}`);
    };
    loadedImage.src = URL.createObjectURL(file);
  }

  let selectedFile = null;

  fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    if (!file) return;
    selectedFile = file;
    loadSelectedFile(file);
  });

  if (previewStage) {
    previewStage.addEventListener("dragover", event => {
      event.preventDefault();
      previewStage.classList.add("drag-over");
    });
    previewStage.addEventListener("dragleave", () => {
      previewStage.classList.remove("drag-over");
    });
    previewStage.addEventListener("drop", event => {
      event.preventDefault();
      previewStage.classList.remove("drag-over");
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (!file || !file.type.startsWith("image/")) return;
      selectedFile = file;
      loadSelectedFile(file);
    });
  }

  clearTargetBtn.addEventListener("click", () => {
    targetInput.value = "";
    targetInput.focus();
  });

  targetInput.addEventListener("keydown", event => {
    if (event.key === "Enter" && !detectBtn.disabled) {
      detectBtn.click();
    }
  });

  detectBtn.addEventListener("click", async () => {
    const file = selectedFile || fileInput.files[0];
    if (!file || !loadedImage) return;
    detectBtn.disabled = true;

    const query = targetInput.value.trim();
    const apiUrl = `${getApiBase()}/detect`;
    setStatus(query ? `Finding "${query}"...` : "Analyzing...");

    try {
      const form = new FormData();
      form.append("file", file);
      form.append("profile", profileSelect.value);
      if (query) form.append("query", query);

      let response;
      try {
        response = await fetch(apiUrl, { method: "POST", body: form });
      } catch {
        throw new Error(`Cannot reach API at ${apiUrl}`);
      }

      const raw = await response.text();
      let data;
      try {
        data = JSON.parse(raw);
      } catch {
        throw new Error(`Non-JSON response ${response.status}`);
      }

      if (!response.ok) {
        throw new Error(formatFastApiError(response.status, data, raw));
      }

      lastData = data;
      showAll = false;
      selectedIndices.clear();

      const totalMs = data.timings_ms && data.timings_ms.total_ms != null
        ? ` · ${Math.round(data.timings_ms.total_ms)} ms`
        : "";

      if (Array.isArray(data.targets) && data.targets.length > 0) {
        if (data.found) {
          const foundNames = (data.target_results || [])
            .filter(t => t.found)
            .map(t => t.best_spatial ? `${t.target} (${t.best_spatial.direction})` : t.target)
            .join(", ");
          lastStatusSummary = { text: `FOUND: ${foundNames}${totalMs}`, state: "found" };
        } else {
          lastStatusSummary = { text: `Not found${totalMs}`, state: "missing" };
        }
      } else {
        const count = data.detections.length;
        lastStatusSummary = {
          text: count ? `${count} objects — choose from list to point${totalMs}` : `0 objects${totalMs}`,
          state: "ok",
        };
      }
      setStatus(lastStatusSummary.text, lastStatusSummary.state);
      renderCurrentView();
    } catch (err) {
      setStatus(err.message, "missing");
      resultsEls.rawEl.textContent = err.stack || err.message;
    } finally {
      detectBtn.disabled = false;
    }
  });
})();
