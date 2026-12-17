/**
 * @fileoverview Controller for the Live Camera Feed page (`camera_test.html`).
 *
 * Captures frames from laptop or smartphone webcams via `getUserMedia`, streams binary
 * JPEGs over `WS /camera/ws`, applies automatic front-camera horizontal mirroring with
 * unflipped readable overlays, and maintains sticky client-side label selections.
 */
(function () {
  const SEND_INTERVAL_MS = 90;
  const { buildWsUrl, wireApiBar } = window.VisionAPI;
  const { renderResultsPanel, wirePresetChips } = window.VisionUI;

  const video = document.getElementById("camera");
  const overlay = document.getElementById("overlay");
  const overlayCtx = overlay.getContext("2d");
  const capture = document.getElementById("capture");
  const captureCtx = capture.getContext("2d");

  const targetInput = document.getElementById("targetQuery");
  const applyTargetBtn = document.getElementById("applyTarget");
  const clearTargetBtn = document.getElementById("clearTarget");
  const facingSelect = document.getElementById("facingMode");
  const captureSizeSelect = document.getElementById("captureSize");
  const profileSelect = document.getElementById("profile");
  const startBtn = document.getElementById("start");
  const stopBtn = document.getElementById("stop");
  const statusBadge = document.getElementById("statusBadge");
  const latencyBadge = document.getElementById("latencyBadge");

  const resultsEls = {
    targetsEl: document.getElementById("targetResults"),
    detectionsEl: document.getElementById("detectionsList"),
    sceneEl: document.getElementById("sceneSummary"),
    rawEl: document.getElementById("output"),
  };

  let cameraStream = null;
  let socket = null;
  let sendTimer = null;
  let busy = false;
  let lastSentAt = 0;
  let pendingConfigAcks = 0;
  let lastFrameData = null;
  let showAll = false;
  let activeIsFrontCamera = false;
  const selectedLabels = new Set();
  const analyzedFrameTimes = [];
  const aiRefreshTimes = [];
  let latestStreamStats = null;

  /**
   * Compute frames per second from a rolling timestamp bucket without mutating it.
   *
   * @param {number[]} bucket Rolling list of `performance.now()` timestamps.
   * @param {number} nowMs Current timestamp in milliseconds.
   * @param {number} windowMs Sliding window duration in milliseconds.
   * @returns {number} Computed frequency in frames per second.
   */
  function computeWindowFps(bucket, nowMs, windowMs) {
    const cutoff = nowMs - windowMs;
    while (bucket.length > 0 && bucket[0] < cutoff) {
      bucket.shift();
    }
    if (bucket.length >= 2) {
      const spanSec = (bucket[bucket.length - 1] - bucket[0]) / 1000;
      if (spanSec > 0.02) {
        return (bucket.length - 1) / spanSec;
      }
    }
    return 0;
  }

  /**
   * Push a timestamp into a bounded sliding window and compute frames per second.
   *
   * @param {number[]} bucket Rolling list of `performance.now()` timestamps.
   * @param {number} nowMs Current timestamp in milliseconds.
   * @param {number} windowMs Sliding window duration in milliseconds.
   * @returns {number} Computed frequency in frames per second.
   */
  function recordWindowFps(bucket, nowMs, windowMs) {
    bucket.push(nowMs);
    return computeWindowFps(bucket, nowMs, windowMs);
  }

  wireApiBar(
    document.getElementById("apiStatusPill"),
    document.getElementById("apiPopover"),
    document.getElementById("apiBase"),
    document.getElementById("saveApi")
  );
  wirePresetChips(document.getElementById("presetChips"), targetInput, () => sendConfig());

  /**
   * Update the top-left HUD badge label and semantic color class.
   *
   * @param {string} text Status message text.
   * @param {string} [state=""] Optional CSS modifier (`ok`, `found`, `missing`, `muted`).
   * @returns {void}
   */
  function setBadge(text, state = "") {
    statusBadge.textContent = text;
    statusBadge.className = state ? `badge ${state}` : "badge";
  }

  /**
   * Determine whether the current active video feed is from a user-facing front camera.
   *
   * @returns {boolean} True when front-camera mirroring should be applied.
   */
  function isFrontCamera() {
    return cameraStream
      ? activeIsFrontCamera
      : Boolean(facingSelect && facingSelect.value === "user");
  }

  /**
   * Synchronize the `.mirrored` CSS transform class on the `<video>` element.
   *
   * @returns {void}
   */
  function syncMirrorMode() {
    video.classList.toggle("mirrored", isFrontCamera());
  }

  /**
   * Inspect active MediaStreamTrack settings, device label keywords, and device count
   * to detect whether `getUserMedia` opened a front camera (including laptop fallbacks).
   *
   * @param {MediaStream|null} stream Active browser camera stream.
   * @returns {Promise<boolean>} True if the resolved stream is a front-facing camera.
   */
  async function detectFrontCamera(stream) {
    const track = stream && typeof stream.getVideoTracks === "function"
      ? stream.getVideoTracks()[0]
      : null;
    if (!track) return Boolean(facingSelect && facingSelect.value === "user");

    const settings = typeof track.getSettings === "function" ? (track.getSettings() || {}) : {};
    if (settings.facingMode === "user") return true;
    if (settings.facingMode === "environment") return false;

    const label = String(track.label || "");
    if (/\b(back|rear|environment|world)\b/i.test(label)) return false;
    if (/\b(front|user|facetime|integrated|webcam|selfie)\b/i.test(label)) return true;

    if (facingSelect && facingSelect.value === "user") return true;

    // On laptops, getUserMedia({ ideal: "environment" }) falls back to the single front webcam.
    if (navigator.mediaDevices && typeof navigator.mediaDevices.enumerateDevices === "function") {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoInputs = devices.filter(d => d.kind === "videoinput");
        if (videoInputs.length <= 1) return true;
      } catch {
        // Ignore enumerateDevices errors and fall back to facing selector.
      }
    }
    return false;
  }

  /**
   * Clear all vector callouts from the overlay canvas.
   *
   * @returns {void}
   */
  function clearOverlay() {
    overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
  }

  /**
   * Read the selected maximum longest-side JPEG capture dimension in pixels.
   *
   * @returns {number} Bounded capture pixel size (default 480).
   */
  function getMaxCaptureSide() {
    const val = captureSizeSelect ? Number(captureSizeSelect.value) : 480;
    return Number.isFinite(val) && val >= 160 ? val : 480;
  }

  /**
   * Match off-screen capture canvas and overlay canvas dimensions proportionally to the video feed.
   *
   * @returns {void}
   */
  function syncCanvasSize() {
    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    const scale = Math.min(1, getMaxCaptureSide() / Math.max(vw, vh));
    const w = Math.max(2, Math.round(vw * scale));
    const h = Math.max(2, Math.round(vh * scale));
    if (capture.width !== w || capture.height !== h) {
      capture.width = w;
      capture.height = h;
    }
    if (overlay.width !== w || overlay.height !== h) {
      overlay.width = w;
      overlay.height = h;
    }
  }

  /**
   * Acquire camera access with the requested `facingMode` and initialize playback + mirroring.
   *
   * @returns {Promise<void>}
   * @throws {Error} When `navigator.mediaDevices.getUserMedia` is unavailable or denied.
   */
  async function openMediaStream() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Camera requires HTTPS or localhost.");
    }
    if (cameraStream) {
      cameraStream.getTracks().forEach(track => track.stop());
    }
    const facing = facingSelect.value || "environment";
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: facing } },
      audio: false,
    });
    activeIsFrontCamera = await detectFrontCamera(cameraStream);
    syncMirrorMode();
    video.srcObject = cameraStream;
    await video.play();
    syncCanvasSize();
  }

  /**
   * Construct the `WS /camera/ws` URL from the active profile and target query.
   *
   * @returns {string} WebSocket URL.
   */
  function buildSocketEndpoint() {
    const params = new URLSearchParams();
    params.set("profile", profileSelect.value);
    const query = targetInput.value.trim();
    if (query) params.set("query", query);
    return buildWsUrl("/camera/ws", params);
  }

  /**
   * Update the HUD badge to reflect active selections or target matches.
   *
   * @param {Object|null} data Latest WebSocket inference/tracking frame payload.
   * @returns {void}
   */
  function updateLiveBadge(data) {
    if (!data) return;
    if (selectedLabels.size > 0) {
      setBadge(`Pointing · ${Array.from(selectedLabels).join(", ")}`, "found");
      return;
    }
    if (Array.isArray(data.targets) && data.targets.length > 0) {
      if (data.found) {
        const matched = (data.target_results || [])
          .filter(t => t.found)
          .map(t => {
            const dir = t.best_spatial ? ` (${t.best_spatial.direction})` : "";
            return `${t.target}${dir}`;
          })
          .join(", ");
        setBadge(`FOUND · ${matched}`, "found");
      } else {
        setBadge(`Searching · ${data.targets.join(", ")}`, "missing");
      }
      return;
    }
    const count = data.detections ? data.detections.length : 0;
    if (showAll) {
      setBadge(`Pointing all · ${count} objects`, "ok");
    } else {
      setBadge(count ? `LIVE · ${count} objects — choose from list` : "LIVE · 0 objects", "ok");
    }
  }

  /**
   * Render leader-line overlays and interactive side-panel results for the latest frame.
   *
   * @param {Object|null} data Latest frame payload from `/camera/ws`.
   * @returns {void}
   */
  function renderCameraFrameOverlay(data, streamStats = latestStreamStats) {
    if (!data) return;
    lastFrameData = data;
    latestStreamStats = streamStats || null;
    syncCanvasSize();
    clearOverlay();
    drawDetectionsOverlay(overlayCtx, overlay.width, overlay.height, data, {
      selectedLabels,
      showAll,
      mirrorX: isFrontCamera(),
      simpleRectLabel: true,
    });
    renderResultsPanel(resultsEls, data, {
      selectedLabels,
      showAll,
      streamStats: latestStreamStats,
      onSelectDetection: (_idx, det) => {
        if (!det || !det.label) return;
        const normLabel = String(det.label).trim().toLowerCase();
        showAll = false;
        if (selectedLabels.has(normLabel)) {
          selectedLabels.clear();
        } else {
          selectedLabels.clear();
          selectedLabels.add(normLabel);
        }
        renderCameraFrameOverlay(lastFrameData);
      },
      onPointAll: () => {
        selectedLabels.clear();
        showAll = true;
        renderCameraFrameOverlay(lastFrameData);
      },
      onClearSelection: () => {
        selectedLabels.clear();
        showAll = false;
        if (targetInput.value.trim()) {
          targetInput.value = "";
          sendConfig();
        } else {
          renderCameraFrameOverlay(lastFrameData);
        }
      },
    });
    updateLiveBadge(data);
  }

  /**
   * Push updated target prompts or detection profile over the open WebSocket.
   *
   * @returns {void}
   */
  function sendConfig() {
    if (!socket || socket.readyState !== WebSocket.OPEN) return;
    const query = targetInput.value.trim();
    pendingConfigAcks += 1;
    selectedLabels.clear();
    showAll = false;
    socket.send(JSON.stringify({
      query: query || null,
      targets: query ? undefined : [],
      profile: profileSelect.value,
    }));
    clearOverlay();
    setBadge(query ? `Pointing at: ${query}...` : "Switching to discovery...");
  }

  /**
   * Open the camera stream, connect to `WS /camera/ws`, and begin streaming throttled JPEG frames.
   *
   * @returns {Promise<void>}
   */
  async function startCamera() {
    setBadge("Starting camera...");
    await openMediaStream();
    pendingConfigAcks = 0;

    socket = new WebSocket(buildSocketEndpoint());
    socket.onopen = () => {
      const query = targetInput.value.trim();
      setBadge(query ? `LIVE · ${query}` : "LIVE · Discovery", "ok");
      if (sendTimer) clearInterval(sendTimer);
      sendTimer = setInterval(sendFrame, SEND_INTERVAL_MS);
    };

    socket.onmessage = event => {
      const data = JSON.parse(event.data);
      if (data.type === "config") {
        pendingConfigAcks = Math.max(0, pendingConfigAcks - 1);
        const active = (data.targets || []).join(", ");
        setBadge(active ? `LIVE · ${active}` : "LIVE · Discovery", "ok");
        if (!busy) sendFrame();
        return;
      }

      busy = false;
      if (pendingConfigAcks > 0) {
        // Ignore stale frames that were already in-flight before the target switch.
        return;
      }
      if (lastSentAt) {
        const nowMs = performance.now();
        const elapsedMs = Math.round(nowMs - lastSentAt);
        const analysisFps = recordWindowFps(analyzedFrameTimes, nowMs, 2500);
        const aiFps = data.tracking_mode === "optical_flow"
          ? computeWindowFps(aiRefreshTimes, nowMs, 6000)
          : recordWindowFps(aiRefreshTimes, nowMs, 6000);
        const effectiveFps = analysisFps > 0 ? analysisFps : (elapsedMs > 0 ? 1000 / elapsedMs : 0);
        const modeTag = data.tracking_mode === "optical_flow" ? "tracked" : (data.tracking_mode || "AI");
        latencyBadge.textContent = `${effectiveFps.toFixed(1)} FPS · ${elapsedMs} ms · ${modeTag}`;

        if (data.type === "error" || data.success === false) {
          setBadge(data.error || "Frame error", "missing");
          return;
        }
        renderCameraFrameOverlay(data, {
          analysisFps: effectiveFps,
          aiFps,
          latencyMs: elapsedMs,
          trackingMode: modeTag,
        });
        return;
      }

      if (data.type === "error" || data.success === false) {
        setBadge(data.error || "Frame error", "missing");
        return;
      }

      renderCameraFrameOverlay(data, latestStreamStats);
    };

    socket.onerror = () => {
      busy = false;
      setBadge("Socket error", "missing");
    };

    socket.onclose = () => {
      busy = false;
    };

    startBtn.disabled = true;
    stopBtn.disabled = false;
  }

  /**
   * Capture a single unmirrored frame from `<video>` and transmit it as a binary JPEG Blob.
   *
   * @returns {void}
   */
  function sendFrame() {
    if (!socket || socket.readyState !== WebSocket.OPEN || busy || video.readyState < 2) return;
    syncCanvasSize();
    busy = true;
    lastSentAt = performance.now();
    captureCtx.drawImage(video, 0, 0, capture.width, capture.height);
    capture.toBlob(blob => {
      if (!blob || !socket || socket.readyState !== WebSocket.OPEN) {
        busy = false;
        return;
      }
      socket.send(blob);
    }, "image/jpeg", 0.72);
  }

  /**
   * Tear down the frame timer, WebSocket connection, camera tracks, and UI state.
   *
   * @returns {void}
   */
  function stopCamera() {
    if (sendTimer) clearInterval(sendTimer);
    sendTimer = null;
    if (socket) socket.close();
    socket = null;
    if (cameraStream) cameraStream.getTracks().forEach(track => track.stop());
    cameraStream = null;
    video.srcObject = null;
    busy = false;
    lastSentAt = 0;
    lastFrameData = null;
    latestStreamStats = null;
    analyzedFrameTimes.length = 0;
    aiRefreshTimes.length = 0;
    showAll = false;
    activeIsFrontCamera = false;
    selectedLabels.clear();
    syncMirrorMode();
    clearOverlay();
    startBtn.disabled = false;
    stopBtn.disabled = true;
    latencyBadge.textContent = "—";
    setBadge("Idle", "muted");
  }

  applyTargetBtn.addEventListener("click", sendConfig);
  clearTargetBtn.addEventListener("click", () => {
    targetInput.value = "";
    sendConfig();
    targetInput.focus();
  });
  targetInput.addEventListener("keydown", e => {
    if (e.key === "Enter") sendConfig();
  });
  profileSelect.addEventListener("change", sendConfig);
  if (captureSizeSelect) {
    captureSizeSelect.addEventListener("change", () => {
      syncCanvasSize();
      clearOverlay();
    });
  }
  facingSelect.addEventListener("change", () => {
    syncMirrorMode();
    if (cameraStream) {
      openMediaStream()
        .then(() => renderCameraFrameOverlay(lastFrameData))
        .catch(err => setBadge(err.message, "missing"));
    }
  });
  syncMirrorMode();
  video.addEventListener("loadedmetadata", syncCanvasSize);

  startBtn.addEventListener("click", () => startCamera().catch(err => {
    setBadge(err.message, "missing");
    resultsEls.rawEl.textContent = err.message;
  }));
  stopBtn.addEventListener("click", stopCamera);
  window.addEventListener("beforeunload", stopCamera);
})();
