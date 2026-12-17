import React, { useCallback, useEffect, useRef, useState } from "react";
import { Play, Square, SwitchCamera, Activity } from "lucide-react";
import { buildWsUrl } from "../lib/api.js";
import { drawDetectionsOverlay } from "../lib/overlay.js";

const SEND_INTERVAL_MS = 90;

export default function CameraViewport({
  profile,
  query,
  applySignal,
  selectedLabels,
  showAll,
  onFrameResult,
  onError,
}) {
  const videoRef = useRef(null);
  const overlayRef = useRef(null);
  const captureRef = useRef(null);
  const streamRef = useRef(null);
  const socketRef = useRef(null);
  const timerRef = useRef(null);
  const busyRef = useRef(false);
  const lastSentRef = useRef(0);
  const frameTimesRef = useRef([]);
  const aiTimesRef = useRef([]);
  const lastDataRef = useRef(null);
  const isFrontCameraRef = useRef(false);
  const captureSizeRef = useRef(480);

  const [running, setRunning] = useState(false);
  const [facingMode, setFacingMode] = useState("environment");
  const [captureSize, setCaptureSize] = useState(480);
  const [isFrontCamera, setIsFrontCamera] = useState(false);
  captureSizeRef.current = captureSize;
  const [hud, setHud] = useState({
    status: "Idle",
    tone: "muted",
    analysisFps: 0,
    aiFps: 0,
    latencyMs: null,
    trackingMode: "",
  });

  const detectFrontCamera = useCallback((stream, requestedFacing) => {
    const track = stream?.getVideoTracks?.()[0];
    const settings = track?.getSettings?.() || {};
    if (settings.facingMode === "user") return true;
    if (settings.facingMode === "environment") return false;
    const label = String(track?.label || "").toLowerCase();
    if (/front|facetime|integrated|user|webcam|hd camera/.test(label)) return true;
    if (/back|rear|environment/.test(label)) return false;
    return requestedFacing === "user";
  }, []);

  const syncCanvasSizes = useCallback(() => {
    const video = videoRef.current;
    const overlay = overlayRef.current;
    const capture = captureRef.current;
    if (!video || !overlay || !capture) return;
    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    if (overlay.width !== vw || overlay.height !== vh) {
      overlay.width = vw;
      overlay.height = vh;
    }
    const maxDim = Number(captureSizeRef.current) || 480;
    const scale = Math.min(1, maxDim / Math.max(vw, vh));
    capture.width = Math.max(160, Math.round(vw * scale));
    capture.height = Math.max(120, Math.round(vh * scale));
  }, []);

  const redrawOverlay = useCallback(
    (data = lastDataRef.current, mirror = isFrontCameraRef.current) => {
      const overlay = overlayRef.current;
      if (!overlay) return;
      const ctx = overlay.getContext("2d");
      if (!data) {
        ctx.clearRect(0, 0, overlay.width, overlay.height);
        return;
      }
      drawDetectionsOverlay(ctx, overlay.width, overlay.height, data, {
        mirrorX: mirror,
        selectedLabels,
        showAll,
      });
    },
    [selectedLabels, showAll]
  );

  const redrawOverlayRef = useRef(redrawOverlay);
  redrawOverlayRef.current = redrawOverlay;

  useEffect(() => {
    redrawOverlay();
  }, [redrawOverlay]);

  const stopCamera = useCallback(() => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (socketRef.current) {
      try {
        socketRef.current.close();
      } catch {
        // ignore
      }
      socketRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }
    busyRef.current = false;
    lastDataRef.current = null;
    frameTimesRef.current = [];
    aiTimesRef.current = [];
    isFrontCameraRef.current = false;
    setRunning(false);
    setIsFrontCamera(false);
    setHud({ status: "Idle", tone: "muted", analysisFps: 0, aiFps: 0, latencyMs: null, trackingMode: "" });
    const overlay = overlayRef.current;
    if (overlay) {
      overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
    }
  }, []);

  useEffect(() => () => stopCamera(), [stopCamera]);

  const openMediaStream = useCallback(
    async (requestedFacing) => {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera access requires HTTPS or localhost.");
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: requestedFacing }, width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false,
        });
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      }
      streamRef.current = stream;
      const front = detectFrontCamera(stream, requestedFacing);
      isFrontCameraRef.current = front;
      setIsFrontCamera(front);
      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        try {
          await video.play();
        } catch (err) {
          if (err?.name !== "AbortError") throw err;
        }
      }
      syncCanvasSizes();
      return front;
    },
    [detectFrontCamera, syncCanvasSizes]
  );

  const sendFrame = useCallback(() => {
    const ws = socketRef.current;
    const video = videoRef.current;
    const capture = captureRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || busyRef.current || !video || !capture) return;
    if (!video.videoWidth || !video.videoHeight) return;

    syncCanvasSizes();
    const ctx = capture.getContext("2d");
    ctx.drawImage(video, 0, 0, capture.width, capture.height);
    busyRef.current = true;
    lastSentRef.current = performance.now();

    capture.toBlob(
      (blob) => {
        if (!blob || !socketRef.current || socketRef.current.readyState !== WebSocket.OPEN) {
          busyRef.current = false;
          return;
        }
        blob
          .arrayBuffer()
          .then((buf) => socketRef.current.send(buf))
          .catch(() => {
            busyRef.current = false;
          });
      },
      "image/jpeg",
      0.72
    );
  }, [syncCanvasSizes]);

  const startCamera = async () => {
    try {
      onError?.("");
      setHud((h) => ({ ...h, status: "Starting camera...", tone: "muted" }));
      await openMediaStream(facingMode);

      const params = new URLSearchParams();
      params.set("profile", profile);
      if (query.trim()) params.set("query", query.trim());

      const ws = new WebSocket(buildWsUrl("/camera/ws", params));
      socketRef.current = ws;

      ws.onopen = () => {
        setRunning(true);
        setHud((h) => ({ ...h, status: query.trim() ? `Live · ${query.trim()}` : "Live · Discovery", tone: "ok" }));
        timerRef.current = window.setInterval(sendFrame, SEND_INTERVAL_MS);
      };

      ws.onmessage = (event) => {
        const now = performance.now();
        let data;
        try {
          data = JSON.parse(event.data);
        } catch {
          return;
        }
        if (data.type === "config") return;

        busyRef.current = false;
        if (!data.success) {
          onError?.(data.error || "WebSocket frame error");
          return;
        }

        const rtt = lastSentRef.current ? Math.round(now - lastSentRef.current) : null;
        frameTimesRef.current.push(now);
        frameTimesRef.current = frameTimesRef.current.filter((t) => now - t <= 2000);
        if (data.tracking_mode === "ai_detection" || data.tracking_mode === "ai_reanchor") {
          aiTimesRef.current.push(now);
        }
        aiTimesRef.current = aiTimesRef.current.filter((t) => now - t <= 5000);

        const analysisFps = frameTimesRef.current.length / 2;
        const aiFps = aiTimesRef.current.length / 5;
        const count = data.detections?.length || 0;
        const statusText = data.targets?.length
          ? data.found
            ? `Found · ${data.targets.join(", ")}`
            : `Searching · ${data.targets.join(", ")}`
          : `Live · ${count} object${count === 1 ? "" : "s"}`;

        setHud({
          status: statusText,
          tone: data.targets?.length ? (data.found ? "found" : "warn") : "ok",
          analysisFps,
          aiFps,
          latencyMs: rtt,
          trackingMode: data.tracking_mode || "",
        });

        lastDataRef.current = data;
        redrawOverlayRef.current(data, isFrontCameraRef.current);
        onFrameResult?.(data, { analysisFps, aiFps, latencyMs: rtt });
      };

      ws.onerror = () => {
        onError?.("WebSocket connection failed. Check backend server.");
      };
      ws.onclose = () => {
        if (socketRef.current === ws) stopCamera();
      };
    } catch (err) {
      onError?.(err.message);
      stopCamera();
    }
  };

  // Push live prompt/profile updates when applySignal increments or profile changes
  useEffect(() => {
    const ws = socketRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(
      JSON.stringify({
        query: query.trim() || null,
        targets: query.trim() ? undefined : [],
        profile,
      })
    );
  }, [applySignal, profile]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleFacingChange = async (nextFacing) => {
    setFacingMode(nextFacing);
    if (running) {
      const front = await openMediaStream(nextFacing);
      redrawOverlayRef.current(lastDataRef.current, front);
    }
  };

  const badgeToneMap = {
    found: "border-amber-400/50 bg-amber-400/15 text-amber-300",
    warn: "border-rose-400/40 bg-rose-500/15 text-rose-300",
    ok: "border-teal-400/40 bg-teal-500/15 text-teal-300",
  };
  const badgeTone = badgeToneMap[hud.tone] || "border-slate-700 bg-slate-900/90 text-slate-300";

  return (
    <div className="flex flex-col gap-3 rounded-2xl border border-slate-800/80 bg-[#0d121d] p-4 shadow-xl">
      {/* Camera Controls Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className={`rounded-full border px-3 py-1 text-xs font-medium ${badgeTone}`}>
            {hud.status}
          </span>
          {running && (
            <span className="flex items-center gap-1.5 rounded-full border border-slate-800 bg-[#07090f] px-3 py-1 font-mono text-[11px] text-slate-300">
              <Activity className="h-3 w-3 text-teal-400" />
              {hud.analysisFps.toFixed(1)} FPS
              {hud.aiFps > 0 && ` · AI ${hud.aiFps.toFixed(1)}`}
              {hud.latencyMs != null && ` · ${hud.latencyMs}ms`}
              {hud.trackingMode && ` · ${hud.trackingMode}`}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => handleFacingChange(facingMode === "environment" ? "user" : "environment")}
            className="flex items-center gap-1.5 rounded-xl border border-slate-700/80 bg-[#07090f] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-600"
            title="Switch front/rear camera"
          >
            <SwitchCamera className="h-3.5 w-3.5 text-slate-400" />
            {facingMode === "user" ? "Front" : "Rear"}
          </button>

          <select
            value={captureSize}
            onChange={(e) => setCaptureSize(Number(e.target.value))}
            aria-label="Stream frame size"
            className="rounded-xl border border-slate-700/80 bg-[#07090f] px-2.5 py-1.5 text-xs font-medium text-slate-200 focus:outline-none"
          >
            <option value={384} className="bg-[#0d121d]">
              384px
            </option>
            <option value={480} className="bg-[#0d121d]">
              480px
            </option>
            <option value={640} className="bg-[#0d121d]">
              640px
            </option>
          </select>

          {!running ? (
            <button
              type="button"
              onClick={startCamera}
              className="flex items-center gap-1.5 rounded-xl bg-teal-400 px-4 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-teal-300"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              Start Camera
            </button>
          ) : (
            <button
              type="button"
              onClick={stopCamera}
              className="flex items-center gap-1.5 rounded-xl bg-rose-500 px-4 py-1.5 text-xs font-semibold text-white transition hover:bg-rose-400"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              Stop
            </button>
          )}
        </div>
      </div>

      {/* Video + Canvas Stage */}
      <div className="relative flex min-h-[420px] items-center justify-center overflow-hidden rounded-xl border border-slate-800 bg-[#05070c]">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          onLoadedMetadata={syncCanvasSizes}
          style={{ transform: isFrontCamera ? "scaleX(-1)" : "none" }}
          className={`max-h-[68vh] w-full object-contain ${running ? "block" : "hidden"}`}
        />
        <canvas
          ref={overlayRef}
          className={`pointer-events-none absolute inset-0 h-full w-full object-contain ${
            running ? "block" : "hidden"
          }`}
        />
        {!running && (
          <div className="flex flex-col items-center gap-2 p-8 text-center">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 text-teal-400">
              <Play className="h-7 w-7" />
            </div>
            <p className="text-sm font-medium text-slate-200">
              Start live camera for real-time background object detection
            </p>
            <p className="max-w-md text-xs text-slate-400">
              Runs transformer discovery in a background worker while Lucas-Kanade optical flow and
              Kalman smoothing track every frame continuously.
            </p>
          </div>
        )}
        <canvas ref={captureRef} hidden />
      </div>
    </div>
  );
}
