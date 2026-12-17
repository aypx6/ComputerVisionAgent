import React, { useCallback, useEffect, useRef, useState } from "react";
import { Upload, Sparkles, Download } from "lucide-react";
import { detectStaticImage, fetchAnnotatedJpegBlob } from "../lib/api.js";
import { drawDetectionsOverlay, getDetectionColor, scaleDetectionBoxes } from "../lib/overlay.js";

export default function ImageViewport({
  profile,
  query,
  tiling,
  applySignal,
  selectedIndices,
  showAll,
  onSelectDetection,
  onResult,
  onError,
}) {
  const canvasRef = useRef(null);
  const imgRef = useRef(null);
  const fileInputRef = useRef(null);

  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [naturalSize, setNaturalSize] = useState({ width: 0, height: 0 });
  const [lastData, setLastData] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [loading, setLoading] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [hoveredIndex, setHoveredIndex] = useState(-1);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const redraw = useCallback(() => {
    const canvas = canvasRef.current;
    const w = naturalSize.width;
    const h = naturalSize.height;
    if (!canvas || !w || !h) return;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    if (!lastData) {
      ctx.clearRect(0, 0, w, h);
      return;
    }
    drawDetectionsOverlay(ctx, w, h, lastData, {
      selectedIndices,
      showAll,
      hoveredIndex,
    });
  }, [naturalSize, lastData, selectedIndices, showAll, hoveredIndex]);

  useEffect(() => {
    redraw();
  }, [redraw]);

  const analyzeTargetFile = useCallback(
    async (targetFile) => {
      if (!targetFile) return;
      setLoading(true);
      onError?.("");
      try {
        const data = await detectStaticImage(targetFile, { profile, query, tiling });
        setLastData(data);
        onResult?.(data);
      } catch (err) {
        onError?.(err.message);
      } finally {
        setLoading(false);
      }
    },
    [profile, query, tiling, onResult, onError]
  );

  const runAnalyze = useCallback(() => analyzeTargetFile(file), [analyzeTargetFile, file]);

  const loadFile = (picked) => {
    if (!picked) return;
    if (!["image/jpeg", "image/png", "image/webp"].includes(picked.type)) {
      onError?.("Please upload a JPEG, PNG, or WEBP image.");
      return;
    }
    onError?.("");
    setFile(picked);
    setLastData(null);
    setHoveredIndex(-1);
    setNaturalSize({ width: 0, height: 0 });
    onResult?.(null);
    const nextUrl = URL.createObjectURL(picked);
    setPreviewUrl(nextUrl);
    analyzeTargetFile(picked);
  };

  // Trigger re-analysis when user clicks "Find Targets / Discover All" while an image is loaded
  const prevSignal = useRef(applySignal);
  useEffect(() => {
    if (applySignal !== prevSignal.current) {
      prevSignal.current = applySignal;
      if (file) runAnalyze();
    }
  }, [applySignal, file, runAnalyze]);

  const handleDownloadAnnotated = async () => {
    if (!file) return;
    setDownloading(true);
    onError?.("");
    try {
      const blob = await fetchAnnotatedJpegBlob(file, { profile, query });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `annotated_${file.name.replace(/\.[^.]+$/, "")}.jpg`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      onError?.(err.message);
    } finally {
      setDownloading(false);
    }
  };

  const findHitDetection = (clientX, clientY) => {
    const canvas = canvasRef.current;
    if (!canvas || !lastData?.detections?.length) return -1;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return -1;
    const x = (clientX - rect.left) * (canvas.width / rect.width);
    const y = (clientY - rect.top) * (canvas.height / rect.height);
    const hits = scaleDetectionBoxes(canvas.width, canvas.height, lastData)
      .filter((b) => x >= b.x1 && x <= b.x2 && y >= b.y1 && y <= b.y2)
      .sort((a, b) => a.w * a.h - b.w * b.h);
    return hits.length ? hits[0].idx : -1;
  };

  const detections = lastData?.detections || [];

  return (
    <div className="flex flex-col gap-3 rounded-2xl border border-slate-800/80 bg-[#0d121d] p-4 shadow-xl">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-1.5 rounded-xl border border-slate-700/80 bg-[#07090f] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-600"
          >
            <Upload className="h-3.5 w-3.5 text-amber-400" />
            Choose Image
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            className="hidden"
            onChange={(e) => {
              const picked = e.target.files?.[0];
              e.target.value = "";
              loadFile(picked);
            }}
          />
          <span className="max-w-[200px] truncate text-xs text-slate-400">
            {file ? file.name : "No file selected"}
          </span>
          {lastData && (
            <span className="rounded-full border border-teal-500/30 bg-teal-500/10 px-2.5 py-0.5 text-[11px] font-medium text-teal-300">
              {detections.length} object{detections.length === 1 ? "" : "s"}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {file && (
            <button
              type="button"
              disabled={downloading}
              onClick={handleDownloadAnnotated}
              className="flex items-center gap-1.5 rounded-xl border border-slate-700/80 bg-[#07090f] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-600 disabled:opacity-50"
            >
              <Download className="h-3.5 w-3.5 text-teal-400" />
              {downloading ? "Exporting..." : "Annotated JPEG"}
            </button>
          )}
          <button
            type="button"
            disabled={!file || loading}
            onClick={runAnalyze}
            className="flex items-center gap-1.5 rounded-xl bg-amber-400 px-4 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-amber-300 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {loading ? "Analyzing..." : "Analyze Image"}
          </button>
        </div>
      </div>

      {/* Dropzone & Layered Image + Canvas Overlay */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          loadFile(e.dataTransfer.files?.[0]);
        }}
        className={`relative flex min-h-[420px] items-center justify-center overflow-hidden rounded-xl border transition ${
          dragOver
            ? "border-amber-400 bg-amber-400/5"
            : "border-slate-800 bg-[#05070c]"
        }`}
      >
        {previewUrl ? (
          <div className="relative inline-block max-w-full leading-none">
            <img
              ref={imgRef}
              src={previewUrl}
              alt={file?.name || "Uploaded preview"}
              onLoad={(e) => {
                setNaturalSize({
                  width: e.currentTarget.naturalWidth,
                  height: e.currentTarget.naturalHeight,
                });
              }}
              className="block h-auto max-h-[68vh] w-auto max-w-full select-none"
            />
            <canvas
              ref={canvasRef}
              onMouseMove={(e) => {
                const hit = findHitDetection(e.clientX, e.clientY);
                if (hit !== hoveredIndex) setHoveredIndex(hit);
              }}
              onMouseLeave={() => {
                if (hoveredIndex !== -1) setHoveredIndex(-1);
              }}
              onClick={(e) => {
                const hit = findHitDetection(e.clientX, e.clientY);
                if (hit >= 0 && lastData?.detections?.[hit]) {
                  onSelectDetection?.(hit, lastData.detections[hit]);
                }
              }}
              style={{ cursor: hoveredIndex >= 0 ? "pointer" : "default" }}
              className="absolute inset-0 h-full w-full"
            />
          </div>
        ) : (
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="flex flex-col items-center gap-2 p-8 text-center"
          >
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 text-amber-400">
              <Upload className="h-7 w-7" />
            </div>
            <p className="text-sm font-medium text-slate-200">
              Drop a photo here or click to choose
            </p>
            <p className="text-xs text-slate-400">
              Supports JPEG, PNG, and WEBP · Exif-aware &amp; zoom-verified
            </p>
          </button>
        )}
      </div>

      {/* Inline Detected Objects Strip */}
      {detections.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-slate-800/80 bg-[#07090f] px-3 py-2">
          <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Detected:
          </span>
          {detections.map((d, idx) => {
            const isHighlighted = Boolean(d.is_target_match) || selectedIndices.has(idx);
            const dotColor = getDetectionColor(d.label, isHighlighted).hex;
            const conf = d.confidence == null ? "" : ` ${Math.round(d.confidence * 100)}%`;
            return (
              <button
                key={`${d.label}-${idx}`}
                type="button"
                onMouseEnter={() => setHoveredIndex(idx)}
                onMouseLeave={() => setHoveredIndex(-1)}
                onClick={() => onSelectDetection?.(idx, d)}
                className={`flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition ${
                  isHighlighted
                    ? "border-amber-400/60 bg-amber-400/15 text-amber-200"
                    : "border-slate-700/80 bg-slate-900 text-slate-200 hover:border-slate-500"
                }`}
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: dotColor }}
                />
                <span>{d.label}</span>
                {conf && <span className="font-mono text-[10px] text-slate-400">{conf}</span>}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
