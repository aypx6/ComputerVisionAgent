import React, { useState } from "react";
import { Crosshair, Clock, Code2, Eye, Layers } from "lucide-react";
import { getDetectionColor } from "../lib/overlay.js";

export default function InspectorPanel({
  data,
  mode,
  selectedIndices,
  selectedLabels,
  showAll,
  onSelectDetection,
  onPointAll,
  onClearSelection,
}) {
  const [rawOpen, setRawOpen] = useState(false);

  const detections = data?.detections || [];
  const targets = data?.target_results || [];
  const sceneMemory = data?.scene_memory || [];
  const timings = data?.timings_ms || null;
  const hasSelection = selectedIndices.size > 0 || selectedLabels.size > 0;

  return (
    <aside className="flex flex-col gap-3 rounded-2xl border border-slate-800/80 bg-[#0d121d] p-4 shadow-xl lg:max-h-[calc(100vh-180px)] lg:overflow-y-auto">
      {/* Scene Summary */}
      <div className="rounded-xl border border-slate-800/90 bg-[#07090f] p-3">
        <div className="mb-1 flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Scene Summary
          </span>
          {data?.compute?.compute_target && (
            <span className="rounded-md bg-slate-800 px-2 py-0.5 font-mono text-[10px] text-teal-300">
              {data.compute.compute_target === "local_gpu" ? "Local GPU" : "Local CPU"}
            </span>
          )}
        </div>
        <p className="text-xs leading-relaxed text-slate-200">
          {data?.scene?.description || "Waiting for image or camera frames."}
        </p>
        {data?.models_used?.length > 0 && (
          <div className="mt-2 flex flex-wrap gap-1">
            {data.models_used.map((m) => (
              <span
                key={m}
                className="rounded-md border border-slate-800 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-400"
              >
                {m}
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Target Matches */}
      {targets.length > 0 && (
        <div className="space-y-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            <Crosshair className="h-3.5 w-3.5 text-amber-400" />
            Target Matches
          </div>
          <div className="space-y-1.5">
            {targets.map((item) => (
              <div
                key={item.target}
                className={`flex items-center justify-between rounded-xl border px-3 py-2 ${
                  item.found
                    ? "border-amber-400/35 bg-amber-400/10"
                    : "border-rose-500/25 bg-rose-500/5"
                }`}
              >
                <div className="min-w-0">
                  <div className="truncate text-xs font-semibold text-slate-100">
                    {item.target}
                  </div>
                  <div className="truncate text-[11px] text-slate-400">
                    {item.best_spatial
                      ? `${item.best_spatial.direction} · (${item.best_spatial.center.x}, ${item.best_spatial.center.y})`
                      : "Not localized in frame"}
                  </div>
                </div>
                <span
                  className={`ml-2 shrink-0 rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                    item.found
                      ? "bg-amber-400 text-slate-950"
                      : "bg-rose-500/20 text-rose-300"
                  }`}
                >
                  {item.found
                    ? `×${item.count}${
                        item.best_confidence != null
                          ? ` · ${(item.best_confidence * 100).toFixed(0)}%`
                          : ""
                      }`
                    : "MISSING"}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Detected Objects List */}
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            <Eye className="h-3.5 w-3.5 text-teal-400" />
            Detected Objects ({detections.length})
          </span>
          <div className="flex items-center gap-1">
            {detections.length > 0 && !showAll && (
              <button
                type="button"
                onClick={onPointAll}
                className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] font-medium text-slate-300 hover:border-slate-600"
              >
                Point All
              </button>
            )}
            {(hasSelection || showAll) && (
              <button
                type="button"
                onClick={onClearSelection}
                className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] font-medium text-slate-300 hover:border-slate-600"
              >
                Clear
              </button>
            )}
          </div>
        </div>

        {!detections.length ? (
          <p className="rounded-xl border border-dashed border-slate-800 px-3 py-4 text-center text-xs text-slate-500">
            No objects localized yet.
          </p>
        ) : (
          <div className="space-y-1.5">
            {detections.map((d, idx) => {
              const norm = String(d.label || "").trim().toLowerCase();
              const isSelected = selectedIndices.has(idx) || selectedLabels.has(norm);
              const isHighlighted = Boolean(d.is_target_match) || isSelected;
              const conf =
                d.confidence == null ? "proposal" : `${(d.confidence * 100).toFixed(0)}%`;

              return (
                <button
                  key={`${norm}-${idx}`}
                  type="button"
                  onClick={() => onSelectDetection(idx, d)}
                  className={`flex w-full items-center justify-between rounded-xl border px-3 py-2 text-left transition ${
                    isHighlighted
                      ? "border-amber-400/50 bg-amber-400/10"
                      : "border-slate-800 bg-[#07090f] hover:border-slate-700"
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span
                        className="h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: getDetectionColor(d.label, isHighlighted).hex }}
                      />
                      <span className="truncate text-xs font-semibold text-slate-100">
                        {d.label}
                      </span>
                      {d.tracking_id != null && (
                        <span className="font-mono text-[10px] text-slate-500">
                          #{d.tracking_id}
                        </span>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-400">
                      {d.spatial?.direction || "—"}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="text-[10px] text-slate-400">
                      {isSelected ? "Pointing" : "Focus"}
                    </span>
                    <span
                      className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                        isHighlighted
                          ? "bg-amber-400 text-slate-950"
                          : "bg-teal-500/15 text-teal-300"
                      }`}
                    >
                      {conf}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Live Scene Memory */}
      {mode === "camera" && sceneMemory.length > 0 && (
        <div className="space-y-1.5">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            <Layers className="h-3.5 w-3.5 text-teal-400" />
            Episodic Scene Memory
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {sceneMemory.slice(0, 8).map((item) => (
              <div
                key={item.label}
                className="rounded-lg border border-slate-800 bg-[#07090f] px-2.5 py-1.5 text-[11px]"
              >
                <div className="flex items-center justify-between font-medium text-slate-200">
                  <span className="truncate">{item.label}</span>
                  <span className="font-mono text-[10px] text-teal-300">×{item.count}</span>
                </div>
                <div className="text-[10px] text-slate-500">
                  {item.seconds_ago}s ago · {item.last_direction || "center"}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Stage Timings */}
      {timings && (
        <div className="space-y-1.5 rounded-xl border border-slate-800 bg-[#07090f] p-3">
          <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            <span className="flex items-center gap-1.5">
              <Clock className="h-3.5 w-3.5 text-amber-400" />
              Stage Timings
            </span>
            <span className="font-mono text-slate-200">
              {Math.round(timings.total_ms || 0)} ms
            </span>
          </div>
          <div className="space-y-1">
            {Object.entries(timings)
              .filter(([k]) => k !== "total_ms")
              .map(([stage, ms]) => (
                <div key={stage} className="flex items-center justify-between text-[11px]">
                  <span className="text-slate-400">{stage.replace(/_ms$/, "")}</span>
                  <span className="font-mono text-slate-200">{Number(ms).toFixed(1)} ms</span>
                </div>
              ))}
          </div>
        </div>
      )}

      {/* Raw JSON Toggle */}
      <div className="rounded-xl border border-slate-800 bg-[#07090f]">
        <button
          type="button"
          onClick={() => setRawOpen((v) => !v)}
          className="flex w-full items-center justify-between px-3 py-2 text-xs font-medium text-slate-300 hover:text-white"
        >
          <span className="flex items-center gap-1.5">
            <Code2 className="h-3.5 w-3.5 text-slate-400" />
            Raw JSON Payload
          </span>
          <span className="text-[10px] text-slate-500">{rawOpen ? "Hide" : "Show"}</span>
        </button>
        {rawOpen && (
          <pre className="max-h-60 overflow-auto border-t border-slate-800 p-3 font-mono text-[11px] leading-relaxed text-slate-300">
            {data ? JSON.stringify(data, null, 2) : "No payload yet."}
          </pre>
        )}
      </div>
    </aside>
  );
}
