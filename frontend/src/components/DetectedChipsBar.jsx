import React from "react";
import { Eye, EyeOff, Tags } from "lucide-react";
import { getDetectionColor } from "../lib/overlay.js";

export function OverlayModeToggle({ mode, onChange }) {
  const options = [
    { id: "full", label: "Labels", icon: Tags },
    { id: "minimal", label: "Minimal", icon: Eye },
    { id: "off", label: "Hide", icon: EyeOff },
  ];
  return (
    <div
      className="flex items-center rounded-xl border border-slate-700/80 bg-[#07090f] p-0.5"
      title="Overlay display mode"
    >
      {options.map(({ id, label, icon: Icon }) => (
        <button
          key={id}
          type="button"
          onClick={() => onChange(id)}
          className={`flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium transition ${
            mode === id
              ? "bg-slate-800 text-slate-100 shadow-sm"
              : "text-slate-400 hover:text-slate-200"
          }`}
        >
          <Icon className="h-3 w-3" />
          <span className="hidden sm:inline">{label}</span>
        </button>
      ))}
    </div>
  );
}

export function DetectedChipsBar({
  detections,
  isHighlightedFn,
  onHoverIndex,
  onSelectDetection,
}) {
  if (!detections?.length) return null;
  return (
    <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-slate-800/80 bg-[#07090f] px-3 py-2">
      <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
        Detected ({detections.length}):
      </span>
      {detections.map((d, idx) => {
        const isHighlighted = Boolean(isHighlightedFn?.(idx, d));
        const dotColor = getDetectionColor(d.label, isHighlighted).hex;
        const conf = d.confidence == null ? "" : ` ${Math.round(d.confidence * 100)}%`;
        const track = d.tracking_id != null ? ` #${d.tracking_id}` : "";
        return (
          <button
            key={`${d.label}-${d.tracking_id ?? idx}-${idx}`}
            type="button"
            onMouseEnter={() => onHoverIndex?.(idx)}
            onMouseLeave={() => onHoverIndex?.(-1)}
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
            <span>
              {d.label}
              {track}
            </span>
            {conf && <span className="font-mono text-[10px] text-slate-400">{conf}</span>}
          </button>
        );
      })}
    </div>
  );
}
