import React, { useState } from "react";
import { Camera, Image as ImageIcon, Cpu, Zap, Server, RefreshCw } from "lucide-react";
import { getApiBase, setApiBase, warmupBackendModels } from "../lib/api.js";

export default function TopBar({ mode, onModeChange, status, onRefreshStatus }) {
  const [popoverOpen, setPopoverOpen] = useState(false);
  const [apiInput, setApiInput] = useState(() => getApiBase());
  const [warming, setWarming] = useState(false);
  const [warmMsg, setWarmMsg] = useState("");

  const models = status?.models;
  const online = Boolean(status?.online);
  const gpuAvail = Boolean(models?.gpu_available);
  const computeLabel = !online
    ? "Offline"
    : gpuAvail
      ? `GPU · ${models?.gpu_name || "CUDA"}`
      : "CPU · Online";

  const handleSaveApi = (e) => {
    e.preventDefault();
    const updated = setApiBase(apiInput);
    setApiInput(updated);
    setPopoverOpen(false);
    onRefreshStatus();
  };

  const handleWarmup = async () => {
    setWarming(true);
    setWarmMsg("");
    try {
      const res = await warmupBackendModels();
      setWarmMsg(`Loaded on ${res.device} (${res.dtype})`);
      onRefreshStatus();
    } catch (err) {
      setWarmMsg(err.message);
    } finally {
      setWarming(false);
    }
  };

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#07090f]/90 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-3">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-amber-400 to-teal-400 font-mono text-xs font-bold text-slate-950 shadow-lg shadow-amber-500/10">
            CVA
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-semibold tracking-tight text-slate-100">
                Computer Vision Agent
              </h1>
              <span className="rounded-full border border-slate-700/80 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-slate-400">
                v2.0
              </span>
            </div>
            <p className="text-xs text-slate-400">
              Open-Vocabulary Detection &amp; Optical-Flow Studio
            </p>
          </div>
        </div>

        {/* Mode Switcher */}
        <div className="flex items-center rounded-xl border border-slate-800 bg-[#0d121d] p-1">
          <button
            type="button"
            onClick={() => onModeChange("camera")}
            className={`flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-xs font-medium transition ${
              mode === "camera"
                ? "bg-amber-400 text-slate-950 shadow-sm"
                : "text-slate-300 hover:text-white"
            }`}
          >
            <Camera className="h-3.5 w-3.5" />
            Live Camera
          </button>
          <button
            type="button"
            onClick={() => onModeChange("image")}
            className={`flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-xs font-medium transition ${
              mode === "image"
                ? "bg-amber-400 text-slate-950 shadow-sm"
                : "text-slate-300 hover:text-white"
            }`}
          >
            <ImageIcon className="h-3.5 w-3.5" />
            Image Studio
          </button>
        </div>

        {/* Hardware & Engine Status */}
        <div className="relative flex items-center gap-2">
          {online && models && (
            <div className="hidden items-center gap-1.5 md:flex">
              <EngineBadge label="Florence-2" active={models.florence_enabled} />
              <EngineBadge label="Grounding DINO" active={models.grounding_dino_enabled} />
              <EngineBadge label="RT-DETR" active={models.rt_detr_enabled} />
            </div>
          )}

          <button
            type="button"
            onClick={() => setPopoverOpen((v) => !v)}
            className={`flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium transition ${
              online
                ? "border-teal-500/30 bg-teal-500/10 text-teal-300 hover:bg-teal-500/20"
                : "border-rose-500/30 bg-rose-500/10 text-rose-300 hover:bg-rose-500/20"
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                online ? "bg-teal-400 animate-pulse" : "bg-rose-400"
              }`}
            />
            <Cpu className="h-3.5 w-3.5 opacity-80" />
            <span>{computeLabel}</span>
          </button>

          {popoverOpen && (
            <div className="absolute right-0 top-12 z-40 w-80 rounded-2xl border border-slate-800 bg-[#0d121d] p-4 shadow-2xl">
              <form onSubmit={handleSaveApi} className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
                    <Server className="h-3.5 w-3.5 text-teal-400" />
                    Backend Connection
                  </span>
                  <button
                    type="button"
                    onClick={onRefreshStatus}
                    className="text-slate-400 hover:text-slate-200"
                    title="Refresh status"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                  </button>
                </div>

                <div>
                  <label className="mb-1 block text-[11px] text-slate-400">
                    API Base URL (blank = same origin)
                  </label>
                  <input
                    type="url"
                    value={apiInput}
                    onChange={(e) => setApiInput(e.target.value)}
                    placeholder="http://127.0.0.1:8000"
                    className="w-full rounded-lg border border-slate-700 bg-[#07090f] px-3 py-1.5 text-xs text-slate-100 placeholder-slate-500 focus:border-amber-400 focus:outline-none"
                  />
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="submit"
                    className="flex-1 rounded-lg bg-amber-400 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-amber-300"
                  >
                    Save &amp; Reconnect
                  </button>
                  <button
                    type="button"
                    disabled={warming || !online}
                    onClick={handleWarmup}
                    className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
                  >
                    <Zap className="h-3 w-3 text-amber-400" />
                    {warming ? "Warming..." : "Warmup"}
                  </button>
                </div>

                {warmMsg && (
                  <p className="rounded-lg bg-slate-900/90 px-2.5 py-1.5 text-[11px] text-teal-300">
                    {warmMsg}
                  </p>
                )}

                {models && (
                  <div className="border-t border-slate-800 pt-2.5 text-[11px] text-slate-400">
                    <div className="flex justify-between">
                      <span>Weights loaded</span>
                      <span className="font-mono text-slate-200">
                        {models.models_loaded ? "Yes" : "Lazy (on 1st run)"}
                      </span>
                    </div>
                    <div className="mt-1 flex justify-between">
                      <span>Inference max side</span>
                      <span className="font-mono text-slate-200">
                        {models.inference_max_side}px
                      </span>
                    </div>
                  </div>
                )}
              </form>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}

function EngineBadge({ label, active }) {
  return (
    <span
      className={`rounded-md border px-2 py-0.5 text-[11px] font-medium ${
        active
          ? "border-slate-700/80 bg-slate-900 text-slate-300"
          : "border-slate-800/50 bg-slate-950 text-slate-600"
      }`}
    >
      {label}
    </span>
  );
}
