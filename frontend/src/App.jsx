import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle } from "lucide-react";
import TopBar from "./components/TopBar.jsx";
import PromptToolbar from "./components/PromptToolbar.jsx";
import CameraViewport from "./components/CameraViewport.jsx";
import ImageViewport from "./components/ImageViewport.jsx";
import InspectorPanel from "./components/InspectorPanel.jsx";
import { fetchBackendStatus } from "./lib/api.js";

export default function App() {
  const [mode, setMode] = useState("camera");
  const [status, setStatus] = useState({ online: false, models: null });
  const [query, setQuery] = useState("");
  const [profile, setProfile] = useState("balanced");
  const [tiling, setTiling] = useState(false);
  const [applySignal, setApplySignal] = useState(0);
  const [error, setError] = useState("");

  const [cameraResult, setCameraResult] = useState(null);
  const [imageResult, setImageResult] = useState(null);

  const [selectedIndices, setSelectedIndices] = useState(() => new Set());
  const [selectedLabels, setSelectedLabels] = useState(() => new Set());
  const [showAll, setShowAll] = useState(false);

  const refreshStatus = useCallback(async () => {
    try {
      const next = await fetchBackendStatus();
      setStatus(next);
    } catch {
      setStatus({ online: false, models: null });
    }
  }, []);

  useEffect(() => {
    refreshStatus();
  }, [refreshStatus]);

  const handleModeChange = (nextMode) => {
    setMode(nextMode);
    setError("");
    setSelectedIndices(new Set());
    setSelectedLabels(new Set());
    setShowAll(false);
    setProfile(nextMode === "camera" ? "balanced" : "comprehensive");
  };

  const handleApplyPrompt = () => {
    setSelectedIndices(new Set());
    setSelectedLabels(new Set());
    setShowAll(false);
    setApplySignal((n) => n + 1);
  };

  const handleSelectDetection = (idx, det) => {
    setShowAll(false);
    if (mode === "camera") {
      const norm = String(det.label || "").trim().toLowerCase();
      setSelectedLabels((prev) => (prev.has(norm) ? new Set() : new Set([norm])));
    } else {
      setSelectedIndices((prev) => (prev.has(idx) ? new Set() : new Set([idx])));
    }
  };

  const handlePointAll = () => {
    setSelectedIndices(new Set());
    setSelectedLabels(new Set());
    setShowAll(true);
  };

  const handleClearSelection = () => {
    setSelectedIndices(new Set());
    setSelectedLabels(new Set());
    setShowAll(false);
  };

  const activeData = mode === "camera" ? cameraResult : imageResult;

  return (
    <div className="min-h-screen bg-[#07090f] text-slate-100">
      <TopBar
        mode={mode}
        onModeChange={handleModeChange}
        status={status}
        onRefreshStatus={refreshStatus}
      />

      <main className="mx-auto flex max-w-[1600px] flex-col gap-4 p-4">
        <PromptToolbar
          query={query}
          onQueryChange={setQuery}
          onApplyPrompt={handleApplyPrompt}
          profile={profile}
          onProfileChange={setProfile}
          tiling={tiling}
          onTilingChange={setTiling}
          mode={mode}
        />

        {error && (
          <div className="flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
            <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
            <span>{error}</span>
          </div>
        )}

        <div className="grid grid-cols-1 gap-4 md:grid-cols-[1fr_340px] lg:grid-cols-[1fr_380px]">
          <div>
            {mode === "camera" ? (
              <CameraViewport
                profile={profile}
                query={query}
                applySignal={applySignal}
                selectedLabels={selectedLabels}
                showAll={showAll}
                onSelectDetection={handleSelectDetection}
                onFrameResult={(res) => setCameraResult(res)}
                onError={setError}
              />
            ) : (
              <ImageViewport
                profile={profile}
                query={query}
                tiling={tiling}
                applySignal={applySignal}
                selectedIndices={selectedIndices}
                showAll={showAll}
                onSelectDetection={handleSelectDetection}
                onResult={(res) => {
                  if (!res) handleClearSelection();
                  setImageResult(res);
                }}
                onError={setError}
              />
            )}
          </div>

          <InspectorPanel
            data={activeData}
            mode={mode}
            selectedIndices={selectedIndices}
            selectedLabels={selectedLabels}
            showAll={showAll}
            onSelectDetection={handleSelectDetection}
            onPointAll={handlePointAll}
            onClearSelection={handleClearSelection}
          />
        </div>
      </main>
    </div>
  );
}
