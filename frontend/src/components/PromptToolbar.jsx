import React from "react";
import { Search, X, SlidersHorizontal } from "lucide-react";

export default function PromptToolbar({
  query,
  onQueryChange,
  onApplyPrompt,
  profile,
  onProfileChange,
  tiling,
  onTilingChange,
  mode,
}) {
  const handleKeyDown = (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      onApplyPrompt(query);
    }
  };

  return (
    <section className="rounded-2xl border border-slate-800/80 bg-[#0d121d] p-3.5 shadow-lg">
      <div className="flex flex-col gap-3 lg:flex-row lg:items-center">
        {/* Prompt Input */}
        <div className="relative flex flex-1 items-center">
          <Search className="pointer-events-none absolute left-3 h-4 w-4 text-slate-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Describe what to detect (e.g. red mug, laptop) or leave blank for open discovery..."
            className="w-full rounded-xl border border-slate-700/80 bg-[#07090f] py-2 pl-9 pr-9 text-sm text-slate-100 placeholder-slate-500 focus:border-amber-400 focus:outline-none"
          />
          {query && (
            <button
              type="button"
              onClick={() => {
                onQueryChange("");
                onApplyPrompt("");
              }}
              className="absolute right-2.5 rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
              title="Clear target prompt"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        {/* Profile & Controls */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => onApplyPrompt(query)}
            className="rounded-xl bg-amber-400 px-3.5 py-2 text-xs font-semibold text-slate-950 transition hover:bg-amber-300"
          >
            {query.trim() ? "Find Targets" : "Discover All"}
          </button>

          <div className="flex items-center gap-1.5 rounded-xl border border-slate-700/80 bg-[#07090f] px-2.5 py-1.5">
            <SlidersHorizontal className="h-3.5 w-3.5 text-slate-400" />
            <select
              value={profile}
              onChange={(e) => onProfileChange(e.target.value)}
              aria-label="Detection profile"
              className="bg-transparent text-xs font-medium text-slate-200 focus:outline-none"
            >
              <option value="balanced" className="bg-[#0d121d]">
                Balanced
              </option>
              <option value="comprehensive" className="bg-[#0d121d]">
                Comprehensive
              </option>
              <option value="high_recall" className="bg-[#0d121d]">
                High Recall
              </option>
            </select>
          </div>

          {mode === "image" && (
            <label className="flex cursor-pointer items-center gap-2 rounded-xl border border-slate-700/80 bg-[#07090f] px-3 py-2 text-xs font-medium text-slate-300 hover:border-slate-600">
              <input
                type="checkbox"
                checked={tiling}
                onChange={(e) => onTilingChange(e.target.checked)}
                className="h-3.5 w-3.5 accent-amber-400"
              />
              2×2 Tiling
            </label>
          )}
        </div>
      </div>
    </section>
  );
}
