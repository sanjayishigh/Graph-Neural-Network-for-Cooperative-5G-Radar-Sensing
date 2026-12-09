import React from 'react';
import {
  Play,
  Pause,
  RotateCcw,
  SkipForward,
  SkipBack,
  FileJson,
  FileSpreadsheet,
  Activity,
  Radio,
  RefreshCw
} from 'lucide-react';

export default function TopNavbar({
  collapsed,
  currentFrame,
  totalFrames,
  isPlaying,
  setIsPlaying,
  onStepForward,
  onStepBackward,
  onReset,
  backendOnline,
  onRefreshStatus,
  onExportJSON,
  onExportCSV,
  isLiveInference,
}) {
  return (
    <header
      className={`fixed top-0 right-0 h-14 z-20 border-b border-[#374151] bg-[#151C29] px-5 flex items-center justify-between transition-all duration-200 ${
        collapsed ? 'left-16' : 'left-60'
      }`}
    >
      {/* Left: Simulation & Network Status Badge */}
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-2 px-2.5 py-1 rounded-[6px] bg-[#1F2937] border border-[#374151] text-[12px]">
          <Radio className="w-3.5 h-3.5 text-[#4F7CAC]" />
          <span className="text-[#9CA3AF]">Nodes:</span>
          <span className="font-mono font-medium text-[#F3F4F6]">5</span>
          <span className="text-[#374151]">|</span>
          <span className="text-[#9CA3AF]">Links:</span>
          <span className="font-mono font-medium text-[#F3F4F6]">7</span>
        </div>

        <div className="hidden md:flex items-center gap-2 px-2.5 py-1 rounded-[6px] bg-[#1F2937] border border-[#374151] text-[12px]">
          <Activity className="w-3.5 h-3.5 text-[#4F7CAC]" />
          <span className="text-[#9CA3AF]">Mode:</span>
          <span className="text-[#F3F4F6] font-medium">
            {isLiveInference ? "Live Inference" : "Dataset Replay"}
          </span>
        </div>

        <div className="flex items-center gap-2 px-2.5 py-1 rounded-[6px] bg-[#1F2937] border border-[#374151] text-[12px] font-mono">
          <span className="text-[#9CA3AF]">Frame:</span>
          <span className="text-[#F3F4F6] font-medium">{currentFrame.toLocaleString()}</span>
          <span className="text-[#374151]">/</span>
          <span className="text-[#9CA3AF]">{totalFrames.toLocaleString()}</span>
        </div>
      </div>

      {/* Center: Playback Quick Controller */}
      <div className="flex items-center gap-1 bg-[#1F2937] border border-[#374151] p-1 rounded-[6px]">
        <button
          onClick={onReset}
          className="p-1 rounded-[4px] hover:bg-[#273244] text-[#9CA3AF] hover:text-[#F3F4F6] transition-colors"
          title="Reset to Frame 0"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>

        <button
          onClick={onStepBackward}
          disabled={currentFrame <= 0 || isPlaying}
          className="p-1 rounded-[4px] hover:bg-[#273244] text-[#9CA3AF] hover:text-[#F3F4F6] disabled:opacity-30 transition-colors"
          title="Previous frame"
        >
          <SkipBack className="w-3.5 h-3.5" />
        </button>

        <button
          onClick={() => setIsPlaying(!isPlaying)}
          className={`flex items-center gap-1.5 px-3 py-1 rounded-[4px] text-[12px] font-medium transition-colors ${
            isPlaying
              ? 'bg-[#273244] text-[#D4A24C] border border-[#D4A24C]/40 hover:bg-[#273244]/80'
              : 'bg-[#4F7CAC] text-[#F3F4F6] hover:bg-[#4F7CAC]/90'
          }`}
          title="Play / Pause"
        >
          {isPlaying ? (
            <>
              <Pause className="w-3 h-3 fill-current" />
              <span>Pause</span>
            </>
          ) : (
            <>
              <Play className="w-3 h-3 fill-current" />
              <span>Run</span>
            </>
          )}
        </button>

        <button
          onClick={onStepForward}
          disabled={currentFrame >= totalFrames - 1 || isPlaying}
          className="p-1 rounded-[4px] hover:bg-[#273244] text-[#9CA3AF] hover:text-[#F3F4F6] disabled:opacity-30 transition-colors"
          title="Next frame"
        >
          <SkipForward className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Right: Export & Connection Controls */}
      <div className="flex items-center gap-2">
        <button
          onClick={onExportJSON}
          className="hidden lg:flex items-center gap-1.5 px-2.5 py-1 rounded-[6px] bg-[#1F2937] border border-[#374151] hover:border-[#4F7CAC] text-[#9CA3AF] hover:text-[#F3F4F6] text-[12px] transition-colors"
          title="Export current frame as JSON"
        >
          <FileJson className="w-3.5 h-3.5 text-[#4F7CAC]" />
          <span>Export JSON</span>
        </button>

        <button
          onClick={onExportCSV}
          className="hidden lg:flex items-center gap-1.5 px-2.5 py-1 rounded-[6px] bg-[#1F2937] border border-[#374151] hover:border-[#3F9B7A] text-[#9CA3AF] hover:text-[#F3F4F6] text-[12px] transition-colors"
          title="Export evaluation metrics as CSV"
        >
          <FileSpreadsheet className="w-3.5 h-3.5 text-[#3F9B7A]" />
          <span>Export CSV</span>
        </button>

        <button
          onClick={onRefreshStatus}
          className="p-1.5 rounded-[6px] bg-[#1F2937] border border-[#374151] hover:bg-[#273244] text-[#9CA3AF] hover:text-[#F3F4F6] text-[12px] transition-colors"
          title="Check backend status"
        >
          <RefreshCw className="w-3.5 h-3.5" />
        </button>
      </div>
    </header>
  );
}
