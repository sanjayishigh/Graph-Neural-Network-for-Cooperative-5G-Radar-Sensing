import React from 'react';
import {
  Play,
  Pause,
  RotateCcw,
  SkipForward,
  SkipBack,
  Gauge,
  Film
} from 'lucide-react';

const SPEED_OPTIONS = [0.5, 1, 2, 4];

export default function SimulationControls({
  currentFrame,
  setCurrentFrame,
  totalFrames,
  isPlaying,
  setIsPlaying,
  playbackSpeed,
  setPlaybackSpeed,
  onStepForward,
  onStepBackward,
  onReset,
  loading,
}) {
  return (
    <div className="bg-[#1F2937] rounded-[6px] p-3.5 flex flex-col gap-3 font-mono border border-[#374151]">
      {/* Header & Speed selector */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#374151] pb-2">
        <div className="flex items-center gap-2">
          <Film className="w-4 h-4 text-[#4F7CAC]" />
          <span className="text-[13px] font-semibold text-[#F3F4F6] font-sans">
            Simulation Playback
          </span>
        </div>

        {/* Playback speed buttons */}
        <div className="flex items-center gap-1.5 text-xs">
          <span className="text-[#9CA3AF] text-[11px] flex items-center gap-1">
            <Gauge className="w-3.5 h-3.5 text-[#9CA3AF]" /> Speed:
          </span>
          <div className="flex bg-[#151C29] border border-[#374151] rounded-[6px] p-0.5">
            {SPEED_OPTIONS.map((spd) => (
              <button
                key={spd}
                onClick={() => setPlaybackSpeed(spd)}
                className={`px-2 py-0.5 rounded-[4px] text-[11px] transition-colors ${
                  playbackSpeed === spd
                    ? 'bg-[#273244] text-[#F3F4F6] font-medium border border-[#4F7CAC]'
                    : 'text-[#9CA3AF] hover:text-[#F3F4F6]'
                }`}
              >
                {spd}x
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Main Controls Row */}
      <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-center">
        {/* Buttons */}
        <div className="md:col-span-4 flex items-center gap-2">
          <button
            onClick={onReset}
            disabled={loading}
            className="p-2 rounded-[6px] bg-[#151C29] border border-[#374151] hover:bg-[#273244] text-[#9CA3AF] hover:text-[#F3F4F6] text-xs transition-colors"
            title="Reset to frame 0"
          >
            <RotateCcw className="w-4 h-4" />
          </button>

          <button
            onClick={onStepBackward}
            disabled={currentFrame <= 0 || isPlaying || loading}
            className="p-2 rounded-[6px] bg-[#151C29] border border-[#374151] hover:bg-[#273244] text-[#9CA3AF] hover:text-[#F3F4F6] disabled:opacity-30 text-xs transition-colors"
            title="Previous frame"
          >
            <SkipBack className="w-4 h-4" />
          </button>

          <button
            onClick={() => setIsPlaying(!isPlaying)}
            className={`flex-1 flex items-center justify-center gap-2 py-2 px-4 rounded-[6px] text-[12px] font-medium font-sans transition-colors ${
              isPlaying
                ? 'bg-[#273244] text-[#D4A24C] border border-[#D4A24C]/40 hover:bg-[#273244]/80'
                : 'bg-[#4F7CAC] text-[#F3F4F6] hover:bg-[#4F7CAC]/90'
            }`}
          >
            {isPlaying ? (
              <>
                <Pause className="w-4 h-4 fill-current" />
                <span>Pause</span>
              </>
            ) : (
              <>
                <Play className="w-4 h-4 fill-current" />
                <span>Start Simulation</span>
              </>
            )}
          </button>

          <button
            onClick={onStepForward}
            disabled={currentFrame >= totalFrames - 1 || isPlaying || loading}
            className="p-2 rounded-[6px] bg-[#151C29] border border-[#374151] hover:bg-[#273244] text-[#9CA3AF] hover:text-[#F3F4F6] disabled:opacity-30 text-xs transition-colors"
            title="Next frame"
          >
            <SkipForward className="w-4 h-4" />
          </button>
        </div>

        {/* Frame Scrubber Slider */}
        <div className="md:col-span-6 flex flex-col gap-1">
          <div className="flex justify-between items-center text-[11px] text-[#9CA3AF]">
            <span>Timeline</span>
            <span className="text-[#F3F4F6] font-medium">
              Frame {currentFrame.toLocaleString()} / {(totalFrames - 1).toLocaleString()}
            </span>
          </div>
          <input
            type="range"
            min="0"
            max={totalFrames - 1}
            value={currentFrame}
            onChange={(e) => {
              setCurrentFrame(parseInt(e.target.value, 10));
              if (isPlaying) setIsPlaying(false);
            }}
            className="w-full h-1.5 bg-[#151C29] rounded-[4px] appearance-none cursor-pointer accent-[#4F7CAC]"
          />
        </div>

        {/* Direct Frame Input */}
        <div className="md:col-span-2 flex items-center justify-end gap-1.5 text-xs">
          <span className="text-[#9CA3AF] text-[11px]">Jump:</span>
          <input
            type="number"
            min="0"
            max={totalFrames - 1}
            value={currentFrame}
            onChange={(e) => {
              const val = parseInt(e.target.value, 10);
              if (!isNaN(val) && val >= 0 && val < totalFrames) {
                setCurrentFrame(val);
                if (isPlaying) setIsPlaying(false);
              }
            }}
            className="w-16 bg-[#151C29] border border-[#374151] text-[#F3F4F6] rounded-[4px] px-1.5 py-1 text-center text-xs focus:outline-none focus:border-[#4F7CAC]"
          />
        </div>
      </div>
    </div>
  );
}
