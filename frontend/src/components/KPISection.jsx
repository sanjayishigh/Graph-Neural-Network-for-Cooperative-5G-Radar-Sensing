import React from 'react';
import {
  Radio,
  Crosshair,
  Percent,
  MapPin,
  ShieldAlert,
  ShieldCheck
} from 'lucide-react';

export default function KPISection({ frameData, isLiveInference }) {
  const gnnPred = frameData?.gnn_prediction;
  const baselines = frameData?.baselines;

  const isDetected = gnnPred?.target_detected ?? false;
  const confidence = (gnnPred?.detection_probability ?? 0) * 100;
  const predX = gnnPred?.predicted_x != null ? gnnPred.predicted_x.toFixed(2) : '--';
  const predY = gnnPred?.predicted_y != null ? gnnPred.predicted_y.toFixed(2) : '--';
  const locError = gnnPred?.localization_error != null ? gnnPred.localization_error.toFixed(3) : null;
  const fusionError = baselines?.confidence_weighted_fusion?.localization_error != null
    ? baselines.confidence_weighted_fusion.localization_error.toFixed(3)
    : null;
  const r0Error = baselines?.single_radar_0?.localization_error != null
    ? baselines.single_radar_0.localization_error.toFixed(3)
    : null;

  return (
    <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-5 gap-3">
      {/* 1. Active Radar Nodes */}
      <div className="bg-[#1F2937] border border-[#374151] p-3.5 rounded-[6px] flex flex-col justify-between">
        <div className="flex items-center justify-between text-[#9CA3AF] text-[13px] font-medium">
          <span>Active Radar Nodes</span>
          <Radio className="w-4 h-4 text-[#4F7CAC]" />
        </div>
        <div className="mt-2 flex items-baseline gap-1.5">
          <span className="text-[26px] font-semibold text-[#F3F4F6]">5</span>
          <span className="text-[12px] text-[#9CA3AF]">/ 5 nodes</span>
        </div>
        <div className="mt-1 text-[12px] text-[#9CA3AF] font-mono">
          7 communication links
        </div>
      </div>

      {/* 2. Target Detection Status */}
      <div className="bg-[#1F2937] border border-[#374151] p-3.5 rounded-[6px] flex flex-col justify-between">
        <div className="flex items-center justify-between text-[#9CA3AF] text-[13px] font-medium">
          <span>Detection Status</span>
          {isDetected ? (
            <ShieldCheck className="w-4 h-4 text-[#3F9B7A]" />
          ) : (
            <ShieldAlert className="w-4 h-4 text-[#D4A24C]" />
          )}
        </div>
        <div className="mt-2 flex items-baseline gap-2">
          <span className={`text-[18px] font-semibold tracking-tight ${
            isDetected ? 'text-[#3F9B7A]' : 'text-[#D4A24C]'
          }`}>
            {isDetected ? 'Target Detected' : 'No detection'}
          </span>
        </div>
        <div className="mt-1 text-[12px] text-[#9CA3AF]">
          Threshold: &ge; 0.50 probability
        </div>
      </div>

      {/* 3. Detection Confidence */}
      <div className="bg-[#1F2937] border border-[#374151] p-3.5 rounded-[6px] flex flex-col justify-between">
        <div className="flex items-center justify-between text-[#9CA3AF] text-[13px] font-medium">
          <span>Detection Confidence</span>
          <Percent className="w-4 h-4 text-[#4F7CAC]" />
        </div>
        <div className="mt-2 flex items-baseline gap-1">
          <span className="text-[26px] font-semibold text-[#F3F4F6] font-mono">
            {confidence.toFixed(1)}
          </span>
          <span className="text-[13px] text-[#9CA3AF]">%</span>
        </div>
        <div className="mt-1 w-full bg-[#151C29] rounded-full h-1.5 overflow-hidden">
          <div
            className="bg-[#4F7CAC] h-1.5 rounded-full transition-all duration-200"
            style={{ width: `${Math.min(100, Math.max(0, confidence))}%` }}
          />
        </div>
      </div>

      {/* 4. Predicted Position */}
      <div className="bg-[#1F2937] border border-[#374151] p-3.5 rounded-[6px] flex flex-col justify-between">
        <div className="flex items-center justify-between text-[#9CA3AF] text-[13px] font-medium">
          <span>Predicted Position</span>
          <MapPin className="w-4 h-4 text-[#4F7CAC]" />
        </div>
        <div className="mt-2 flex items-baseline gap-1 font-mono">
          <span className="text-[18px] font-semibold text-[#F3F4F6]">({predX}, {predY})</span>
          <span className="text-[12px] text-[#9CA3AF]">m</span>
        </div>
        <div className="mt-1 text-[12px] text-[#9CA3AF] font-mono truncate">
          &Delta;X: {gnnPred?.correction_delta_x != null ? gnnPred.correction_delta_x.toFixed(2) : '0'}m | 
          &Delta;Y: {gnnPred?.correction_delta_y != null ? gnnPred.correction_delta_y.toFixed(2) : '0'}m
        </div>
      </div>

      {/* 5. Localization Error */}
      <div className="bg-[#1F2937] border border-[#374151] p-3.5 rounded-[6px] flex flex-col justify-between">
        <div className="flex items-center justify-between text-[#9CA3AF] text-[13px] font-medium">
          <span>{isLiveInference ? "Operational Mode" : "Localization Error"}</span>
          <Crosshair className="w-4 h-4 text-[#4F7CAC]" />
        </div>
        <div className="mt-2 flex items-baseline gap-1.5 font-mono">
          {locError != null && !isLiveInference ? (
            <>
              <span className="text-[26px] font-semibold text-[#F3F4F6]">{locError}</span>
              <span className="text-[12px] text-[#9CA3AF]">m</span>
            </>
          ) : (
            <span className="text-[15px] text-[#9CA3AF]">Live (No GT)</span>
          )}
        </div>
        <div className="mt-1 text-[12px] text-[#9CA3AF] font-mono truncate">
          {locError != null && !isLiveInference ? (
            <span>Fusion: {fusionError}m | R0: {r0Error}m</span>
          ) : (
            <span>Ground truth in replay mode</span>
          )}
        </div>
      </div>
    </div>
  );
}
