import React, { useState } from 'react';
import {
  Layers,
  Cpu,
  Download,
  FileJson,
  FileSpreadsheet,
  Play
} from 'lucide-react';

export default function SystemSettings({
  networkData,
  showLinks,
  setShowLinks,
  showEstimates,
  setShowEstimates,
  showFusion,
  setShowFusion,
  showGroundTruth,
  setShowGroundTruth,
  onExportJSON,
  onExportCSV,
  onExportSimulationResults,
  onTestLiveInference,
}) {
  const [testSnr, setTestSnr] = useState(15.0);
  const [testVel, setTestVel] = useState(0.2);
  const [testConf, setTestConf] = useState(0.85);
  const commRadius = networkData?.communication_radius ?? 65;
  const linkCount = networkData?.communication_links?.length ?? 7;

  const handleRunCustomTest = () => {
    const customSensors = [
      { sensor_id: 0, sensor_x: 5.0, sensor_y: 5.0, estimated_x: 48.0, estimated_y: 39.5, radial_velocity: testVel, snr: testSnr, detection_confidence: testConf },
      { sensor_id: 1, sensor_x: 50.0, sensor_y: 5.0, estimated_x: 50.2, estimated_y: 40.8, radial_velocity: testVel, snr: testSnr + 2, detection_confidence: testConf },
      { sensor_id: 2, sensor_x: 95.0, sensor_y: 5.0, estimated_x: 52.0, estimated_y: 40.1, radial_velocity: testVel, snr: testSnr - 1, detection_confidence: testConf - 0.1 },
      { sensor_id: 3, sensor_x: 20.0, sensor_y: 55.0, estimated_x: 49.5, estimated_y: 41.2, radial_velocity: testVel, snr: testSnr + 1, detection_confidence: testConf },
      { sensor_id: 4, sensor_x: 80.0, sensor_y: 55.0, estimated_x: 51.5, estimated_y: 40.5, radial_velocity: testVel, snr: testSnr, detection_confidence: testConf - 0.05 },
    ];
    onTestLiveInference(customSensors);
  };

  return (
    <div className="space-y-4">
      {/* 1. Model Identity & System Architecture */}
      <div className="bg-[#1F2937] rounded-[6px] p-4 border border-[#374151]">
        <div className="flex items-center gap-2 mb-3 border-b border-[#374151] pb-2">
          <Cpu className="w-4 h-4 text-[#4F7CAC]" />
          <h3 className="text-[14px] font-semibold text-[#F3F4F6]">
            Model Specifications: Residual Cooperative GCN
          </h3>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
          <div className="bg-[#151C29] p-3 rounded-[6px] border border-[#374151]">
            <span className="text-[#9CA3AF] text-[11px] block">Architecture</span>
            <span className="text-[#F3F4F6] font-semibold mt-1 block">ResidualCooperativeGCN</span>
            <span className="text-[11px] text-[#9CA3AF] mt-0.5 block">Dual-head graph convolutional network</span>
          </div>

          <div className="bg-[#151C29] p-3 rounded-[6px] border border-[#374151]">
            <span className="text-[#9CA3AF] text-[11px] block">Topology & Dimension</span>
            <span className="text-[#F3F4F6] font-semibold mt-1 block">5 Nodes &bull; 7 Features &bull; 64-Embedding</span>
            <span className="text-[11px] text-[#9CA3AF] mt-0.5 block">Full-duplex mesh adjacency (radius {commRadius}m)</span>
          </div>

          <div className="bg-[#151C29] p-3 rounded-[6px] border border-[#374151]">
            <span className="text-[#9CA3AF] text-[11px] block">Baseline Fusion</span>
            <span className="text-[#8B7BA8] font-semibold mt-1 block">Confidence-Weighted Local XY</span>
            <span className="text-[11px] text-[#9CA3AF] mt-0.5 block">Learned residual spatial offset</span>
          </div>
        </div>

        <div className="mt-3 p-3 rounded-[6px] bg-[#151C29] border border-[#374151] text-[12px] text-[#9CA3AF]">
          <strong>Notice:</strong> This software platform is an algorithmic machine-learning demonstration using synthetic multi-static radar observations. It does not interface with physical RF hardware or live cellular equipment.
        </div>
      </div>

      {/* 2. Visual Layer Toggles */}
      <div className="bg-[#1F2937] rounded-[6px] p-4 border border-[#374151]">
        <div className="flex items-center gap-2 mb-3 border-b border-[#374151] pb-2">
          <Layers className="w-4 h-4 text-[#4F7CAC]" />
          <h3 className="text-[13px] font-semibold text-[#F3F4F6]">
            Display Layers
          </h3>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs">
          <label className="flex items-center justify-between p-2.5 rounded-[4px] bg-[#151C29] border border-[#374151] cursor-pointer hover:bg-[#273244]/40">
            <span className="text-[#D1D5DB]">Communication Links ({linkCount} Mesh Edges)</span>
            <input
              type="checkbox"
              checked={showLinks}
              onChange={(e) => setShowLinks(e.target.checked)}
              className="accent-[#4F7CAC] w-4 h-4"
            />
          </label>

          <label className="flex items-center justify-between p-2.5 rounded-[4px] bg-[#151C29] border border-[#374151] cursor-pointer hover:bg-[#273244]/40">
            <span className="text-[#D1D5DB]">Individual Radar Estimation Rays</span>
            <input
              type="checkbox"
              checked={showEstimates}
              onChange={(e) => setShowEstimates(e.target.checked)}
              className="accent-[#4F7CAC] w-4 h-4"
            />
          </label>

          <label className="flex items-center justify-between p-2.5 rounded-[4px] bg-[#151C29] border border-[#374151] cursor-pointer hover:bg-[#273244]/40">
            <span className="text-[#D1D5DB]">Confidence-Weighted Fusion Marker</span>
            <input
              type="checkbox"
              checked={showFusion}
              onChange={(e) => setShowFusion(e.target.checked)}
              className="accent-[#4F7CAC] w-4 h-4"
            />
          </label>

          <label className="flex items-center justify-between p-2.5 rounded-[4px] bg-[#151C29] border border-[#374151] cursor-pointer hover:bg-[#273244]/40">
            <span className="text-[#D1D5DB]">Ground Truth Target (Replay Mode)</span>
            <input
              type="checkbox"
              checked={showGroundTruth}
              onChange={(e) => setShowGroundTruth(e.target.checked)}
              className="accent-[#4F7CAC] w-4 h-4"
            />
          </label>
        </div>
      </div>

      {/* 3. Export Actions */}
      <div className="bg-[#1F2937] rounded-[6px] p-4 border border-[#374151]">
        <div className="flex items-center gap-2 mb-3 border-b border-[#374151] pb-2">
          <Download className="w-4 h-4 text-[#4F7CAC]" />
          <h3 className="text-[13px] font-semibold text-[#F3F4F6]">
            Data Export
          </h3>
        </div>

        <div className="flex flex-wrap gap-2.5">
          <button
            onClick={onExportJSON}
            className="flex items-center gap-2 px-3 py-1.5 rounded-[6px] bg-[#151C29] border border-[#374151] hover:border-[#4F7CAC] text-xs font-mono text-[#F3F4F6] transition-colors"
          >
            <FileJson className="w-4 h-4 text-[#4F7CAC]" />
            <span>Export Frame JSON</span>
          </button>

          <button
            onClick={onExportCSV}
            className="flex items-center gap-2 px-3 py-1.5 rounded-[6px] bg-[#151C29] border border-[#374151] hover:border-[#3F9B7A] text-xs font-mono text-[#F3F4F6] transition-colors"
          >
            <FileSpreadsheet className="w-4 h-4 text-[#3F9B7A]" />
            <span>Export Metrics (CSV)</span>
          </button>

          <button
            onClick={onExportSimulationResults}
            className="flex items-center gap-2 px-3 py-1.5 rounded-[6px] bg-[#151C29] border border-[#374151] hover:border-[#8B7BA8] text-xs font-mono text-[#F3F4F6] transition-colors"
          >
            <Download className="w-4 h-4 text-[#8B7BA8]" />
            <span>Export History JSON</span>
          </button>
        </div>
      </div>

      {/* 4. Live Custom Inference Testing Tool */}
      <div className="bg-[#1F2937] rounded-[6px] p-4 border border-[#374151]">
        <div className="flex items-center justify-between mb-3 border-b border-[#374151] pb-2">
          <div className="flex items-center gap-2">
            <Play className="w-4 h-4 text-[#4F7CAC]" />
            <h3 className="text-[13px] font-semibold text-[#F3F4F6]">
              Live Inference Test (POST /predict)
            </h3>
          </div>
          <span className="text-[11px] text-[#9CA3AF] bg-[#151C29] px-2 py-0.5 rounded-[4px] border border-[#374151]">
            Operational Mode
          </span>
        </div>

        <p className="text-[12px] text-[#9CA3AF] mb-3">
          Sends custom five-node radar observations to the trained model endpoint without ground truth access.
        </p>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mb-3 text-xs font-mono">
          <div>
            <label className="text-[11px] text-[#9CA3AF] block mb-1">Base SNR (dB):</label>
            <input
              type="number"
              value={testSnr}
              onChange={(e) => setTestSnr(parseFloat(e.target.value))}
              className="w-full bg-[#151C29] border border-[#374151] rounded-[4px] p-1.5 text-[#F3F4F6]"
            />
          </div>

          <div>
            <label className="text-[11px] text-[#9CA3AF] block mb-1">Radial Velocity (m/s):</label>
            <input
              type="number"
              step="0.05"
              value={testVel}
              onChange={(e) => setTestVel(parseFloat(e.target.value))}
              className="w-full bg-[#151C29] border border-[#374151] rounded-[4px] p-1.5 text-[#F3F4F6]"
            />
          </div>

          <div>
            <label className="text-[11px] text-[#9CA3AF] block mb-1">Local Confidence (0–1.0):</label>
            <input
              type="number"
              step="0.05"
              min="0"
              max="1"
              value={testConf}
              onChange={(e) => setTestConf(parseFloat(e.target.value))}
              className="w-full bg-[#151C29] border border-[#374151] rounded-[4px] p-1.5 text-[#F3F4F6]"
            />
          </div>
        </div>

        <button
          onClick={handleRunCustomTest}
          className="flex items-center gap-2 px-3.5 py-1.5 rounded-[6px] bg-[#4F7CAC] hover:bg-[#4F7CAC]/90 text-white font-medium text-xs transition-colors"
        >
          <Play className="w-3.5 h-3.5 fill-current" />
          <span>Execute Inference via /predict</span>
        </button>
      </div>
    </div>
  );
}
