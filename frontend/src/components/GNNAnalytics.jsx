import React from 'react';
import { Cpu, ArrowRight, Network, Binary } from 'lucide-react';

export default function GNNAnalytics({ frameData, networkData }) {
  const gnnPred = frameData?.gnn_prediction;
  const sensors = frameData?.sensors || networkData?.sensors || [];
  const adj = networkData?.adjacency_matrix || [
    [1, 1, 0, 1, 0],
    [1, 1, 1, 1, 1],
    [0, 1, 1, 0, 1],
    [1, 1, 0, 1, 1],
    [0, 1, 1, 1, 1],
  ];

  const commRadius = networkData?.communication_radius ?? 65;

  const correctionX = gnnPred?.correction_delta_x != null ? gnnPred.correction_delta_x.toFixed(4) : '--';
  const correctionY = gnnPred?.correction_delta_y != null ? gnnPred.correction_delta_y.toFixed(4) : '--';
  const rawDetProb =
    gnnPred?.detection_probability ??
    gnnPred?.detection_confidence ??
    frameData?.detection?.detection_probability ??
    frameData?.detection?.detection_confidence;
  const detProb = rawDetProb != null ? `${(Number(rawDetProb) * 100).toFixed(2)}%` : '--';
  const isTargetDetected =
    gnnPred?.target_detected ??
    frameData?.detection?.target_detected ??
    (rawDetProb != null ? Number(rawDetProb) >= 0.5 : null);

  return (
    <div className="space-y-4">
      {/* 1. Architecture Flow Pipeline Diagram */}
      <div className="bg-[#1F2937] rounded-[6px] p-4 border border-[#374151]">
        <div className="flex items-center gap-2 mb-3 border-b border-[#374151] pb-2">
          <Cpu className="w-4 h-4 text-[#4F7CAC]" />
          <h3 className="text-[14px] font-semibold text-[#F3F4F6]">
            Residual Cooperative GCN Architecture
          </h3>
        </div>

        {/* Pipeline Diagram Cards */}
        <div className="grid grid-cols-1 md:grid-cols-7 gap-2 items-center text-center font-mono">
          {/* Step 1: Input */}
          <div className="bg-[#151C29] border border-[#374151] p-3 rounded-[6px] flex flex-col items-center">
            <span className="text-[11px] text-[#4F7CAC] font-medium">Input Graph</span>
            <span className="text-xs font-semibold text-[#F3F4F6] mt-1">X &in; &Ropf;<sup>5&times;7</sup></span>
            <span className="text-[10px] text-[#9CA3AF] mt-0.5">5 radars &times; 7 feats</span>
          </div>

          <div className="hidden md:flex justify-center text-[#9CA3AF]">
            <ArrowRight className="w-4 h-4 text-[#4F7CAC]" />
          </div>

          {/* Step 2: GCN Conv 1 */}
          <div className="bg-[#151C29] border border-[#374151] p-3 rounded-[6px] flex flex-col items-center">
            <span className="text-[11px] text-[#4F7CAC] font-medium">GCN Layer 1</span>
            <span className="text-xs font-semibold text-[#F3F4F6] mt-1">7 &rarr; 32</span>
            <span className="text-[10px] text-[#9CA3AF] mt-0.5">&Acirc; &middot; X &middot; W<sub>1</sub> + ReLU</span>
          </div>

          <div className="hidden md:flex justify-center text-[#9CA3AF]">
            <ArrowRight className="w-4 h-4 text-[#4F7CAC]" />
          </div>

          {/* Step 3: GCN Conv 2 */}
          <div className="bg-[#151C29] border border-[#374151] p-3 rounded-[6px] flex flex-col items-center">
            <span className="text-[11px] text-[#4F7CAC] font-medium">GCN Layer 2</span>
            <span className="text-xs font-semibold text-[#F3F4F6] mt-1">32 &rarr; 64</span>
            <span className="text-[10px] text-[#9CA3AF] mt-0.5">&Acirc; &middot; H<sub>1</sub> &middot; W<sub>2</sub> + ReLU</span>
          </div>

          <div className="hidden md:flex justify-center text-[#9CA3AF]">
            <ArrowRight className="w-4 h-4 text-[#4F7CAC]" />
          </div>

          {/* Step 4: Global Mean Pooling */}
          <div className="bg-[#151C29] border border-[#374151] p-3 rounded-[6px] flex flex-col items-center">
            <span className="text-[11px] text-[#4F7CAC] font-medium">Global Pooling</span>
            <span className="text-xs font-semibold text-[#F3F4F6] mt-1">Mean(H<sub>2</sub>)</span>
            <span className="text-[10px] text-[#9CA3AF] mt-0.5">64-d embedding</span>
          </div>
        </div>

        {/* Dual Output Heads */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mt-3 pt-3 border-t border-[#374151] font-mono">
          {/* Head A: Detection Head */}
          <div className="bg-[#151C29] border border-[#374151] p-3 rounded-[6px]">
            <div className="flex items-center justify-between text-xs font-semibold text-[#3F9B7A] mb-1.5">
              <span>Detection Head</span>
              <span className="text-[10px] text-[#9CA3AF] bg-[#273244] px-1.5 py-0.5 rounded-[4px]">
                64 &rarr; 32 &rarr; 1 (Sigmoid)
              </span>
            </div>
            <div className="flex justify-between items-center text-xs">
              <span className="text-[#9CA3AF]">Detection Probability:</span>
              <div className="flex items-center gap-2">
                <span className={`font-semibold ${isTargetDetected === false ? 'text-[#D4A24C]' : 'text-[#3F9B7A]'}`}>
                  {detProb}
                </span>
                {isTargetDetected !== null && (
                  <span className={`text-[10px] px-1.5 py-0.5 rounded-[4px] border ${
                    isTargetDetected
                      ? 'bg-[#273244] text-[#3F9B7A] border-[#3F9B7A]/40'
                      : 'bg-[#273244] text-[#D4A24C] border-[#D4A24C]/40'
                  }`}>
                    {isTargetDetected ? 'Detected' : 'Below 50%'}
                  </span>
                )}
              </div>
            </div>
            <div className="text-[11px] text-[#9CA3AF] mt-1">
              Classifies presence of real moving target vs sensor clutter.
            </div>
          </div>

          {/* Head B: Residual Localization Head */}
          <div className="bg-[#151C29] border border-[#374151] p-3 rounded-[6px]">
            <div className="flex items-center justify-between text-xs font-semibold text-[#4F7CAC] mb-1.5">
              <span>Residual Correction Head</span>
              <span className="text-[10px] text-[#9CA3AF] bg-[#273244] px-1.5 py-0.5 rounded-[4px]">
                64 &rarr; 32 &rarr; 2 (Linear)
              </span>
            </div>
            <div className="flex justify-between items-center text-xs">
              <span className="text-[#9CA3AF]">Residual Offset:</span>
              <span className="text-[#4F7CAC] font-semibold">
                (&Delta;X: {correctionX}m, &Delta;Y: {correctionY}m)
              </span>
            </div>
            <div className="text-[11px] text-[#9CA3AF] mt-1">
              Output = Confidence_Weighted_Fusion + (&Delta;X, &Delta;Y) &middot; &sigma;<sub>y</sub>
            </div>
          </div>
        </div>
      </div>

      {/* 2. Adjacency Matrix & Node Features Inspection */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Adjacency Matrix */}
        <div className="bg-[#1F2937] rounded-[6px] p-4 border border-[#374151]">
          <div className="flex items-center justify-between mb-3 border-b border-[#374151] pb-2">
            <div className="flex items-center gap-2">
              <Network className="w-4 h-4 text-[#4F7CAC]" />
              <span className="text-[13px] font-semibold text-[#F3F4F6]">
                Adjacency Matrix (A &in; &Ropf;<sup>5&times;5</sup>)
              </span>
            </div>
            <span className="text-[11px] font-mono text-[#9CA3AF]">Radius: {Number(commRadius).toFixed(1)}m</span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs font-mono text-center border-collapse">
              <thead>
                <tr className="border-b border-[#374151] text-[#9CA3AF] text-[11px]">
                  <th className="p-1.5 text-left">Node</th>
                  {['R1', 'R2', 'R3', 'R4', 'R5'].map((r) => (
                    <th key={r} className="p-1.5 text-[#F3F4F6]">{r}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {adj.map((row, i) => (
                  <tr key={`adj-row-${i}`} className="border-b border-[#374151]/40 hover:bg-[#273244]/30">
                    <td className="p-1.5 text-left font-semibold text-[#4F7CAC]">R{i + 1}</td>
                    {row.map((val, j) => (
                      <td key={`adj-val-${i}-${j}`} className="p-1.5">
                        <span className={`inline-block w-6 py-0.5 rounded-[4px] text-[11px] ${
                          val > 0
                            ? i === j
                              ? 'bg-[#273244] text-[#9CA3AF]'
                              : 'bg-[#273244] text-[#F3F4F6] font-medium border border-[#374151]'
                            : 'text-[#4B5563]'
                        }`}>
                          {val}
                        </span>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-2 text-[11px] text-[#9CA3AF] font-mono">
            Value 1 indicates active full-duplex communication link between radar stations within {commRadius}m.
          </div>
        </div>

        {/* Current Node Features Table */}
        <div className="bg-[#1F2937] rounded-[6px] p-4 border border-[#374151]">
          <div className="flex items-center justify-between mb-3 border-b border-[#374151] pb-2">
            <div className="flex items-center gap-2">
              <Binary className="w-4 h-4 text-[#4F7CAC]" />
              <span className="text-[13px] font-semibold text-[#F3F4F6]">
                Current Frame Node Features (X)
              </span>
            </div>
            <span className="text-[11px] font-mono text-[#9CA3AF]">7 features per node</span>
          </div>

          <div className="overflow-x-auto max-h-56">
            <table className="w-full text-[11px] font-mono border-collapse text-right">
              <thead>
                <tr className="border-b border-[#374151] text-[#9CA3AF] text-[10px]">
                  <th className="p-1.5 text-left">Sensor</th>
                  <th className="p-1.5">Position</th>
                  <th className="p-1.5">Estimate</th>
                  <th className="p-1.5">V_rad</th>
                  <th className="p-1.5">SNR</th>
                  <th className="p-1.5">Conf</th>
                </tr>
              </thead>
              <tbody>
                {sensors.map((s, idx) => (
                  <tr key={`feat-row-${idx}`} className="border-b border-[#374151]/40 hover:bg-[#273244]/30">
                    <td className="p-1.5 text-left font-medium text-[#4F7CAC]">R{(s.sensor_id ?? idx) + 1}</td>
                    <td className="p-1.5 text-[#9CA3AF]">({s.sensor_x ?? s.x},{s.sensor_y ?? s.y})</td>
                    <td className="p-1.5 text-[#F3F4F6]">
                      ({s.estimated_x?.toFixed(1) ?? '--'},{s.estimated_y?.toFixed(1) ?? '--'})
                    </td>
                    <td className="p-1.5 text-[#9CA3AF]">{s.radial_velocity?.toFixed(2) ?? '--'}</td>
                    <td className="p-1.5 text-[#9CA3AF]">{s.snr?.toFixed(1) ?? '--'}</td>
                    <td className="p-1.5 font-medium text-[#F3F4F6]">
                      {((s.detection_confidence ?? 0) * 100).toFixed(0)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-2 text-[11px] text-[#9CA3AF] font-mono">
            Features normalized by checkpoint statistics prior to message passing.
          </div>
        </div>
      </div>
    </div>
  );
}
