import React from 'react';
import { Radio, AlertTriangle } from 'lucide-react';

export default function SensorDetailsPanel({ frameData, networkData }) {
  const sensors = frameData?.sensors || networkData?.sensors || [
    { sensor_id: 0, name: "R1", sensor_x: 5, sensor_y: 5 },
    { sensor_id: 1, name: "R2", sensor_x: 50, sensor_y: 5 },
    { sensor_id: 2, name: "R3", sensor_x: 95, sensor_y: 5 },
    { sensor_id: 3, name: "R4", sensor_x: 20, sensor_y: 55 },
    { sensor_id: 4, name: "R5", sensor_x: 80, sensor_y: 55 },
  ];

  const gnnDetectionProb = frameData?.gnn_prediction?.detection_probability ?? 0.85;

  return (
    <div className="bg-[#1F2937] rounded-[6px] p-3.5 flex flex-col gap-3 border border-[#374151]">
      <div className="flex items-center justify-between border-b border-[#374151] pb-2">
        <div className="flex items-center gap-2">
          <Radio className="w-4 h-4 text-[#4F7CAC]" />
          <span className="text-[13px] font-semibold text-[#F3F4F6]">
            Sensor Nodes (R1–R5)
          </span>
        </div>
        <span className="text-[12px] font-mono text-[#9CA3AF]">
          Global Detection Probability: <strong className="text-[#38A3A5] font-semibold">{(gnnDetectionProb * 100).toFixed(1)}%</strong>
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
        {sensors.map((s) => {
          const conf = s.detection_confidence ?? 0;
          const confPct = (conf * 100).toFixed(1);
          const isPoor = conf < 0.4;
          const isWarning = conf >= 0.4 && conf < 0.7;

          return (
            <div
              key={`sensor-card-${s.sensor_id}`}
              className={`rounded-[6px] p-3 border transition-colors ${
                isPoor
                  ? 'bg-[#151C29] border-[#C76B6B]'
                  : isWarning
                  ? 'bg-[#151C29] border-[#D4A24C]/60'
                  : 'bg-[#151C29] border-[#374151]'
              }`}
            >
              {/* Card Header */}
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-1.5">
                  <span className={`w-2 h-2 rounded-full ${
                    isPoor ? 'bg-[#C76B6B]' : isWarning ? 'bg-[#D4A24C]' : 'bg-[#3F9B7A]'
                  }`} />
                  <span className="font-semibold text-[13px] text-[#F3F4F6]">
                    {s.name || `R${s.sensor_id + 1}`}
                  </span>
                </div>

                {isPoor ? (
                  <span className="flex items-center gap-1 text-[10px] font-medium text-[#C76B6B] bg-[#273244] px-1.5 py-0.5 rounded-[4px] border border-[#C76B6B]/40">
                    <AlertTriangle className="w-3 h-3" /> Low Conf
                  </span>
                ) : (
                  <span className="text-[11px] font-mono text-[#9CA3AF]">
                    ({s.sensor_x ?? s.x}, {s.sensor_y ?? s.y})m
                  </span>
                )}
              </div>

              {/* Metrics Grid */}
              <div className="space-y-1.5 text-[11px] font-mono">
                <div className="flex justify-between items-center text-[#9CA3AF]">
                  <span>Local Target Est:</span>
                  <span className="text-[#F3F4F6] font-medium">
                    ({s.estimated_x != null ? s.estimated_x.toFixed(1) : '--'}, {s.estimated_y != null ? s.estimated_y.toFixed(1) : '--'})
                  </span>
                </div>

                <div className="flex justify-between items-center text-[#9CA3AF]">
                  <span>Radial Velocity:</span>
                  <span className="text-[#F3F4F6]">
                    {s.radial_velocity != null ? `${s.radial_velocity.toFixed(2)} m/s` : '--'}
                  </span>
                </div>

                <div className="flex justify-between items-center text-[#9CA3AF]">
                  <span>SNR:</span>
                  <span className="text-[#F3F4F6]">
                    {s.snr != null ? `${s.snr.toFixed(1)} dB` : '--'}
                  </span>
                </div>

                {/* Confidence Bar */}
                <div className="pt-1.5 border-t border-[#374151]">
                  <div className="flex justify-between text-[11px] mb-1">
                    <span className="text-[#9CA3AF]">Confidence:</span>
                    <span className={`font-medium ${
                      isPoor ? 'text-[#C76B6B]' : isWarning ? 'text-[#D4A24C]' : 'text-[#3F9B7A]'
                    }`}>
                      {confPct}%
                    </span>
                  </div>
                  <div className="w-full bg-[#273244] rounded-full h-1 overflow-hidden">
                    <div
                      className={`h-1 rounded-full ${
                        isPoor
                          ? 'bg-[#C76B6B]'
                          : isWarning
                          ? 'bg-[#D4A24C]'
                          : 'bg-[#3F9B7A]'
                      }`}
                      style={{ width: `${Math.min(100, Math.max(0, conf * 100))}%` }}
                    />
                  </div>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
