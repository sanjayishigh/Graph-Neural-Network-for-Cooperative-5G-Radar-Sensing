import React, { useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid
} from 'recharts';
import { Crosshair, Trash2 } from 'lucide-react';

export default function TargetTrackingPanel({
  history = [],
  onClearHistory,
  isLiveInference = false,
}) {
  const [chartType, setChartType] = useState('error'); // 'error' or 'coordinates'

  // Prepare data for Recharts (chronologically ordered frames)
  const chartData = history.map((item) => ({
    frame: item.frame_id,
    gnn_error: item.gnn_prediction?.localization_error != null
      ? parseFloat(item.gnn_prediction.localization_error.toFixed(3))
      : null,
    fusion_error: item.baselines?.confidence_weighted_fusion?.localization_error != null
      ? parseFloat(item.baselines.confidence_weighted_fusion.localization_error.toFixed(3))
      : null,
    r0_error: item.baselines?.single_radar_0?.localization_error != null
      ? parseFloat(item.baselines.single_radar_0.localization_error.toFixed(3))
      : null,
    pred_x: item.gnn_prediction?.predicted_x != null ? parseFloat(item.gnn_prediction.predicted_x.toFixed(2)) : null,
    pred_y: item.gnn_prediction?.predicted_y != null ? parseFloat(item.gnn_prediction.predicted_y.toFixed(2)) : null,
    gt_x: item.ground_truth?.target_x != null ? parseFloat(item.ground_truth.target_x.toFixed(2)) : null,
    gt_y: item.ground_truth?.target_y != null ? parseFloat(item.ground_truth.target_y.toFixed(2)) : null,
    fusion_x: item.baselines?.confidence_weighted_fusion?.x != null ? parseFloat(item.baselines.confidence_weighted_fusion.x.toFixed(2)) : null,
    r0_x: item.baselines?.single_radar_0?.x != null ? parseFloat(item.baselines.single_radar_0.x.toFixed(2)) : null,
  }));

  return (
    <div className="bg-[#1F2937] rounded-[6px] p-3.5 flex flex-col gap-3 border border-[#374151]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#374151] pb-2.5">
        <div className="flex items-center gap-2">
          <Crosshair className="w-4 h-4 text-[#4F7CAC]" />
          <span className="text-[13px] font-semibold text-[#F3F4F6]">
            Trajectory & Error Tracking
          </span>
          <span className="text-[11px] font-mono text-[#9CA3AF] bg-[#273244] px-2 py-0.5 rounded-[4px] border border-[#374151]">
            {history.length} frames buffered
          </span>
        </div>

        <div className="flex items-center gap-2">
          <div className="flex bg-[#151C29] border border-[#374151] rounded-[6px] p-0.5 text-xs">
            <button
              onClick={() => setChartType('error')}
              className={`px-2.5 py-1 rounded-[4px] text-[12px] font-medium transition-colors ${
                chartType === 'error'
                  ? 'bg-[#273244] text-[#F3F4F6] border border-[#4F7CAC]'
                  : 'text-[#9CA3AF] hover:text-[#F3F4F6]'
              }`}
            >
              Localization Error (m)
            </button>
            <button
              onClick={() => setChartType('coordinates')}
              className={`px-2.5 py-1 rounded-[4px] text-[12px] font-medium transition-colors ${
                chartType === 'coordinates'
                  ? 'bg-[#273244] text-[#F3F4F6] border border-[#4F7CAC]'
                  : 'text-[#9CA3AF] hover:text-[#F3F4F6]'
              }`}
            >
              X-Coordinate
            </button>
          </div>

          <button
            onClick={onClearHistory}
            className="p-1 rounded-[4px] bg-[#151C29] border border-[#374151] hover:bg-[#273244] text-[#9CA3AF] hover:text-[#F3F4F6] text-xs transition-colors"
            title="Clear trajectory buffer"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Trajectory / Error Chart */}
      <div className="h-64 w-full">
        {chartData.length === 0 ? (
          <div className="h-full flex items-center justify-center text-xs text-[#9CA3AF] font-mono">
            No trajectory data buffered. Step or run simulation to view tracking history.
          </div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            {chartType === 'error' && !isLiveInference ? (
              <LineChart key="error-chart" data={chartData} margin={{ top: 10, right: 20, bottom: 5, left: -10 }}>
                <CartesianGrid stroke="#374151" strokeDasharray="3 3" opacity={0.5} />
                <XAxis
                  dataKey="frame"
                  stroke="#9CA3AF"
                  fontSize={10}
                  tickFormatter={(f) => `#${f}`}
                />
                <YAxis
                  stroke="#9CA3AF"
                  fontSize={10}
                  unit="m"
                  domain={[0, 'auto']}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#1F2937',
                    borderColor: '#374151',
                    borderRadius: '6px',
                    fontSize: '11px',
                    fontFamily: 'monospace',
                    color: '#F3F4F6',
                  }}
                />
                <Legend
                  wrapperStyle={{ fontSize: '11px', paddingTop: '6px' }}
                />
                <Line
                  type="monotone"
                  dataKey="r0_error"
                  name="Single Radar 0 Error"
                  stroke="#C76B6B"
                  strokeWidth={1.5}
                  dot={false}
                  strokeDasharray="3 3"
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="fusion_error"
                  name="Confidence Fusion Error"
                  stroke="#8B7BA8"
                  strokeWidth={1.5}
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="gnn_error"
                  name="Residual GCN Error"
                  stroke="#38A3A5"
                  strokeWidth={2}
                  dot={{ r: 2, fill: '#38A3A5' }}
                  isAnimationActive={false}
                />
              </LineChart>
            ) : (
              <LineChart key="x-coord-chart" data={chartData} margin={{ top: 10, right: 20, bottom: 5, left: -10 }}>
                <CartesianGrid stroke="#374151" strokeDasharray="3 3" opacity={0.5} />
                <XAxis
                  dataKey="frame"
                  stroke="#9CA3AF"
                  fontSize={10}
                  tickFormatter={(f) => `#${f}`}
                />
                <YAxis
                  stroke="#9CA3AF"
                  fontSize={10}
                  unit="m"
                  domain={['auto', 'auto']}
                  padding={{ top: 12, bottom: 12 }}
                  tickFormatter={(v) => Number(v).toFixed(1)}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#1F2937',
                    borderColor: '#374151',
                    borderRadius: '6px',
                    fontSize: '11px',
                    fontFamily: 'monospace',
                    color: '#F3F4F6',
                  }}
                />
                <Legend
                  wrapperStyle={{ fontSize: '11px', paddingTop: '6px' }}
                />
                {!isLiveInference && (
                  <Line
                    type="monotone"
                    dataKey="gt_x"
                    name="Ground Truth X"
                    stroke="#D4A24C"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                )}
                <Line
                  type="monotone"
                  dataKey="pred_x"
                  name="GNN Predicted X"
                  stroke="#38A3A5"
                  strokeWidth={2}
                  dot={{ r: 2.5, fill: '#38A3A5' }}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="fusion_x"
                  name="Confidence Fusion X"
                  stroke="#8B7BA8"
                  strokeWidth={1.5}
                  strokeDasharray="2 2"
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="r0_x"
                  name="Single Radar 0 X"
                  stroke="#C76B6B"
                  strokeWidth={1.5}
                  strokeDasharray="4 4"
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            )}
          </ResponsiveContainer>
        )}
      </div>

      {/* Trajectory comparison summary cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 pt-2 border-t border-[#374151]">
        <div className="bg-[#151C29] p-2.5 rounded-[6px] border border-[#374151] text-xs font-mono">
          <div className="text-[#9CA3AF] text-[11px]">Single Radar 0</div>
          <div className="text-[#C76B6B] font-medium mt-1">
            {chartType === 'coordinates' || isLiveInference
              ? chartData.length > 0 && chartData[chartData.length - 1].r0_x != null
                ? `Current X: ${chartData[chartData.length - 1].r0_x}m`
                : 'Isolated sensor X'
              : chartData.length > 0 && chartData[chartData.length - 1].r0_error != null
                ? `Current: ${chartData[chartData.length - 1].r0_error}m`
                : 'Test MAE: 2.151m'}
          </div>
          <div className="text-[11px] text-[#9CA3AF] mt-0.5">Isolated sensor baseline</div>
        </div>

        <div className="bg-[#151C29] p-2.5 rounded-[6px] border border-[#374151] text-xs font-mono">
          <div className="text-[#9CA3AF] text-[11px]">Confidence Fusion</div>
          <div className="text-[#8B7BA8] font-medium mt-1">
            {chartType === 'coordinates' || isLiveInference
              ? chartData.length > 0 && chartData[chartData.length - 1].fusion_x != null
                ? `Current X: ${chartData[chartData.length - 1].fusion_x}m`
                : 'Weighted fusion X'
              : chartData.length > 0 && chartData[chartData.length - 1].fusion_error != null
                ? `Current: ${chartData[chartData.length - 1].fusion_error}m`
                : 'Test MAE: 0.454m'}
          </div>
          <div className="text-[11px] text-[#9CA3AF] mt-0.5">Weighted average baseline</div>
        </div>

        <div className="bg-[#151C29] p-2.5 rounded-[6px] border border-[#374151] text-xs font-mono">
          <div className="text-[#9CA3AF] text-[11px]">Residual Cooperative GCN</div>
          <div className="text-[#38A3A5] font-medium mt-1">
            {chartType === 'coordinates' || isLiveInference
              ? chartData.length > 0 && chartData[chartData.length - 1].pred_x != null
                ? `Current X: ${chartData[chartData.length - 1].pred_x}m`
                : 'GNN predicted X'
              : chartData.length > 0 && chartData[chartData.length - 1].gnn_error != null
                ? `Current: ${chartData[chartData.length - 1].gnn_error}m`
                : 'Test MAE: 0.425m'}
          </div>
          <div className="text-[11px] text-[#9CA3AF] mt-0.5">Learned residual correction</div>
        </div>
      </div>
    </div>
  );
}
