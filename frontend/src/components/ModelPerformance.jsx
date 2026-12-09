import React from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer
} from 'recharts';
import { BarChart3, Award, FileSpreadsheet, Info } from 'lucide-react';

export default function ModelPerformance({ metrics, onExportCSV }) {
  const detAccuracy = (metrics?.detection_accuracy ?? 0.8658666) * 100;
  const detPrecision = (metrics?.detection_precision ?? 0.9391538) * 100;
  const detRecall = (metrics?.detection_recall ?? 0.8962522) * 100;
  const detF1 = (metrics?.detection_f1 ?? 0.9172016) * 100;

  const comparisonData = metrics?.test_comparison || [
    {
      Method: "Single radar 0",
      "Coordinate MAE": 2.151,
      "Coordinate RMSE": 4.047,
      "Mean Euclidean Error": 3.363,
    },
    {
      Method: "Confidence fusion",
      "Coordinate MAE": 0.454,
      "Coordinate RMSE": 0.583,
      "Mean Euclidean Error": 0.709,
    },
    {
      Method: "Residual GCN",
      "Coordinate MAE": 0.425,
      "Coordinate RMSE": 0.547,
      "Mean Euclidean Error": 0.668,
    },
  ];

  const chartData = comparisonData.map((item) => ({
    name: item.Method.includes("Single")
      ? "Single Radar 0"
      : item.Method.includes("fusion") || item.Method.includes("Fusion")
      ? "Confidence Fusion"
      : "Residual GCN",
    MAE: parseFloat(item["Coordinate MAE"].toFixed(3)),
    RMSE: parseFloat(item["Coordinate RMSE"].toFixed(3)),
    Euclidean: parseFloat(item["Mean Euclidean Error"].toFixed(3)),
  }));

  return (
    <div className="space-y-4">
      {/* 1. Detection Evaluation KPI Cards */}
      <div className="bg-[#1F2937] rounded-[6px] p-4 border border-[#374151]">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#374151] pb-2.5 mb-3">
          <div className="flex items-center gap-2">
            <Award className="w-4 h-4 text-[#4F7CAC]" />
            <h3 className="text-[14px] font-semibold text-[#F3F4F6]">
              Detection Head Benchmark Performance (Held-out Test Split)
            </h3>
          </div>
          <button
            onClick={onExportCSV}
            className="flex items-center gap-1.5 px-2.5 py-1 rounded-[6px] bg-[#151C29] border border-[#374151] hover:border-[#3F9B7A] text-xs font-mono text-[#F3F4F6] transition-colors"
          >
            <FileSpreadsheet className="w-3.5 h-3.5 text-[#3F9B7A]" />
            <span>Export CSV</span>
          </button>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <div className="bg-[#151C29] border border-[#374151] p-3 rounded-[6px] text-center font-mono">
            <span className="text-[11px] text-[#9CA3AF]">Detection Accuracy</span>
            <div className="text-[24px] font-semibold text-[#3F9B7A] mt-1">{detAccuracy.toFixed(2)}%</div>
            <span className="text-[11px] text-[#9CA3AF] mt-0.5 block">Target classification</span>
          </div>

          <div className="bg-[#151C29] border border-[#374151] p-3 rounded-[6px] text-center font-mono">
            <span className="text-[11px] text-[#9CA3AF]">Precision</span>
            <div className="text-[24px] font-semibold text-[#4F7CAC] mt-1">{detPrecision.toFixed(2)}%</div>
            <span className="text-[11px] text-[#9CA3AF] mt-0.5 block">Low false positive rate</span>
          </div>

          <div className="bg-[#151C29] border border-[#374151] p-3 rounded-[6px] text-center font-mono">
            <span className="text-[11px] text-[#9CA3AF]">Recall (Pd)</span>
            <div className="text-[24px] font-semibold text-[#D4A24C] mt-1">{detRecall.toFixed(2)}%</div>
            <span className="text-[11px] text-[#9CA3AF] mt-0.5 block">Detection probability</span>
          </div>

          <div className="bg-[#151C29] border border-[#374151] p-3 rounded-[6px] text-center font-mono">
            <span className="text-[11px] text-[#9CA3AF]">F1-Score</span>
            <div className="text-[24px] font-semibold text-[#8B7BA8] mt-1">{detF1.toFixed(2)}%</div>
            <span className="text-[11px] text-[#9CA3AF] mt-0.5 block">Harmonic balance</span>
          </div>
        </div>
      </div>

      {/* 2. Localization Comparison: Bar Chart & Table */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Bar Chart */}
        <div className="lg:col-span-7 bg-[#1F2937] rounded-[6px] p-4 border border-[#374151] flex flex-col">
          <div className="flex items-center gap-2 mb-3 border-b border-[#374151] pb-2">
            <BarChart3 className="w-4 h-4 text-[#4F7CAC]" />
            <span className="text-[13px] font-semibold text-[#F3F4F6]">
              Localization Error Comparison (Meters — Lower is Better)
            </span>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 10, right: 20, bottom: 5, left: -10 }}>
                <CartesianGrid stroke="#374151" strokeDasharray="3 3" opacity={0.5} />
                <XAxis dataKey="name" stroke="#9CA3AF" fontSize={11} />
                <YAxis stroke="#9CA3AF" fontSize={11} unit="m" />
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
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '6px' }} />
                <Bar dataKey="MAE" name="Coordinate MAE" fill="#4F7CAC" radius={[3, 3, 0, 0]} />
                <Bar dataKey="RMSE" name="Coordinate RMSE" fill="#8B7BA8" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Euclidean" name="Mean Euclidean Error" fill="#38A3A5" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Comparison Data Table */}
        <div className="lg:col-span-5 bg-[#1F2937] rounded-[6px] p-4 border border-[#374151] flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2 mb-3 border-b border-[#374151] pb-2">
              <span className="text-[13px] font-semibold text-[#F3F4F6]">
                Benchmark Results Table
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs font-mono border-collapse">
                <thead>
                  <tr className="border-b border-[#374151] text-[#9CA3AF] text-[11px]">
                    <th className="p-2 text-left">Method</th>
                    <th className="p-2 text-right">MAE</th>
                    <th className="p-2 text-right">RMSE</th>
                    <th className="p-2 text-right">Mean Euc</th>
                  </tr>
                </thead>
                <tbody>
                  {comparisonData.map((row, i) => {
                    const isGNN = row.Method.includes("Residual") || row.Method.includes("GCN");
                    return (
                      <tr
                        key={`comp-${i}`}
                        className={`border-b border-[#374151]/60 ${
                          isGNN ? 'bg-[#273244] font-medium text-[#F3F4F6]' : 'text-[#D1D5DB]'
                        }`}
                      >
                        <td className="p-2 text-left">{row.Method}</td>
                        <td className="p-2 text-right">{row["Coordinate MAE"].toFixed(3)}m</td>
                        <td className="p-2 text-right">{row["Coordinate RMSE"].toFixed(3)}m</td>
                        <td className="p-2 text-right">{row["Mean Euclidean Error"].toFixed(3)}m</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="mt-3 p-3 rounded-[6px] bg-[#151C29] border border-[#374151] text-[12px] text-[#9CA3AF] font-mono">
            <span className="text-[#F3F4F6] font-medium">Evaluation Note:</span> Residual Cooperative GCN achieves a <strong>0.668m</strong> Mean Euclidean Error on the held-out test split, reducing error by <strong>80.1%</strong> vs Single Radar 0 and <strong>5.9%</strong> vs Confidence Fusion.
          </div>
        </div>
      </div>

      <div className="p-3 rounded-[6px] bg-[#151C29] border border-[#374151] text-[12px] text-[#9CA3AF] flex items-center gap-2">
        <Info className="w-4 h-4 text-[#4F7CAC] flex-shrink-0" />
        <span>
          Reference benchmark metrics evaluated on 1,500 held-out synthetic test frames (seeded 70/15/15 split). Not physical radar measurements.
        </span>
      </div>
    </div>
  );
}
