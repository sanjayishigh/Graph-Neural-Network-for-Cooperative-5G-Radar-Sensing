import React from 'react';
import { Terminal } from 'lucide-react';

export default function EventLog({ logs = [] }) {
  return (
    <div className="bg-[#1F2937] rounded-[6px] p-3.5 flex flex-col font-mono border border-[#374151]">
      <div className="flex items-center justify-between border-b border-[#374151] pb-2 mb-2">
        <div className="flex items-center gap-2">
          <Terminal className="w-4 h-4 text-[#4F7CAC]" />
          <span className="text-[13px] font-semibold text-[#F3F4F6] font-sans">
            Event Log
          </span>
        </div>
        <span className="text-[11px] text-[#9CA3AF]">{logs.length} events</span>
      </div>

      <div className="max-h-48 overflow-y-auto space-y-1.5 pr-1 text-[11px]">
        {logs.length === 0 ? (
          <div className="text-[#9CA3AF] py-3 text-center">No telemetry events recorded yet.</div>
        ) : (
          logs.map((log, i) => (
            <div
              key={`log-${i}`}
              className="flex items-start gap-2 py-1 px-2 rounded-[4px] bg-[#151C29] border border-[#374151] hover:bg-[#273244]/40 transition-colors"
            >
              <span className="text-[#9CA3AF] text-[10px]">{log.timestamp}</span>
              <span className={`px-1 py-0.2 rounded-[2px] text-[10px] font-medium ${
                log.type === 'DETECTED'
                  ? 'bg-[#273244] text-[#3F9B7A] border border-[#3F9B7A]/40'
                  : log.type === 'NO_TARGET'
                  ? 'bg-[#273244] text-[#D4A24C] border border-[#D4A24C]/40'
                  : log.type === 'SYSTEM'
                  ? 'bg-[#273244] text-[#4F7CAC] border border-[#4F7CAC]/40'
                  : 'bg-[#273244] text-[#C76B6B] border border-[#C76B6B]/40'
              }`}>
                {log.type}
              </span>
              <span className="text-[#D1D5DB] flex-1 truncate">{log.message}</span>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
