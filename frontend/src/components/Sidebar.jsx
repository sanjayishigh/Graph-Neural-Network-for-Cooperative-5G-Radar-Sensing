import React from 'react';
import {
  LayoutDashboard,
  Radio,
  Crosshair,
  Cpu,
  BarChart3,
  Settings,
  ChevronLeft,
  ChevronRight,
  ShieldCheck,
  AlertTriangle
} from 'lucide-react';

const NAV_ITEMS = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'tracking', label: 'Target Tracking', icon: Crosshair },
  { id: 'analytics', label: 'GNN Analytics', icon: Cpu },
  { id: 'performance', label: 'Model Performance', icon: BarChart3 },
  { id: 'settings', label: 'System Settings', icon: Settings },
];

export default function Sidebar({
  activeTab,
  setActiveTab,
  collapsed,
  setCollapsed,
  backendOnline,
  modelLoaded,
}) {
  return (
    <aside
      className={`fixed top-0 left-0 h-screen z-30 transition-all duration-200 ease-in-out flex flex-col border-r border-[#374151] bg-[#151C29] ${
        collapsed ? 'w-16' : 'w-60'
      }`}
    >
      {/* Brand Header */}
      <div className="h-14 px-3 flex items-center justify-between border-b border-[#374151]">
        <div className="flex items-center gap-2.5 overflow-hidden">
          <div className="w-8 h-8 rounded-[6px] bg-[#273244] border border-[#374151] flex items-center justify-center flex-shrink-0 text-[#4F7CAC]">
            <Radio className="w-4 h-4" />
          </div>
          {!collapsed && (
            <div className="flex flex-col min-w-0">
              <span className="font-semibold text-[13px] text-[#F3F4F6] truncate leading-tight">
                Cooperative Radar
              </span>
              <span className="text-[11px] text-[#9CA3AF] leading-tight">
                Sensing Platform
              </span>
            </div>
          )}
        </div>
        <button
          onClick={() => setCollapsed(!collapsed)}
          className="p-1 rounded-[4px] hover:bg-[#273244] text-[#9CA3AF] hover:text-[#F3F4F6] transition-colors"
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          {collapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
        </button>
      </div>

      {/* Navigation List */}
      <nav className="flex-1 py-3 px-2 space-y-1 overflow-y-auto">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setActiveTab(item.id)}
              className={`w-full flex items-center gap-2.5 px-2.5 py-2 rounded-[6px] text-[13px] font-medium transition-colors ${
                isActive
                  ? 'bg-[#273244] text-[#F3F4F6] border border-[#4F7CAC]'
                  : 'text-[#9CA3AF] hover:text-[#F3F4F6] hover:bg-[#1F2937] border border-transparent'
              }`}
              title={collapsed ? item.label : undefined}
            >
              <Icon className={`w-4 h-4 flex-shrink-0 ${isActive ? 'text-[#4F7CAC]' : 'text-[#9CA3AF]'}`} />
              {!collapsed && <span className="truncate">{item.label}</span>}
            </button>
          );
        })}
      </nav>

      {/* Status Footer */}
      <div className="p-3 border-t border-[#374151] bg-[#151C29]">
        {!collapsed ? (
          <div className="space-y-2 text-[12px]">
            <div className="flex items-center justify-between">
              <span className="text-[#9CA3AF]">Backend API</span>
              <span className="flex items-center gap-1.5 font-mono text-[11px]">
                <span className={`w-2 h-2 rounded-full ${backendOnline ? 'bg-[#3F9B7A]' : 'bg-[#C76B6B]'}`} />
                <span className={backendOnline ? 'text-[#3F9B7A]' : 'text-[#C76B6B]'}>
                  {backendOnline ? 'Online' : 'Offline'}
                </span>
              </span>
            </div>

            <div className="flex items-center justify-between">
              <span className="text-[#9CA3AF]">Model Architecture</span>
              <span className="font-mono text-[11px] text-[#F3F4F6] flex items-center gap-1">
                {modelLoaded ? (
                  <ShieldCheck className="w-3.5 h-3.5 text-[#4F7CAC]" />
                ) : (
                  <AlertTriangle className="w-3.5 h-3.5 text-[#D4A24C]" />
                )}
                {modelLoaded ? 'Residual GCN' : 'Unavailable'}
              </span>
            </div>

            <div className="pt-1.5 border-t border-[#374151]/60 flex items-center justify-between text-[11px] text-[#9CA3AF]">
              <span>Topology: 5 nodes</span>
              <span className="text-[#4F7CAC] font-mono">7 links</span>
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center">
            <span
              className={`w-2 h-2 rounded-full ${backendOnline ? 'bg-[#3F9B7A]' : 'bg-[#C76B6B]'}`}
              title={backendOnline ? "Backend Online" : "Backend Offline"}
            />
          </div>
        )}
      </div>
    </aside>
  );
}
