import React, { useState, useEffect, useCallback, useRef } from 'react';
import api from './services/api';
import Sidebar from './components/Sidebar';
import TopNavbar from './components/TopNavbar';
import KPISection from './components/KPISection';
import RadarVisualization from './components/RadarVisualization';
import SensorDetailsPanel from './components/SensorDetailsPanel';
import TargetTrackingPanel from './components/TargetTrackingPanel';
import GNNAnalytics from './components/GNNAnalytics';
import ModelPerformance from './components/ModelPerformance';
import SimulationControls from './components/SimulationControls';
import EventLog from './components/EventLog';
import SystemSettings from './components/SystemSettings';
import { WifiOff, RefreshCw } from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState('overview');
  const [collapsed, setCollapsed] = useState(false);

  // System & Backend State
  const [backendOnline, setBackendOnline] = useState(false);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [networkData, setNetworkData] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);

  // Simulation Replay State
  const [currentFrame, setCurrentFrame] = useState(0);
  const [totalFrames, setTotalFrames] = useState(10000);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [frameData, setFrameData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [isLiveInference, setIsLiveInference] = useState(false);

  // Trajectory History & Event Logs
  const [history, setHistory] = useState([]);
  const [logs, setLogs] = useState([]);

  // Visualization Toggles
  const [showLinks, setShowLinks] = useState(true);
  const [showSweep, setShowSweep] = useState(true);
  const [showEstimates, setShowEstimates] = useState(true);
  const [showFusion, setShowFusion] = useState(true);
  const [showGroundTruth, setShowGroundTruth] = useState(true);

  // Ref to guard concurrent fetch
  const isFetchingRef = useRef(false);

  // Append to Event Log
  const addLog = useCallback((type, message) => {
    const timestamp = new Date().toLocaleTimeString();
    setLogs((prev) => [{ timestamp, type, message }, ...prev.slice(0, 49)]);
  }, []);

  // 1. Initial Health & Network Check
  const checkSystemHealth = useCallback(async () => {
    try {
      const health = await api.getHealth();
      setBackendOnline(health.status === 'healthy' || health.model_loaded);
      setModelLoaded(health.model_loaded);
      if (health.total_dataset_frames > 0) {
        setTotalFrames(health.total_dataset_frames);
      }
      setErrorMessage(null);

      // Fetch network topology and metrics concurrently
      const [net, met] = await Promise.all([api.getNetwork(), api.getMetrics()]);
      setNetworkData(net);
      setMetrics(met);
      addLog('SYSTEM', 'Connected to FastAPI backend on http://127.0.0.1:8000');
    } catch (err) {
      setBackendOnline(false);
      setModelLoaded(false);
      setErrorMessage(err.message);
      addLog('SYSTEM', 'Failed to reach FastAPI backend on http://127.0.0.1:8000');
    }
  }, [addLog]);

  useEffect(() => {
    checkSystemHealth();
  }, [checkSystemHealth]);

  // 2. Fetch Frame from API
  const fetchFrame = useCallback(async (frameId) => {
    if (isFetchingRef.current) return;
    isFetchingRef.current = true;
    setLoading(true);

    try {
      const data = await api.getDemoFrame(frameId);
      setFrameData(data);
      setIsLiveInference(false);
      setErrorMessage(null);

      // Update chronological trajectory history (keep last 50 frames)
      setHistory((prev) => {
        const filtered = prev.filter((item) => item.frame_id !== frameId);
        const updated = [...filtered, data];
        // Sort chronologically by frame_id
        updated.sort((a, b) => a.frame_id - b.frame_id);
        return updated.slice(-50);
      });

      // Log event if target state changes
      if (data.gnn_prediction?.target_detected) {
        addLog('DETECTED', `Target tracked at (${data.gnn_prediction.predicted_x.toFixed(1)}m, ${data.gnn_prediction.predicted_y.toFixed(1)}m) | Err: ${data.gnn_prediction.localization_error.toFixed(2)}m`);
      } else {
        addLog('NO_TARGET', `Frame #${frameId}: Low target detection confidence`);
      }
    } catch (err) {
      setErrorMessage(err.message);
      addLog('ERROR', `Frame #${frameId} fetch failed: ${err.message}`);
    } finally {
      setLoading(false);
      isFetchingRef.current = false;
    }
  }, [addLog]);

  // Load initial frame 0 on startup once backend is connected
  useEffect(() => {
    if (backendOnline && frameData === null) {
      fetchFrame(0);
    }
  }, [backendOnline, frameData, fetchFrame]);

  // Handle frame change
  useEffect(() => {
    if (backendOnline && !isLiveInference) {
      fetchFrame(currentFrame);
    }
  }, [currentFrame, backendOnline, isLiveInference, fetchFrame]);

  // 3. Playback Loop
  useEffect(() => {
    if (!isPlaying || !backendOnline) return;

    // Speed interval in ms: 1x = 750ms, 2x = 375ms, 4x = 180ms, 0.5x = 1500ms
    const intervalMs = Math.round(750 / playbackSpeed);

    const interval = setInterval(() => {
      setCurrentFrame((prev) => {
        if (prev >= totalFrames - 1) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, intervalMs);

    return () => clearInterval(interval);
  }, [isPlaying, playbackSpeed, totalFrames, backendOnline]);

  // 4. Keyboard Shortcuts (Space: Play/Pause, Arrows: Step)
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

      if (e.code === 'Space') {
        e.preventDefault();
        setIsPlaying((prev) => !prev);
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        if (currentFrame < totalFrames - 1) {
          setIsPlaying(false);
          setCurrentFrame((prev) => prev + 1);
        }
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        if (currentFrame > 0) {
          setIsPlaying(false);
          setCurrentFrame((prev) => prev - 1);
        }
      } else if (e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        setIsPlaying(false);
        setCurrentFrame(0);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [currentFrame, totalFrames]);

  // 5. Export Handlers
  const handleExportJSON = () => {
    if (!frameData) return;
    const blob = new Blob([JSON.stringify(frameData, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `cooperative_radar_frame_${currentFrame}.json`;
    a.click();
    URL.revokeObjectURL(url);
    addLog('SYSTEM', `Exported frame #${currentFrame} as JSON`);
  };

  const handleExportCSV = () => {
    if (!metrics?.test_comparison) return;
    let csv = "Method,Coordinate MAE,Coordinate RMSE,Mean Euclidean Error\n";
    metrics.test_comparison.forEach((row) => {
      csv += `"${row.Method}",${row["Coordinate MAE"]},${row["Coordinate RMSE"]},${row["Mean Euclidean Error"]}\n`;
    });
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `cooperative_radar_evaluation_metrics_v2.csv`;
    a.click();
    URL.revokeObjectURL(url);
    addLog('SYSTEM', 'Exported model evaluation metrics as CSV');
  };

  const handleExportSimulationResults = () => {
    if (history.length === 0) return;
    const blob = new Blob([JSON.stringify(history, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `cooperative_radar_simulation_history.json`;
    a.click();
    URL.revokeObjectURL(url);
    addLog('SYSTEM', `Exported ${history.length} buffered trajectory history frames as JSON`);
  };

  // 6. Test Live Inference with Custom Sensors via POST /predict
  const handleTestLiveInference = async (customSensors) => {
    setLoading(true);
    try {
      const res = await api.predictLive(customSensors);
      setIsLiveInference(true);
      setIsPlaying(false);

      // Format custom live prediction to frameData schema
      setFrameData({
        frame_id: currentFrame,
        mode: 'live_inference',
        ground_truth: null, // Critical: No ground truth in live inference
        sensors: customSensors.map((s, idx) => ({
          ...s,
          name: `R${idx + 1}`,
        })),
        gnn_prediction: {
          target_detected: res.detection.target_detected,
          detection_probability: res.detection.detection_probability,
          detection_confidence: res.detection.detection_confidence,
          predicted_x: res.localization.predicted_x,
          predicted_y: res.localization.predicted_y,
          correction_delta_x: res.localization.correction_delta_x,
          correction_delta_y: res.localization.correction_delta_y,
          localization_error: null, // Not available in live inference
        },
        baselines: res.baselines,
      });

      addLog('SYSTEM', `Live inference executed via /predict (GNN Pred: [${res.localization.predicted_x.toFixed(1)}, ${res.localization.predicted_y.toFixed(1)}])`);
      setActiveTab('overview');
    } catch (err) {
      setErrorMessage(`Live inference failed: ${err.message}`);
      addLog('ERROR', `Live inference failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#111827] text-[#F3F4F6] flex flex-col font-sans">
      {/* Collapsible Sidebar */}
      <Sidebar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        collapsed={collapsed}
        setCollapsed={setCollapsed}
        backendOnline={backendOnline}
        modelLoaded={modelLoaded}
      />

      {/* Top Navigation Bar */}
      <TopNavbar
        collapsed={collapsed}
        currentFrame={currentFrame}
        totalFrames={totalFrames}
        isPlaying={isPlaying}
        setIsPlaying={setIsPlaying}
        onStepForward={() => {
          if (currentFrame < totalFrames - 1) {
            setIsPlaying(false);
            setCurrentFrame((prev) => prev + 1);
          }
        }}
        onStepBackward={() => {
          if (currentFrame > 0) {
            setIsPlaying(false);
            setCurrentFrame((prev) => prev - 1);
          }
        }}
        onReset={() => {
          setIsPlaying(false);
          setCurrentFrame(0);
        }}
        backendOnline={backendOnline}
        onRefreshStatus={checkSystemHealth}
        onExportJSON={handleExportJSON}
        onExportCSV={handleExportCSV}
        isLiveInference={isLiveInference}
      />

      {/* Main Content Area */}
      <main
        className={`flex-1 transition-all duration-300 mt-14 p-4 md:p-5 space-y-4 ${
          collapsed ? 'ml-16' : 'ml-60'
        }`}
      >
        {/* Backend Disconnected Alert */}
        {!backendOnline && (
          <div className="bg-[#1F2937] border border-[#C76B6B]/60 p-4 rounded-lg flex items-start justify-between gap-4">
            <div className="flex items-start gap-3">
              <WifiOff className="w-5 h-5 text-[#C76B6B] mt-0.5 flex-shrink-0" />
              <div>
                <h4 className="text-sm font-semibold text-[#F3F4F6] font-mono">
                  BACKEND SERVICE OFFLINE (http://127.0.0.1:8000)
                </h4>
                <p className="text-xs text-[#9CA3AF] mt-1">
                  The cooperative radar platform requires the FastAPI backend service to compute GNN message passing and stream dataset observations.
                </p>
                <div className="mt-2 text-[11px] font-mono text-[#F3F4F6] bg-[#151C29] px-2.5 py-1.5 rounded border border-[#374151] inline-block">
                  Launch command: <code>uvicorn main:app --host 127.0.0.1 --port 8000</code> in <code>backend/</code>
                </div>
              </div>
            </div>
            <button
              onClick={checkSystemHealth}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#273244] border border-[#374151] hover:bg-[#374151] text-xs font-medium text-[#F3F4F6] transition-colors flex-shrink-0"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Retry Connection</span>
            </button>
          </div>
        )}

        {/* Tab-Based Content Routing */}
        {activeTab === 'overview' && (
          <div className="space-y-4">
            {/* KPI Summary Cards */}
            <KPISection frameData={frameData} isLiveInference={isLiveInference} />

            {/* Radar Scope & Simulation Controller */}
            <RadarVisualization
              frameData={frameData}
              networkData={networkData}
              history={history}
              showLinks={showLinks}
              showSweep={showSweep}
              showEstimates={showEstimates}
              showFusion={showFusion}
              showGroundTruth={showGroundTruth}
              isLiveInference={isLiveInference}
            />

            {/* Simulation Controls */}
            <SimulationControls
              currentFrame={currentFrame}
              setCurrentFrame={setCurrentFrame}
              totalFrames={totalFrames}
              isPlaying={isPlaying}
              setIsPlaying={setIsPlaying}
              playbackSpeed={playbackSpeed}
              setPlaybackSpeed={setPlaybackSpeed}
              onStepForward={() => {
                if (currentFrame < totalFrames - 1) {
                  setIsPlaying(false);
                  setCurrentFrame((prev) => prev + 1);
                }
              }}
              onStepBackward={() => {
                if (currentFrame > 0) {
                  setIsPlaying(false);
                  setCurrentFrame((prev) => prev - 1);
                }
              }}
              onReset={() => {
                setIsPlaying(false);
                setCurrentFrame(0);
              }}
              loading={loading}
            />

            {/* Sensor Details Cards */}
            <SensorDetailsPanel frameData={frameData} networkData={networkData} />

            {/* Bottom Row: Trajectory Chart & Telemetry Event Log */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-8">
                <TargetTrackingPanel
                  history={history}
                  onClearHistory={() => setHistory([])}
                  isLiveInference={isLiveInference}
                />
              </div>
              <div className="lg:col-span-4">
                <EventLog logs={logs} />
              </div>
            </div>
          </div>
        )}

        {activeTab === 'tracking' && (
          <div className="space-y-4">
            <TargetTrackingPanel
              history={history}
              onClearHistory={() => setHistory([])}
              isLiveInference={isLiveInference}
            />
            <SimulationControls
              currentFrame={currentFrame}
              setCurrentFrame={setCurrentFrame}
              totalFrames={totalFrames}
              isPlaying={isPlaying}
              setIsPlaying={setIsPlaying}
              playbackSpeed={playbackSpeed}
              setPlaybackSpeed={setPlaybackSpeed}
              onStepForward={() => {
                if (currentFrame < totalFrames - 1) {
                  setIsPlaying(false);
                  setCurrentFrame((prev) => prev + 1);
                }
              }}
              onStepBackward={() => {
                if (currentFrame > 0) {
                  setIsPlaying(false);
                  setCurrentFrame((prev) => prev - 1);
                }
              }}
              onReset={() => {
                setIsPlaying(false);
                setCurrentFrame(0);
              }}
              loading={loading}
            />
          </div>
        )}

        {activeTab === 'analytics' && (
          <GNNAnalytics frameData={frameData} networkData={networkData} />
        )}

        {activeTab === 'performance' && (
          <ModelPerformance metrics={metrics} onExportCSV={handleExportCSV} />
        )}

        {activeTab === 'settings' && (
          <SystemSettings
            networkData={networkData}
            showLinks={showLinks}
            setShowLinks={setShowLinks}
            showSweep={showSweep}
            setShowSweep={setShowSweep}
            showEstimates={showEstimates}
            setShowEstimates={setShowEstimates}
            showFusion={showFusion}
            setShowFusion={setShowFusion}
            showGroundTruth={showGroundTruth}
            setShowGroundTruth={setShowGroundTruth}
            onExportJSON={handleExportJSON}
            onExportCSV={handleExportCSV}
            onExportSimulationResults={handleExportSimulationResults}
            onTestLiveInference={handleTestLiveInference}
            isLiveInference={isLiveInference}
            setIsLiveInference={setIsLiveInference}
          />
        )}
      </main>
    </div>
  );
}

