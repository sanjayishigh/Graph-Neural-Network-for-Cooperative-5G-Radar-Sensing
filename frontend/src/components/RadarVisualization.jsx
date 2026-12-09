import React, { useState, useMemo } from 'react';
import { Radio, Target, Activity } from 'lucide-react';

const getSensorX = (s) => s?.sensor_x ?? s?.x;
const getSensorY = (s) => s?.sensor_y ?? s?.y;

function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function boxesOverlap(a, b, pad = 6) {
  return !(
    a.x + a.w + pad <= b.x ||
    b.x + b.w + pad <= a.x ||
    a.y + a.h + pad <= b.y ||
    b.y + b.h + pad <= a.y
  );
}

export default function RadarVisualization({
  frameData,
  networkData,
  history = [],
  showLinks = true,
  showEstimates = true,
  showFusion = true,
  showGroundTruth = true,
  isLiveInference = false,
}) {
  const [hoveredNode, setHoveredNode] = useState(null);
  const [hoveredTarget, setHoveredTarget] = useState(null);

  // -------------------------------------------------------------------------
  // Isometric Cartesian Coordinate System (0-100m X, 0-60m Y)
  // Scale: 10.0 pixels per meter (1:1 metric aspect ratio)
  // Plot area: 1000px wide x 600px high with compact margins
  // -------------------------------------------------------------------------
  const plotWidth = 1000;
  const plotHeight = 600;
  const marginLeft = 46;
  const marginRight = 16;
  const marginTop = 16;
  const marginBottom = 40;

  const viewBoxWidth = marginLeft + plotWidth + marginRight;   // 1062
  const viewBoxHeight = marginTop + plotHeight + marginBottom; // 656

  const mapX = (x) => marginLeft + (x / 100) * plotWidth;
  const mapY = (y) => marginTop + ((60 - y) / 60) * plotHeight;

  // Sensors from /demo/{frame_id} (sensor_x/sensor_y) or /network (x/y)
  const sensors = useMemo(() => {
    const raw = frameData?.sensors || networkData?.sensors || [
      { sensor_id: 0, name: 'R1', sensor_x: 5, sensor_y: 5 },
      { sensor_id: 1, name: 'R2', sensor_x: 50, sensor_y: 5 },
      { sensor_id: 2, name: 'R3', sensor_x: 95, sensor_y: 5 },
      { sensor_id: 3, name: 'R4', sensor_x: 20, sensor_y: 55 },
      { sensor_id: 4, name: 'R5', sensor_x: 80, sensor_y: 55 },
    ];
    return raw.map((s, idx) => ({
      ...s,
      sensor_id: s.sensor_id ?? idx,
      sxVal: getSensorX(s),
      syVal: getSensorY(s),
    }));
  }, [frameData?.sensors, networkData?.sensors]);

  const sensorById = useMemo(() => {
    const map = {};
    sensors.forEach((s, idx) => {
      map[s.sensor_id ?? idx] = s;
    });
    return map;
  }, [sensors]);

  // Communication links from actual backend adjacency matrix
  const links = useMemo(() => {
    return networkData?.communication_links || [
      { source: 0, target: 1 },
      { source: 0, target: 3 },
      { source: 1, target: 2 },
      { source: 1, target: 3 },
      { source: 1, target: 4 },
      { source: 2, target: 4 },
      { source: 3, target: 4 },
    ];
  }, [networkData?.communication_links]);

  const commRadius = networkData?.communication_radius ?? 65;

  const gnnPred = frameData?.gnn_prediction;
  const groundTruth = frameData?.ground_truth;
  const baselines = frameData?.baselines;

  const predX = gnnPred?.predicted_x;
  const predY = gnnPred?.predicted_y;
  const gtX = groundTruth?.target_x;
  const gtY = groundTruth?.target_y;
  const fusionX = baselines?.confidence_weighted_fusion?.x ?? baselines?.confidence_fusion?.x;
  const fusionY = baselines?.confidence_weighted_fusion?.y ?? baselines?.confidence_fusion?.y;

  // Trajectory trail (last 10 chronological frames)
  const trailPoints = useMemo(() => {
    if (!history || history.length < 2) return [];
    return history.slice(-10);
  }, [history]);

  // Non-overlapping callout badge layout for Ground Truth, GNN Predicted, and Sensor Fusion
  const targetCallouts = useMemo(() => {
    const items = [];
    const badgeW = 184;
    const badgeH = 22;
    const minX = marginLeft + 8;
    const maxX = marginLeft + plotWidth - badgeW - 8;
    const minY = marginTop + 8;
    const maxY = marginTop + plotHeight - badgeH - 8;

    if (predX != null && predY != null) {
      const mx = mapX(predX);
      const my = mapY(predY);
      items.push({
        id: 'gnn',
        mx,
        my,
        w: badgeW,
        h: badgeH,
        x: clamp(mx + 26, minX, maxX),
        y: clamp(my - 42, minY, maxY),
        color: '#2DD4BF',
        label: `GNN Pred (${predX.toFixed(1)}, ${predY.toFixed(1)})`,
      });
    }

    if (!isLiveInference && gtX != null && gtY != null && showGroundTruth) {
      const mx = mapX(gtX);
      const my = mapY(gtY);
      items.push({
        id: 'gt',
        mx,
        my,
        w: badgeW,
        h: badgeH,
        x: clamp(mx - badgeW - 26, minX, maxX),
        y: clamp(my - 42, minY, maxY),
        color: '#F59E0B',
        label: `Ground Truth (${gtX.toFixed(1)}, ${gtY.toFixed(1)})`,
      });
    }

    if (showFusion && fusionX != null && fusionY != null) {
      const mx = mapX(fusionX);
      const my = mapY(fusionY);
      items.push({
        id: 'fusion',
        mx,
        my,
        w: badgeW,
        h: badgeH,
        x: clamp(mx + 26, minX, maxX),
        y: clamp(my + 26, minY, maxY),
        color: '#A78BFA',
        label: `Fusion (${fusionX.toFixed(1)}, ${fusionY.toFixed(1)})`,
      });
    }

    // Iterative collision resolution so badges never overlap
    for (let pass = 0; pass < 6; pass++) {
      for (let i = 0; i < items.length; i++) {
        for (let j = i + 1; j < items.length; j++) {
          const a = items[i];
          const b = items[j];
          if (boxesOverlap(a, b, 6)) {
            const pushDown = b.y >= a.y;
            if (pushDown) {
              b.y = a.y + a.h + 8;
              if (b.y > maxY) {
                b.y = a.y - b.h - 8;
              }
            } else {
              b.y = a.y - b.h - 8;
              if (b.y < minY) {
                b.y = a.y + a.h + 8;
              }
            }
            b.y = clamp(b.y, minY, maxY);
            if (boxesOverlap(a, b, 6)) {
              b.x = clamp(b.mx > marginLeft + plotWidth / 2 ? a.x - b.w - 10 : a.x + a.w + 10, minX, maxX);
            }
          }
        }
      }
    }

    const byId = {};
    items.forEach((it) => {
      const anchorX = clamp(it.mx, it.x, it.x + it.w);
      const anchorY = clamp(it.my, it.y, it.y + it.h);
      byId[it.id] = { ...it, anchorX, anchorY };
    });
    return byId;
  }, [predX, predY, gtX, gtY, fusionX, fusionY, showGroundTruth, showFusion, isLiveInference]);

  const xTicks = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
  const yTicks = [0, 10, 20, 30, 40, 50, 60];

  const hoveredSensorObj = hoveredNode !== null ? sensorById[hoveredNode] : null;

  return (
    <div className="bg-[#1F2937] rounded-[6px] p-3.5 flex flex-col relative overflow-hidden border border-[#374151]">
      {/* 1. Header Bar with Technical Legend */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-2.5 border-b border-[#374151] text-xs">
        <div className="flex items-center gap-2">
          <span className="font-semibold text-[#F3F4F6] text-[13px]">
            Radar Network
          </span>
          <span className="font-mono text-[11px] text-[#9CA3AF] bg-[#273244] px-2 py-0.5 rounded-[4px] border border-[#374151]">
            Sensor Network (100m &times; 60m)
          </span>
        </div>

        {/* Legend */}
        <div className="flex flex-wrap items-center gap-4 text-[11px] font-mono select-none">
          {/* GNN Predicted Marker */}
          <div className="flex items-center gap-1.5">
            <svg width="14" height="14" viewBox="-7 -7 14 14">
              <circle r="4.5" fill="none" stroke="#2DD4BF" strokeWidth="1.5" />
              <line x1="-6.5" y1="0" x2="6.5" y2="0" stroke="#2DD4BF" strokeWidth="1.5" />
              <line x1="0" y1="-6.5" x2="0" y2="6.5" stroke="#2DD4BF" strokeWidth="1.5" />
            </svg>
            <span className="text-[#2DD4BF] font-medium">GNN Predicted</span>
          </div>

          {/* Ground Truth Marker */}
          {!isLiveInference && gtX != null && showGroundTruth && (
            <div className="flex items-center gap-1.5">
              <svg width="14" height="14" viewBox="-7 -7 14 14">
                <polygon points="0,-5.5 5.5,0 0,5.5 -5.5,0" fill="#D4A24C" fillOpacity="0.35" stroke="#F59E0B" strokeWidth="1.5" />
                <circle r="1.5" fill="#F59E0B" />
              </svg>
              <span className="text-[#F59E0B] font-medium">Ground Truth</span>
            </div>
          )}

          {/* Confidence Fusion Marker */}
          {showFusion && fusionX != null && (
            <div className="flex items-center gap-1.5">
              <svg width="14" height="14" viewBox="-7 -7 14 14">
                <circle r="4.8" fill="#8B7BA8" fillOpacity="0.35" stroke="#A78BFA" strokeWidth="1.5" />
                <circle r="1.8" fill="#A78BFA" />
              </svg>
              <span className="text-[#A78BFA] font-medium">Sensor Fusion</span>
            </div>
          )}

          {/* Active Radar Node Indicator */}
          <div className="flex items-center gap-1.5">
            <span className="w-3 h-3 rounded-full bg-[#151C29] border-2 border-[#4F7CAC] flex items-center justify-center">
              <span className="w-1.5 h-1.5 rounded-full bg-[#3F9B7A]" />
            </span>
            <span className="text-[#D1D5DB]">Active Radar</span>
          </div>

          {/* Missed-Detection Radar Indicator */}
          <div className="flex items-center gap-1.5">
            <span className="w-3 h-3 rounded-full bg-[#1F161D] border-2 border-[#C76B6B] flex items-center justify-center">
              <span className="w-1.5 h-1.5 rounded-full bg-[#C76B6B]" />
            </span>
            <span className="text-[#C76B6B]">Missed Detection</span>
          </div>
        </div>
      </div>

      {/* 2. SVG Radar Canvas (full card width, isometric 100m x 60m) */}
      <div className="relative w-full my-2 bg-[#111827] rounded-[6px] border border-[#374151] overflow-hidden select-none">
        <svg
          viewBox={`0 0 ${viewBoxWidth} ${viewBoxHeight}`}
          className="w-full h-auto block"
          preserveAspectRatio="xMidYMid meet"
        >
          <defs>
            <clipPath id="radar-plot-clip">
              <rect
                x={marginLeft}
                y={marginTop}
                width={plotWidth}
                height={plotHeight}
              />
            </clipPath>
          </defs>

          {/* Plot Background */}
          <rect
            x={marginLeft}
            y={marginTop}
            width={plotWidth}
            height={plotHeight}
            fill="#111827"
          />

          {/* 10-Metre Cartesian Grid Lines */}
          {xTicks.map((xVal) => (
            <line
              key={`x-grid-${xVal}`}
              x1={mapX(xVal)}
              y1={marginTop}
              x2={mapX(xVal)}
              y2={marginTop + plotHeight}
              stroke={xVal === 0 || xVal === 100 || xVal === 50 ? '#3E4C63' : '#253245'}
              strokeWidth={xVal === 50 ? 1.5 : 1.1}
              strokeDasharray={xVal === 50 || xVal === 0 || xVal === 100 ? 'none' : '4 3'}
            />
          ))}

          {yTicks.map((yVal) => (
            <line
              key={`y-grid-${yVal}`}
              x1={marginLeft}
              y1={mapY(yVal)}
              x2={marginLeft + plotWidth}
              y2={mapY(yVal)}
              stroke={yVal === 0 || yVal === 60 || yVal === 30 ? '#3E4C63' : '#253245'}
              strokeWidth={yVal === 30 ? 1.5 : 1.1}
              strokeDasharray={yVal === 30 || yVal === 0 || yVal === 60 ? 'none' : '4 3'}
            />
          ))}

          {/* Plot Outer Border */}
          <rect
            x={marginLeft}
            y={marginTop}
            width={plotWidth}
            height={plotHeight}
            fill="none"
            stroke="#4B5563"
            strokeWidth="1.75"
          />

          {/* Axis Distance Markings & Labels (10m Intervals) */}
          {xTicks.map((xVal) => {
            const posX = mapX(xVal);
            return (
              <g key={`x-tick-${xVal}`}>
                <line
                  x1={posX}
                  y1={marginTop + plotHeight}
                  x2={posX}
                  y2={marginTop + plotHeight + 5}
                  stroke="#6B7280"
                  strokeWidth="1.5"
                />
                <text
                  x={posX}
                  y={marginTop + plotHeight + 19}
                  fill="#CBD5E1"
                  fontSize="12"
                  fontWeight="600"
                  fontFamily="monospace"
                  textAnchor="middle"
                >
                  {xVal}m
                </text>
              </g>
            );
          })}

          {yTicks.map((yVal) => {
            const posY = mapY(yVal);
            return (
              <g key={`y-tick-${yVal}`}>
                <line
                  x1={marginLeft - 5}
                  y1={posY}
                  x2={marginLeft}
                  y2={posY}
                  stroke="#6B7280"
                  strokeWidth="1.5"
                />
                <text
                  x={marginLeft - 9}
                  y={posY + 4}
                  fill="#CBD5E1"
                  fontSize="12"
                  fontWeight="600"
                  fontFamily="monospace"
                  textAnchor="end"
                >
                  {yVal}m
                </text>
              </g>
            );
          })}

          {/* Axis Titles */}
          <text
            x={marginLeft + plotWidth / 2}
            y={marginTop + plotHeight + 35}
            fill="#D1D5DB"
            fontSize="12.5"
            fontWeight="600"
            fontFamily="monospace"
            textAnchor="middle"
          >
            Range X (metres)
          </text>
          <text
            x={13}
            y={marginTop + plotHeight / 2}
            fill="#D1D5DB"
            fontSize="12.5"
            fontWeight="600"
            fontFamily="monospace"
            textAnchor="middle"
            transform={`rotate(-90 13 ${marginTop + plotHeight / 2})`}
          >
            Range Y (metres)
          </text>

          {/* Clipped interior layer: range rings, trajectory trail, sightlines */}
          <g clipPath="url(#radar-plot-clip)">
            {/* Subtle Detection Range Rings Around Sensors */}
            {sensors.map((s) => {
              if (!Number.isFinite(s.sxVal) || !Number.isFinite(s.syVal)) return null;
              const sx = mapX(s.sxVal);
              const sy = mapY(s.syVal);
              return (
                <circle
                  key={`sensor-coverage-${s.sensor_id}`}
                  cx={sx}
                  cy={sy}
                  r={18 * 10}
                  fill="none"
                  stroke="#4F7CAC"
                  strokeWidth="1"
                  strokeOpacity="0.22"
                  strokeDasharray="5 5"
                />
              );
            })}

            {/* Trajectory Trail (Chronological past frames) */}
            {trailPoints.length > 1 && (
              <g id="trajectory-trail">
                {!isLiveInference && showGroundTruth && (
                  <polyline
                    fill="none"
                    stroke="#F59E0B"
                    strokeWidth="1.5"
                    strokeOpacity="0.4"
                    strokeDasharray="3 3"
                    points={trailPoints
                      .filter((pt) => pt.ground_truth?.target_x != null && pt.ground_truth?.target_y != null)
                      .map((pt) => `${mapX(pt.ground_truth.target_x)},${mapY(pt.ground_truth.target_y)}`)
                      .join(' ')}
                  />
                )}
                <polyline
                  fill="none"
                  stroke="#2DD4BF"
                  strokeWidth="2"
                  strokeOpacity="0.55"
                  points={trailPoints
                    .filter((pt) => pt.gnn_prediction?.predicted_x != null && pt.gnn_prediction?.predicted_y != null)
                    .map((pt) => `${mapX(pt.gnn_prediction.predicted_x)},${mapY(pt.gnn_prediction.predicted_y)}`)
                    .join(' ')}
                />
                {trailPoints.map((pt, idx) => {
                  const tGtX = pt.ground_truth?.target_x;
                  const tGtY = pt.ground_truth?.target_y;
                  const tPredX = pt.gnn_prediction?.predicted_x;
                  const tPredY = pt.gnn_prediction?.predicted_y;
                  const progress = (idx + 1) / trailPoints.length;
                  const opacity = 0.25 + progress * 0.65;

                  return (
                    <g key={`trail-${pt.frame_id ?? idx}`}>
                      {!isLiveInference && tGtX != null && tGtY != null && showGroundTruth && (
                        <circle
                          cx={mapX(tGtX)}
                          cy={mapY(tGtY)}
                          r="2.6"
                          fill="#F59E0B"
                          fillOpacity={opacity * 0.65}
                        />
                      )}
                      {tPredX != null && tPredY != null && (
                        <circle
                          cx={mapX(tPredX)}
                          cy={mapY(tPredY)}
                          r="3.2"
                          fill="#2DD4BF"
                          fillOpacity={opacity}
                        />
                      )}
                    </g>
                  );
                })}
              </g>
            )}

            {/* Individual Sensor Local Estimation Sightlines */}
            {showEstimates && (
              <g id="sensor-estimates">
                {sensors.map((s) => {
                  if (
                    !Number.isFinite(s.sxVal) ||
                    !Number.isFinite(s.syVal) ||
                    s.estimated_x == null ||
                    s.estimated_y == null
                  ) {
                    return null;
                  }
                  const isActive = s.detected !== undefined
                    ? Boolean(s.detected)
                    : (s.detection_confidence ?? 0) >= 0.4;
                  const ex = mapX(s.estimated_x);
                  const ey = mapY(s.estimated_y);
                  const sx = mapX(s.sxVal);
                  const sy = mapY(s.syVal);

                  return (
                    <g key={`est-${s.sensor_id}`} opacity={isActive ? 0.65 : 0.35}>
                      <line
                        x1={sx}
                        y1={sy}
                        x2={ex}
                        y2={ey}
                        stroke={isActive ? '#60A5FA' : '#C76B6B'}
                        strokeWidth={isActive ? '1.6' : '1.3'}
                        strokeDasharray={isActive ? '5 4' : '3 4'}
                      />
                      <line
                        x1={ex - 4.5}
                        y1={ey}
                        x2={ex + 4.5}
                        y2={ey}
                        stroke={isActive ? '#60A5FA' : '#C76B6B'}
                        strokeWidth="2"
                      />
                      <line
                        x1={ex}
                        y1={ey - 4.5}
                        x2={ex}
                        y2={ey + 4.5}
                        stroke={isActive ? '#60A5FA' : '#C76B6B'}
                        strokeWidth="2"
                      />
                    </g>
                  );
                })}
              </g>
            )}
          </g>

          {/* 3. Communication Mesh Links (7 Full-Duplex 5G Links) */}
          {showLinks && (
            <g id="communication-links">
              {links.map((link, idx) => {
                const s1 = sensorById[link.source] ?? sensors[link.source];
                const s2 = sensorById[link.target] ?? sensors[link.target];
                if (
                  !s1 ||
                  !s2 ||
                  !Number.isFinite(s1.sxVal) ||
                  !Number.isFinite(s1.syVal) ||
                  !Number.isFinite(s2.sxVal) ||
                  !Number.isFinite(s2.syVal)
                ) {
                  return null;
                }

                return (
                  <line
                    key={`comm-link-${idx}`}
                    x1={mapX(s1.sxVal)}
                    y1={mapY(s1.syVal)}
                    x2={mapX(s2.sxVal)}
                    y2={mapY(s2.syVal)}
                    stroke="#60A5FA"
                    strokeWidth="2.2"
                    strokeOpacity="0.6"
                    strokeDasharray="7 5"
                  />
                );
              })}
            </g>
          )}

          {/* 4. Radar Sensors R1 - R5 (Enlarged, Unclipped, Active vs Missed States) */}
          <g id="radar-nodes">
            {sensors.map((s) => {
              if (!Number.isFinite(s.sxVal) || !Number.isFinite(s.syVal)) return null;
              const sx = mapX(s.sxVal);
              const sy = mapY(s.syVal);
              const isActive = s.detected !== undefined
                ? Boolean(s.detected)
                : (s.detection_confidence ?? 0.8) >= 0.4;
              const isHovered = hoveredNode === s.sensor_id;

              const labelW = isActive ? 46 : 64;
              const labelH = 22;
              const placeLeft = s.sxVal > 80;
              const placeBelow = s.syVal > 48;
              const labelX = placeLeft ? sx - labelW - 18 : sx + 18;
              const labelY = placeBelow ? sy + 8 : sy - labelH - 6;
              const labelText = s.name || `R${s.sensor_id + 1}`;

              return (
                <g
                  key={`radar-sensor-${s.sensor_id}`}
                  className="cursor-pointer"
                  onMouseEnter={() => setHoveredNode(s.sensor_id)}
                  onMouseLeave={() => setHoveredNode(null)}
                >
                  {/* Outer State Halo */}
                  <circle
                    cx={sx}
                    cy={sy}
                    r="17"
                    fill={isActive ? '#3F9B7A' : '#C76B6B'}
                    fillOpacity={isActive ? 0.12 : 0.1}
                    stroke={isActive ? '#3F9B7A' : '#C76B6B'}
                    strokeWidth="1.6"
                    strokeOpacity={isActive ? 0.65 : 0.8}
                    strokeDasharray={isActive ? 'none' : '4 3'}
                  />

                  {/* Main Circular Sensor Body */}
                  <circle
                    cx={sx}
                    cy={sy}
                    r="11"
                    fill={isActive ? '#151C29' : '#24171D'}
                    stroke={isHovered ? '#F3F4F6' : isActive ? '#4F7CAC' : '#C76B6B'}
                    strokeWidth="2.8"
                  />

                  {/* Sensor Core Pip */}
                  <circle
                    cx={sx}
                    cy={sy}
                    r="4.5"
                    fill={isActive ? '#3F9B7A' : '#C76B6B'}
                  />

                  {/* Directional Antenna Tick */}
                  <line
                    x1={sx}
                    y1={sy - 11}
                    x2={sx}
                    y2={sy - 17}
                    stroke={isActive ? '#60A5FA' : '#C76B6B'}
                    strokeWidth="2.2"
                  />

                  {/* Clear Unclipped Radar Label Pill */}
                  <g transform={`translate(${labelX}, ${labelY})`}>
                    <rect
                      x="0"
                      y="0"
                      width={labelW}
                      height={labelH}
                      rx="4"
                      fill="#151C29"
                      fillOpacity="0.95"
                      stroke={isActive ? '#4F7CAC' : '#C76B6B'}
                      strokeWidth="1.25"
                    />
                    <circle
                      cx="10"
                      cy={labelH / 2}
                      r="3"
                      fill={isActive ? '#3F9B7A' : '#C76B6B'}
                    />
                    <text
                      x="18"
                      y={labelH / 2 + 4}
                      fill={isActive ? '#F3F4F6' : '#FCA5A5'}
                      fontSize="12"
                      fontWeight="700"
                      fontFamily="monospace"
                    >
                      {isActive ? labelText : `${labelText}!`}
                    </text>
                  </g>
                </g>
              );
            })}
          </g>

          {/* 5. Enlarged Target Markers & Non-Overlapping Callout Badges */}
          <g id="targets-layer">
            {/* A. SENSOR FUSION (Purple Ring) */}
            {showFusion && fusionX != null && fusionY != null && (
              <g
                className="cursor-pointer"
                onMouseEnter={() => setHoveredTarget('fusion')}
                onMouseLeave={() => setHoveredTarget(null)}
              >
                {targetCallouts.fusion && (
                  <line
                    x1={mapX(fusionX)}
                    y1={mapY(fusionY)}
                    x2={targetCallouts.fusion.anchorX}
                    y2={targetCallouts.fusion.anchorY}
                    stroke="#A78BFA"
                    strokeWidth="1.6"
                    strokeOpacity="0.85"
                  />
                )}
                <circle
                  cx={mapX(fusionX)}
                  cy={mapY(fusionY)}
                  r="11"
                  fill="#273244"
                  fillOpacity="0.55"
                  stroke="#A78BFA"
                  strokeWidth="2.6"
                />
                <circle cx={mapX(fusionX)} cy={mapY(fusionY)} r="3.5" fill="#A78BFA" />
              </g>
            )}

            {/* B. GROUND TRUTH (Amber Diamond) */}
            {!isLiveInference && gtX != null && gtY != null && showGroundTruth && (
              <g
                className="cursor-pointer"
                onMouseEnter={() => setHoveredTarget('gt')}
                onMouseLeave={() => setHoveredTarget(null)}
              >
                {targetCallouts.gt && (
                  <line
                    x1={mapX(gtX)}
                    y1={mapY(gtY)}
                    x2={targetCallouts.gt.anchorX}
                    y2={targetCallouts.gt.anchorY}
                    stroke="#F59E0B"
                    strokeWidth="1.6"
                    strokeOpacity="0.85"
                  />
                )}
                <polygon
                  points={`
                    ${mapX(gtX)},${mapY(gtY) - 12}
                    ${mapX(gtX) + 12},${mapY(gtY)}
                    ${mapX(gtX)},${mapY(gtY) + 12}
                    ${mapX(gtX) - 12},${mapY(gtY)}
                  `}
                  fill="#D4A24C"
                  fillOpacity="0.28"
                  stroke="#F59E0B"
                  strokeWidth="2.6"
                />
                <circle cx={mapX(gtX)} cy={mapY(gtY)} r="3.2" fill="#F59E0B" />
              </g>
            )}

            {/* C. GNN PREDICTION (Teal Crosshair + Circle) */}
            {predX != null && predY != null && (
              <g
                className="cursor-pointer"
                onMouseEnter={() => setHoveredTarget('gnn')}
                onMouseLeave={() => setHoveredTarget(null)}
              >
                {targetCallouts.gnn && (
                  <line
                    x1={mapX(predX)}
                    y1={mapY(predY)}
                    x2={targetCallouts.gnn.anchorX}
                    y2={targetCallouts.gnn.anchorY}
                    stroke="#2DD4BF"
                    strokeWidth="1.7"
                    strokeOpacity="0.9"
                  />
                )}
                <circle
                  cx={mapX(predX)}
                  cy={mapY(predY)}
                  r="12"
                  fill="none"
                  stroke="#2DD4BF"
                  strokeWidth="2.6"
                />
                <line x1={mapX(predX) - 18} y1={mapY(predY)} x2={mapX(predX) - 5} y2={mapY(predY)} stroke="#2DD4BF" strokeWidth="2.4" />
                <line x1={mapX(predX) + 5} y1={mapY(predY)} x2={mapX(predX) + 18} y2={mapY(predY)} stroke="#2DD4BF" strokeWidth="2.4" />
                <line x1={mapX(predX)} y1={mapY(predY) - 18} x2={mapX(predX)} y2={mapY(predY) - 5} stroke="#2DD4BF" strokeWidth="2.4" />
                <line x1={mapX(predX)} y1={mapY(predY) + 5} x2={mapX(predX)} y2={mapY(predY) + 18} stroke="#2DD4BF" strokeWidth="2.4" />
                <circle cx={mapX(predX)} cy={mapY(predY)} r="3.2" fill="#2DD4BF" />
              </g>
            )}

            {/* Non-overlapping Target Callout Badges (Rendered Above Markers) */}
            {Object.values(targetCallouts).map((badge) => (
              <g
                key={`callout-${badge.id}`}
                transform={`translate(${badge.x}, ${badge.y})`}
                className="pointer-events-none"
              >
                <rect
                  x="0"
                  y="0"
                  width={badge.w}
                  height={badge.h}
                  rx="4"
                  fill="#151C29"
                  fillOpacity="0.95"
                  stroke={badge.color}
                  strokeWidth="1.25"
                />
                <text
                  x={badge.w / 2}
                  y={14.5}
                  fill={badge.color}
                  fontSize="11"
                  fontWeight="600"
                  fontFamily="monospace"
                  textAnchor="middle"
                >
                  {badge.label}
                </text>
              </g>
            ))}
          </g>
        </svg>

        {/* 6. Interactive Hover Tooltip for Radar Nodes */}
        {hoveredSensorObj && (
          <div className="absolute top-3 left-3 bg-[#1F2937] border border-[#374151] p-2.5 rounded-[6px] text-xs font-mono shadow-md pointer-events-none z-20">
            <div className="flex items-center gap-1.5 text-[#F3F4F6] font-semibold mb-1 border-b border-[#374151] pb-1">
              <Radio className="w-3.5 h-3.5 text-[#4F7CAC]" />
              <span>Sensor {hoveredSensorObj.name || `R${hoveredNode + 1}`}</span>
              <span className="ml-auto text-[11px] text-[#9CA3AF] font-normal">Node #{hoveredNode}</span>
            </div>
            <div className="text-[#D1D5DB] space-y-0.5 text-[11px]">
              <div className="flex justify-between gap-4">
                <span className="text-[#9CA3AF]">Position:</span>
                <span className="font-semibold text-[#F3F4F6]">
                  ({hoveredSensorObj.sxVal}m, {hoveredSensorObj.syVal}m)
                </span>
              </div>
              <div className="flex justify-between gap-4">
                <span className="text-[#9CA3AF]">Local Est:</span>
                <span className="font-semibold text-[#4F7CAC]">
                  ({hoveredSensorObj.estimated_x?.toFixed(1) ?? '--'}, {hoveredSensorObj.estimated_y?.toFixed(1) ?? '--'})m
                </span>
              </div>
              <div className="flex justify-between gap-4">
                <span className="text-[#9CA3AF]">SNR:</span>
                <span className="text-[#F3F4F6]">{hoveredSensorObj.snr?.toFixed(1) ?? '--'} dB</span>
              </div>
              <div className="flex justify-between gap-4">
                <span className="text-[#9CA3AF]">Confidence:</span>
                <span className={(hoveredSensorObj.detection_confidence ?? 0) < 0.4 ? 'text-[#C76B6B] font-semibold' : 'text-[#3F9B7A] font-semibold'}>
                  {((hoveredSensorObj.detection_confidence ?? 0) * 100).toFixed(1)}%
                </span>
              </div>
              <div className="flex justify-between gap-4">
                <span className="text-[#9CA3AF]">GNN Probability:</span>
                <span className="text-[#2DD4BF] font-semibold">
                  {gnnPred?.detection_probability != null ? `${(gnnPred.detection_probability * 100).toFixed(1)}%` : '--'}
                </span>
              </div>
            </div>
          </div>
        )}

        {/* 7. Interactive Hover Tooltip for Targets */}
        {hoveredTarget !== null && (
          <div className="absolute top-3 right-3 bg-[#1F2937] border border-[#374151] p-2.5 rounded-[6px] text-xs font-mono shadow-md pointer-events-none z-20">
            <div className="flex items-center gap-1.5 text-[#F3F4F6] font-semibold mb-1 border-b border-[#374151] pb-1">
              <Target className="w-3.5 h-3.5 text-[#4F7CAC]" />
              <span>
                {hoveredTarget === 'gnn' ? 'GNN Predicted' : hoveredTarget === 'gt' ? 'Ground Truth' : 'Sensor Fusion'}
              </span>
            </div>
            <div className="text-[#D1D5DB] space-y-0.5 text-[11px]">
              <div className="flex justify-between gap-4">
                <span className="text-[#9CA3AF]">Coordinates:</span>
                <span className="font-semibold text-[#F3F4F6]">
                  {hoveredTarget === 'gnn'
                    ? `(${predX?.toFixed(2) ?? '--'}, ${predY?.toFixed(2) ?? '--'})m`
                    : hoveredTarget === 'gt'
                    ? `(${gtX?.toFixed(2) ?? '--'}, ${gtY?.toFixed(2) ?? '--'})m`
                    : `(${fusionX?.toFixed(2) ?? '--'}, ${fusionY?.toFixed(2) ?? '--'})m`}
                </span>
              </div>
              <div className="flex justify-between gap-4">
                <span className="text-[#9CA3AF]">Detection Prob:</span>
                <span className="text-[#3F9B7A] font-semibold">
                  {gnnPred?.detection_probability != null ? `${(gnnPred.detection_probability * 100).toFixed(1)}%` : '--'}
                </span>
              </div>
              {!isLiveInference && gnnPred?.localization_error != null && (
                <div className="flex justify-between gap-4">
                  <span className="text-[#9CA3AF]">Euclidean Error:</span>
                  <span className="text-[#F59E0B] font-semibold">
                    {gnnPred.localization_error.toFixed(3)} m
                  </span>
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* 3. Clean Technical Telemetry Footer */}
      <div className="pt-1.5 border-t border-[#374151] flex flex-wrap items-center justify-between text-[11px] font-mono text-[#9CA3AF]">
        <div className="flex items-center gap-3">
          <span className="flex items-center gap-1">
            <Activity className="w-3 h-3 text-[#4F7CAC]" />
            Field: 0–100m X &bull; 0–60m Y
          </span>
          <span className="text-[#374151]">|</span>
          <span>5G Links: {links.length} mesh links (r = {commRadius}m)</span>
        </div>

        <div className="flex items-center gap-3">
          {!isLiveInference && gtX != null && (
            <span>
              Actual: ({gtX.toFixed(2)}, {gtY.toFixed(2)})m
            </span>
          )}
          {predX != null && (
            <span className="text-[#2DD4BF] font-medium">
              Predicted: ({predX.toFixed(2)}, {predY.toFixed(2)})m
            </span>
          )}
          {!isLiveInference && gnnPred?.localization_error != null && (
            <span className="text-[#F3F4F6] bg-[#273244] px-1.5 py-0.5 rounded-[4px] border border-[#374151]">
              Error: {gnnPred.localization_error.toFixed(3)}m
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
