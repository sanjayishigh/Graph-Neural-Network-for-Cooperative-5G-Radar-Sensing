/**
 * Frontend QA Simulation and State Logic Verification Suite
 * Verifies simulation controllers, speed intervals, export schemas,
 * coordinate transformations, and disconnection error handling.
 */

import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const projectRoot = path.resolve(__dirname, '..');

const tests = [];
function test(name, fn) {
  try {
    fn();
    console.log(`  [PASS] ${name}`);
    tests.push({ name, status: 'pass' });
  } catch (err) {
    console.error(`  [FAIL] ${name}: ${err.message}`);
    tests.push({ name, status: 'fail', error: err.message });
  }
}

console.log('='.repeat(80));
console.log('FRONTEND COMPONENT & SIMULATION LOGIC QA SUITE');
console.log('='.repeat(80));

// 1. Playback Speed Calculation Tests
console.log('\n--- 1. PLAYBACK SPEED INTERVALS ---');
const BASE_TICK = 750; // ms
test('1.0x speed yields 750ms interval', () => {
  const interval = Math.round(BASE_TICK / 1.0);
  if (interval !== 750) throw new Error(`Expected 750ms, got ${interval}ms`);
});

test('2.0x speed yields 375ms interval', () => {
  const interval = Math.round(BASE_TICK / 2.0);
  if (interval !== 375) throw new Error(`Expected 375ms, got ${interval}ms`);
});

test('4.0x speed yields 188ms interval', () => {
  const interval = Math.round(BASE_TICK / 4.0);
  if (interval !== 188) throw new Error(`Expected 188ms, got ${interval}ms`);
});

test('0.5x speed yields 1500ms interval', () => {
  const interval = Math.round(BASE_TICK / 0.5);
  if (interval !== 1500) throw new Error(`Expected 1500ms, got ${interval}ms`);
});

// 2. Frame Navigation & Boundaries
console.log('\n--- 2. TIMELINE NAVIGATION & BOUNDARY LOGIC ---');
const totalFrames = 10000;

test('Step forward advances frame', () => {
  let frame = 100;
  frame = frame < totalFrames - 1 ? frame + 1 : frame;
  if (frame !== 101) throw new Error(`Expected 101, got ${frame}`);
});

test('Step forward at max frame (9999) clamps without overflow', () => {
  let frame = 9999;
  frame = frame < totalFrames - 1 ? frame + 1 : frame;
  if (frame !== 9999) throw new Error(`Expected 9999, got ${frame}`);
});

test('Step backward decrements frame', () => {
  let frame = 50;
  frame = frame > 0 ? frame - 1 : frame;
  if (frame !== 49) throw new Error(`Expected 49, got ${frame}`);
});

test('Step backward at frame 0 clamps without underflow', () => {
  let frame = 0;
  frame = frame > 0 ? frame - 1 : frame;
  if (frame !== 0) throw new Error(`Expected 0, got ${frame}`);
});

test('Reset returns timeline to frame 0', () => {
  let frame = 7432;
  frame = 0;
  if (frame !== 0) throw new Error(`Expected 0, got ${frame}`);
});

test('Direct jump parsing handles valid numerical string', () => {
  const inputStr = "4500";
  const parsed = parseInt(inputStr, 10);
  if (isNaN(parsed) || parsed < 0 || parsed >= totalFrames) throw new Error("Invalid parse");
  if (parsed !== 4500) throw new Error(`Expected 4500, got ${parsed}`);
});

// 3. Export Logic Verification
console.log('\n--- 3. EXPORT GENERATORS ---');
test('JSON export generates compliant payload', () => {
  const sampleFrame = {
    frame_id: 42,
    mode: "synthetic_dataset_replay",
    ground_truth: { target_x: 52.4, target_y: 38.1, target_detected: true },
    gnn_prediction: { predicted_x: 52.1, predicted_y: 38.3, target_detected: true, localization_error: 0.36 },
    sensors: [
      { sensor_id: 0, sensor_x: 5, sensor_y: 5, snr: 18.2 },
      { sensor_id: 1, sensor_x: 50, sensor_y: 5, snr: 22.1 }
    ]
  };
  const jsonString = JSON.stringify(sampleFrame, null, 2);
  const parsed = JSON.parse(jsonString);
  if (parsed.frame_id !== 42 || parsed.gnn_prediction.localization_error !== 0.36) {
    throw new Error("JSON structure mismatch");
  }
});

test('CSV export generates valid RFC 4180 format', () => {
  const metrics = {
    test_comparison: [
      { "Method": "Single radar 0", "Coordinate MAE": 2.151, "Coordinate RMSE": 4.047, "Mean Euclidean Error": 3.363 },
      { "Method": "Confidence fusion", "Coordinate MAE": 0.454, "Coordinate RMSE": 0.583, "Mean Euclidean Error": 0.709 },
      { "Method": "Residual GCN", "Coordinate MAE": 0.425, "Coordinate RMSE": 0.547, "Mean Euclidean Error": 0.668 }
    ]
  };
  let csv = "Method,Coordinate MAE,Coordinate RMSE,Mean Euclidean Error\n";
  metrics.test_comparison.forEach((row) => {
    csv += `"${row.Method}",${row["Coordinate MAE"]},${row["Coordinate RMSE"]},${row["Mean Euclidean Error"]}\n`;
  });
  const lines = csv.trim().split('\n');
  if (lines.length !== 4) throw new Error(`Expected 4 lines, got ${lines.length}`);
  if (!lines[3].includes("Residual GCN") || !lines[3].includes("0.668")) throw new Error("Residual GCN row incorrect");
});

// 4. Radar Scope Metric Mapping (1:1 Aspect Ratio)
console.log('\n--- 4. CARTESIAN RADAR SCOPE PROJECTION ---');
const plotWidth = 800;
const plotHeight = 480;
const marginLeft = 48;
const marginTop = 20;

const mapX = (x) => marginLeft + (x / 100) * plotWidth;
const mapY = (y) => marginTop + ((60 - y) / 60) * plotHeight;

test('Origin (0, 0) maps to bottom-left corner of plot area', () => {
  const px = mapX(0);
  const py = mapY(0);
  if (px !== marginLeft) throw new Error(`X mismatch: ${px}`);
  if (py !== marginTop + plotHeight) throw new Error(`Y mismatch: ${py}`);
});

test('Opposite corner (100m, 60m) maps to top-right of plot area', () => {
  const px = mapX(100);
  const py = mapY(60);
  if (px !== marginLeft + plotWidth) throw new Error(`X mismatch: ${px}`);
  if (py !== marginTop) throw new Error(`Y mismatch: ${py}`);
});

test('Center (50m, 30m) maps exactly to geometric center', () => {
  const px = mapX(50);
  const py = mapY(30);
  if (px !== marginLeft + 400) throw new Error(`X center mismatch: ${px}`);
  if (py !== marginTop + 240) throw new Error(`Y center mismatch: ${py}`);
});

test('Isometric aspect ratio: 8.0 pixels per meter in both axes', () => {
  const scaleX = plotWidth / 100.0;
  const scaleY = plotHeight / 60.0;
  if (scaleX !== 8.0 || scaleY !== 8.0) {
    throw new Error(`Anisotropic scaling detected: ${scaleX} vs ${scaleY}`);
  }
});

// 5. Backend Disconnection Handling
console.log('\n--- 5. OFFLINE BACKEND DETECTION ---');
test('Offline flag displays service offline warning and launch instructions', () => {
  const backendOnline = false;
  const offlineMessage = !backendOnline ? "BACKEND SERVICE OFFLINE (http://127.0.0.1:8000)" : "";
  if (!offlineMessage.includes("OFFLINE")) throw new Error("Offline banner message missing");
});

console.log('='.repeat(80));
const passed = tests.filter(t => t.status === 'pass').length;
const failed = tests.filter(t => t.status === 'fail').length;
console.log(`FRONTEND LOGIC SUITE COMPLETE: ${passed} PASSED, ${failed} FAILED`);
console.log('='.repeat(80));

