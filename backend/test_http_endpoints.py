"""
Live HTTP Integration Verification for Cooperative Radar Backend
Starts uvicorn in a daemon thread, executes genuine HTTP requests to
http://127.0.0.1:8000 for all endpoints, and verifies response codes and payloads.
"""

import sys
import os
import time
import json
import urllib.request
import urllib.error
import threading
import uvicorn

# Path setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import main

class ServerThread(threading.Thread):
    def __init__(self, app, host="127.0.0.1", port=8000):
        super().__init__(daemon=True)
        config = uvicorn.Config(app=app, host=host, port=port, log_level="warning")
        self.server = uvicorn.Server(config=config)

    def run(self):
        self.server.run()

    def stop(self):
        self.server.should_exit = True

def make_http_request(url, method="GET", data=None):
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
        req_data = json.dumps(data).encode("utf-8")
    else:
        req_data = None
        
    req = urllib.request.Request(url, data=req_data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            status = resp.status
            body = resp.read().decode("utf-8")
            return status, json.loads(body)
    except urllib.error.HTTPError as e:
        status = e.code
        body = e.read().decode("utf-8")
        try:
            return status, json.loads(body)
        except:
            return status, body

def run_tests():
    print("=" * 80)
    print("STARTING LIVE HTTP ENDPOINT VERIFICATION (http://127.0.0.1:8000)")
    print("=" * 80)
    
    server_thread = ServerThread(main.app, host="127.0.0.1", port=8000)
    server_thread.start()
    
    # Wait for server to be responsive
    base_url = "http://127.0.0.1:8000"
    connected = False
    for attempt in range(15):
        try:
            status, body = make_http_request(f"{base_url}/health")
            if status == 200 and body.get("status") == "healthy":
                connected = True
                print(f"Server is listening and responsive (attempt {attempt+1})")
                break
        except Exception:
            time.sleep(0.3)
            
    if not connected:
        print("[FAIL] Could not establish connection to live server.")
        server_thread.stop()
        sys.exit(1)
        
    passed = 0
    failed = 0
    
    # 1. GET /health
    print("\n1. Testing GET /health ...")
    status, res = make_http_request(f"{base_url}/health")
    if status == 200 and res.get("status") == "healthy" and res.get("model_loaded") is True:
        print(f"  [PASS] 200 OK | status: {res['status']}, model_loaded: {res['model_loaded']}, frames: {res['total_dataset_frames']}")
        passed += 1
    else:
        print(f"  [FAIL] Status {status} | {res}")
        failed += 1
        
    # 2. GET /network
    print("\n2. Testing GET /network ...")
    status, res = make_http_request(f"{base_url}/network")
    if status == 200 and len(res.get("sensors", [])) == 5 and len(res.get("communication_links", [])) == 7:
        print(f"  [PASS] 200 OK | 5 sensors, 7 edges, feature count: {len(res['feature_names'])}")
        passed += 1
    else:
        print(f"  [FAIL] Status {status} | {res}")
        failed += 1
        
    # 3. GET /demo/0
    print("\n3. Testing GET /demo/0 ...")
    status, res = make_http_request(f"{base_url}/demo/0")
    if status == 200 and res.get("frame_id") == 0:
        pred = res["gnn_prediction"]
        gt = res["ground_truth"]
        print(f"  [PASS] 200 OK | GT: ({gt['target_x']:.1f}, {gt['target_y']:.1f}), Pred: ({pred['predicted_x']:.1f}, {pred['predicted_y']:.1f}), Err: {pred['localization_error']:.2f}m")
        passed += 1
    else:
        print(f"  [FAIL] Status {status} | {res}")
        failed += 1
        
    # 4. GET /demo/100
    print("\n4. Testing GET /demo/100 ...")
    status, res = make_http_request(f"{base_url}/demo/100")
    if status == 200 and res.get("frame_id") == 100:
        pred = res["gnn_prediction"]
        gt = res["ground_truth"]
        print(f"  [PASS] 200 OK | GT: ({gt['target_x']:.1f}, {gt['target_y']:.1f}), Pred: ({pred['predicted_x']:.1f}, {pred['predicted_y']:.1f}), Err: {pred['localization_error']:.2f}m")
        passed += 1
    else:
        print(f"  [FAIL] Status {status} | {res}")
        failed += 1
        
    # 5. GET /demo/9999
    print("\n5. Testing GET /demo/9999 ...")
    status, res = make_http_request(f"{base_url}/demo/9999")
    if status == 200 and res.get("frame_id") == 9999:
        pred = res["gnn_prediction"]
        gt = res["ground_truth"]
        print(f"  [PASS] 200 OK | GT: ({gt['target_x']:.1f}, {gt['target_y']:.1f}), Pred: ({pred['predicted_x']:.1f}, {pred['predicted_y']:.1f}), Err: {pred['localization_error']:.2f}m")
        passed += 1
    else:
        print(f"  [FAIL] Status {status} | {res}")
        failed += 1

    # 6. GET /metrics
    print("\n6. Testing GET /metrics ...")
    status, res = make_http_request(f"{base_url}/metrics")
    if status == 200 and "detection_accuracy" in res and len(res.get("test_comparison", [])) == 3:
        print(f"  [PASS] 200 OK | Accuracy: {res['detection_accuracy']*100:.2f}%, F1: {res['detection_f1']*100:.2f}%")
        passed += 1
    else:
        print(f"  [FAIL] Status {status} | {res}")
        failed += 1

    # 7. POST /predict
    print("\n7. Testing POST /predict ...")
    payload = {
        "sensors": [
            {"sensor_id": 0, "sensor_x": 5.0, "sensor_y": 5.0, "estimated_x": 50.2, "estimated_y": 35.1, "radial_velocity": 0.1, "snr": 18.0, "detection_confidence": 0.90},
            {"sensor_id": 1, "sensor_x": 50.0, "sensor_y": 5.0, "estimated_x": 49.8, "estimated_y": 34.9, "radial_velocity": -0.05, "snr": 22.0, "detection_confidence": 0.95},
            {"sensor_id": 2, "sensor_x": 95.0, "sensor_y": 5.0, "estimated_x": 50.5, "estimated_y": 35.3, "radial_velocity": -0.12, "snr": 16.5, "detection_confidence": 0.85},
            {"sensor_id": 3, "sensor_x": 20.0, "sensor_y": 55.0, "estimated_x": 49.7, "estimated_y": 35.0, "radial_velocity": 0.08, "snr": 19.0, "detection_confidence": 0.92},
            {"sensor_id": 4, "sensor_x": 80.0, "sensor_y": 55.0, "estimated_x": 50.1, "estimated_y": 35.2, "radial_velocity": -0.02, "snr": 17.5, "detection_confidence": 0.88}
        ]
    }
    status, res = make_http_request(f"{base_url}/predict", method="POST", data=payload)
    if status == 200 and res.get("mode") == "live_inference":
        loc = res["localization"]
        det = res["detection"]
        print(f"  [PASS] 200 OK | Pred: ({loc['predicted_x']:.2f}, {loc['predicted_y']:.2f}), Target: {det['target_detected']} (p={det['detection_probability']:.3f})")
        passed += 1
    else:
        print(f"  [FAIL] Status {status} | {res}")
        failed += 1

    print("\n" + "=" * 80)
    print(f"LIVE HTTP VERIFICATION COMPLETE: {passed} PASSED, {failed} FAILED")
    print("=" * 80)
    
    server_thread.stop()

if __name__ == "__main__":
    run_tests()

