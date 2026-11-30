"""
Vibration Data Receiver and Fault Detection Engine.

This script serves as the central node for the PHM 2009 vibration analysis pipeline.
It subscribes to the MQTT topic 'factory/phm2009/vibration', receives raw vibration
windows, and performs real-time fault diagnosis for both gear and bearing components.

Workflow:
1. Initialization: Loads the healthy baseline (Run_80.csv) for comparative analysis.
2. Message Handling: Processes incoming MQTT payloads, validates window structure
   (WINDOW_SIZE=4096), and separates bearing and gear datasets.
3. Analysis: Delegates signal processing to 'VA.py' to compute fault metrics.
4. Verification: Applies a persistence logic; a fault is confirmed only if it 
   is detected in at least 20% of the total processed windows.

Technical Specifications:
- Sampling Frequency (FS): ~66.67 kHz
- Processing Window Size: 4096 samples
- Communication: MQTT (QoS=1)

Dependencies:
- VA.py: Core DSP logic and fault detection functions.
"""

import json
from pathlib import Path
import numpy as np
import paho.mqtt.client as mqtt



from VA import (
    FS,
    WINDOW_SIZE,
    STEP_SIZE,
    DATA_DIR,
    detect_window_faults,
    load_run_csv_bearing,
    load_run_csv_gear
    
)



BROKER_HOST = "localhost"
BROKER_PORT = 1883
TOPIC = "factory/phm2009/vibration"
BASELINE_FILE = DATA_DIR / "Run_80.csv"

# ANSI escape codes for terminal text styling
YELLOW_BOLD = "\033[1;33m"
RESET = "\033[0m"

print("[INIT] Loading baseline file...")


baseline_bearing_windows = load_run_csv_bearing(BASELINE_FILE, fs=FS)
baseline_gear_windows = load_run_csv_gear(BASELINE_FILE)

print("[INIT] Baseline files loaded successfully.")


def on_connect(client, userdata, flags, reason_code):
    if reason_code == 0:
        print("[MQTT] Connected to broker.")
        client.subscribe(TOPIC)
        print(f"[MQTT] Subscribed to topic: {TOPIC}")
    else:
        print(
            f"[MQTT ERROR] Connection failed. "
            f"Reason code: {reason_code}"
        )

MIN_FAULT_WINDOWS = 4
run_faults = {}

def on_message(client, userdata, message):
    try:
        data = json.loads(
            message.payload.decode("utf-8")
        )
    except Exception as error:
        print(f"[ERROR] Could not decode MQTT message: {error}")
        return

    file_name = data["file_name"]
    window_index = int(data["window_index"])
    shaft_frequency = float(data["shaft_frequency"])
    total_windows = data["total_windows"]

    # ---------------- 1. Extract Windows ----------------
    gear_ch0_window = np.asarray(
        data["gear"]["channel_0"],
        dtype=np.float64,
    )
    gear_ch1_window = np.asarray(
        data["gear"]["channel_1"],
        dtype=np.float64,
    )

    bearing_ch0_window = np.asarray(
        data["bearing"]["channel_0"],
        dtype=np.float64,
    )
    bearing_ch1_window = np.asarray(
        data["bearing"]["channel_1"],
        dtype=np.float64,
    )

    # ---------------- 2. Validate Sizes ----------------
    if len(gear_ch0_window) != WINDOW_SIZE or len(gear_ch1_window) != WINDOW_SIZE:
        print(f"[ERROR] Invalid gear window size at window {window_index}")
        return

    if len(bearing_ch0_window) != WINDOW_SIZE or len(bearing_ch1_window) != WINDOW_SIZE:
        print(f"[ERROR] Invalid bearing window size at window {window_index}")
        return

    # ---------------- 3. Validate Baseline Bounds ----------------
    if window_index >= len(baseline_gear_windows["channel_0"]):
        print(f"[ERROR] Baseline does not contain window {window_index}.")
        return

    current_gear_window = {
        "channel_0": gear_ch0_window,
        "channel_1": gear_ch1_window,
    }
    current_bearing_window = {
        "channel_0": bearing_ch0_window,
        "channel_1": bearing_ch1_window,
    }
    

    results= detect_window_faults(
        current_gear_windows=current_gear_window,
        baseline_gear_windows=baseline_gear_windows,
        current_bearing_windows=current_bearing_window,
        baseline_bearing_windows=baseline_bearing_windows,
        fs=FS,
        input_shaft_frequency=shaft_frequency,
        window_number=window_index,
        
    )
    
    detected_faults = set()
    for ch in ["channel_0", "channel_1"]:
        results_ch = results.get(ch, {})
        detected_faults.update(results_ch.keys())

    if file_name not in run_faults:
        run_faults[file_name] = {"total_counts": {}}
    file_state = run_faults[file_name]
    
    faults_text = ", ".join(sorted(detected_faults)) if detected_faults else "No faults detected"

    print(
        f"[ANALYZED] File: {file_name} | "
        f"Window: {window_index + 1}/{total_windows} | "
        f"Faults: {faults_text}"
    )

    # Add each detected fault to this file's total counter
    for fault_name in detected_faults:
        file_state["total_counts"][fault_name] = (
            file_state["total_counts"].get(fault_name, 0) + 1
        )
    
    
    if window_index == total_windows - 1:
        # 15% of total windows, rounded up
        required_windows = (total_windows * 15 + 99) // 100

        # Only confirm faults that appear in at least 15% of the windows
        confirmed_faults = [
            fault_name
            for fault_name, count in file_state["total_counts"].items()
            if count >= required_windows
        ]

        print("\n" + YELLOW_BOLD + "=" * 60 + RESET)
        print(f"{YELLOW_BOLD}[FILE COMPLETE] {file_name}{RESET}")

        if confirmed_faults:
            print(
                f"{YELLOW_BOLD}[FINAL RESULT] Confirmed faults "
                f"(detected in at least {required_windows} windows, "
                f"which is 15% of the file):{RESET}"
            )

            for fault_name in sorted(confirmed_faults):
                count = file_state["total_counts"][fault_name]
                print(f"{YELLOW_BOLD}  - {fault_name} ({count}/{total_windows} windows){RESET}")
        else:
            print(
            f"{YELLOW_BOLD}[FINAL RESULT] No fault was detected in at least "
            f"{required_windows} windows (15% of the file).{RESET}"
            )

        print(YELLOW_BOLD + "=" * 60 + "\n" + RESET)

        del run_faults[file_name]

if __name__ == "__main__":
    client = mqtt.Client()

    client.on_connect = on_connect
    client.on_message = on_message

    print("[SYSTEM] Starting receiver...")

    try:
        client.connect(
            BROKER_HOST,
            BROKER_PORT,
            keepalive=60,
        )

        client.loop_forever()

    except KeyboardInterrupt:
        print("[SYSTEM] Receiver stopped.")

    except Exception as error:
        print(f"[ERROR] Receiver failed: {error}")

