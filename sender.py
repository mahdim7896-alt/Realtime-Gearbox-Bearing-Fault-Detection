import os
import time
import json
from pathlib import Path
import pandas as pd
import numpy as np
import paho.mqtt.client as mqtt

from VA import (
    DATA_DIR,
    FS,
    WINDOW_SIZE,
    STEP_SIZE,
    load_run_csv_gear,
    load_run_csv_bearing,
    compute_input_shaft_frequency
)

# ---------------- Configuration ----------------
BROKER_HOST = "localhost"
BROKER_PORT = 1883
TOPIC = "factory/phm2009/vibration"
STREAM_INTERVAL_SEC = STEP_SIZE / FS


def baseline_first_sort(file_path):
    """Prioritize healthy baseline file (Run_80.csv) in the replay queue."""
    name = Path(file_path).name.lower()
    if "run_80" in name:
        return 0
    return 1


def main():
    csv_files = sorted(
        DATA_DIR.glob("*.csv"),
        key=baseline_first_sort,
    )

    if not csv_files:
        print(f"[ERROR] No CSV files found in {DATA_DIR}")
        return

    client = mqtt.Client()

    try:
        client.connect(
            BROKER_HOST,
            BROKER_PORT,
            keepalive=60,
        )
        client.loop_start()

    except Exception as error:
        print(f"[MQTT ERROR] Could not connect: {error}")
        return

    print(
        f"[MQTT] Connected to "
        f"{BROKER_HOST}:{BROKER_PORT}"
    )

    print(
        f"[INIT] Found {len(csv_files)} CSV files."
    )

    

    try:
        for file_path in csv_files:
            print(
                f"\n[LOADING] {file_path.name}"
            )
            gear_windows = load_run_csv_gear(file_path, window_size=WINDOW_SIZE)
            bearing_windows = load_run_csv_bearing(file_path,fs=FS, window_size=WINDOW_SIZE )
            number_of_windows = min(
                    len(gear_windows["channel_0"]),
                    len(bearing_windows["channel_0"])
                    )
            # فرکانس شفت برای این فایل فقط یک‌بار حساب می‌شود
            shaft_freq = compute_input_shaft_frequency(file_path)

            for window_index in range(number_of_windows):
    # استخراج پنجره‌های چرخ‌دنده
                gear_ch0_window = gear_windows["channel_0"][window_index]
                gear_ch1_window = gear_windows["channel_1"][window_index]

    # استخراج پنجره‌های بلبرینگ
                bearing_ch0_window = bearing_windows["channel_0"][window_index]
                bearing_ch1_window = bearing_windows["channel_1"][window_index]

                
                payload = {
                "file_name": file_path.name,
                "window_index": window_index,
                "total_windows": number_of_windows,
                "fs": FS,
                "window_size": WINDOW_SIZE,
                "step_size": STEP_SIZE,
                "shaft_frequency": shaft_freq,
                "gear": {
                "channel_0": gear_ch0_window.tolist(),
                "channel_1": gear_ch1_window.tolist(),
                    },
                "bearing": {
                    "channel_0": bearing_ch0_window.tolist(),
                    "channel_1": bearing_ch1_window.tolist(),
                    },
                }

                message = json.dumps(payload)

                result = client.publish(
                    TOPIC,
                    message,
                    qos=1,
                )

                result.wait_for_publish()

                if result.rc != mqtt.MQTT_ERR_SUCCESS:
                    print(
                        f"[MQTT ERROR] Publish failed | "
                        f"File: {file_path.name} | "
                        f"Window: {window_index}"
                    )
                    continue

                print(
                    f"[SENT] File: {file_path.name} | "
                    f"Window: {window_index + 1}/"
                    f"{number_of_windows}"
                )

                time.sleep(STREAM_INTERVAL_SEC)

            print(
                f"[DONE] {file_path.name}"
            )

    except KeyboardInterrupt:
        print("\n[SYSTEM] Sender stopped by user.")

    finally:
        client.loop_stop()
        client.disconnect()
        print("[MQTT] Disconnected from broker.")


if __name__ == "__main__":
    main()