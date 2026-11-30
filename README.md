# ⚙️ PHM 2009 Industrial Vibration Analysis & Fault Diagnosis Pipeline

A robust, modular condition monitoring pipeline built in Python for real-time vibration analysis and fault detection on the **PHM 2009 Data Challenge** dataset. This project implements core Digital Signal Processing (DSP) techniques, envelope spectrum analysis, sideband ratio metrics, and a distributed MQTT-based streaming architecture.

---

## 🚀 Key Features

- **Advanced DSP Engine (`VA.py`):** 
  - Shaft speed extraction via tachometer thresholding.
  - Envelope analysis (`rfft`) for bearing fault detection (**BPFO**, **BPFI**).
  - Sideband energy ratio calculation and harmonic analysis for gear faults.
- **Distributed Streaming (`sender.py` & `receiver.py`):** 
  - Simulates industrial IoT telemetry using MQTT protocol (QoS 1).
  - Multi-channel synchronized streaming for dual-channel vibration and tachometer data.
- **Baseline Comparison & Statistical Fault Inference:** 
  - Dynamic window-by-window comparison against baseline references (`Run_80.csv`).
  - Robust final evaluation logic based on fault persistence thresholds across data windows (minimum 15% persistence).
- **Terminal UI Styling:** 
  - Clean, color-coded ANSI outputs for immediate alert visualization.

---

## 📁 Project Architecture
```text
├── VA.py               # Core DSP algorithmic library & fault detection logic
├── sender.py           # MQTT telemetry publisher (reads CSVs, extracts windows, streams JSON)
├── receiver.py         # MQTT telemetry subscriber, multi-channel analyzer & final evaluator
└── fault_frequencies.py # Bearing and gear characteristic frequency calculator
```

## ⚙️ Configuration & Parameters
- **Window Size (WINDOW_SIZE): 4096 samples**
- **Step Size (STEP_SIZE): 2048 samples**
- **Sampling Frequency (FS): 200000/3 ≈ 66666.67Hz**
- **MQTT Topic: factory/phm2009/vibration (QoS 1)**
- **Baseline Reference: Run_80.csv**

## 🛠️ Tech Stack
- **Language: Python**
- **Libraries: NumPy, SciPy, Paho-MQTT, Pandas**
- **Protocol: MQTT (Lightweight IoT messaging)**
- **Dataset: PHM 2009 Gearbox Fault Dataset**

## 📌 Usage
- **1. Ensure an MQTT broker (e.g., Mosquitto) is running.**
- **2. Configure the dataset paths and broker addresses in sender.py and receiver.py.**
- **3. Start the receiver to listen for incoming telemetry:**
```text
 python receiver.py
```
- **4. Start the receiver to listen for incoming telemetry:**
```text
python sender.py
```

