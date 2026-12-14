# EdgeOrCloud? — Energy & Latency Analysis of On-Device Human Activity Recognition

* **Student Name:** Nejiya K S
* **Register Number:** 2548535
* **Programme:** MSc Artificial Intelligence & Machine Learning (3MSAIM), CHRIST (Deemed to be University), Bengaluru
* **Course:** TinyML (`MAI524B-5`) — End Trimester Assessment (TinyThink Sprint, Dec 2026)
* **Allotted Project:** #1 — *EdgeOrCloud? Does streaming every reading to the cloud waste energy?*
* **SDG Addressed:** SDG 7 — Affordable and Clean Energy

---

## 1. Project Overview
Continuous 50 Hz streaming of raw inertial measurement unit (IMU) readings to the cloud drains mobile and wearable device batteries due to sustained Wi-Fi / 4G cellular radio transmission. This project designs, quantizes, and benchmarks an on-device TinyML pipeline (`EdgeHAR_TinyMLP`) against a cloud-offload baseline across latency, bandwidth, and energy consumption.

> **Deployment Declaration:** Physical ESP32-WROOM-32 hardware was unavailable during this evaluation window; embedded deployment is verified via an approved TensorFlow Lite Int8 runtime simulation with tensor arena diagnostics and real smartphone sensor recordings via Phyphox.

---

## 2. Repository Contents

| File | Description |
| :--- | :--- |
| `EdgeOrCloud_TinyML_MAI524B5_2548535.ipynb` | Complete Google Colab notebook covering CO1–CO5 (data split, feature extraction, training, TFLite quantization, confusion matrix, Phyphox validation, and SDG 7 energy benchmark). |
| `edge_har_int8.tflite` | Deployed Full Int8 quantized TensorFlow Lite binary (**5.23 KB**). |
| `edge_har_float32.tflite` | Baseline Float32 TensorFlow Lite binary (**7.11 KB**). |
| `EdgeOrCloud_ TinyML Energy & Latency Study.pdf` | 5-slide assessment presentation aligned to Course Outcomes CO1–CO5. |
| `co3_confusion_matrix.png` | Confusion matrix evaluated on the held-out UCI HAR test subjects. |
| `sdg7_edge_vs_cloud_benchmark.png` | Three-panel comparison chart (Latency, Hourly Bandwidth, Hourly Energy). |
| `*.csv` | Custom accelerometer recordings captured via Phyphox (`WALKING`, `SITTING`, `STANDING`). |

---

## 3. Pipeline & Model Summary (CO1–CO3)
* **Dataset:** [UCI Human Activity Recognition (HAR)](https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones) (6 activities, 128-sample windows @ 50 Hz = 2.56 s) + custom smartphone recordings via **Phyphox** (*Acceleration with g*).
* **Leak-Free Split:** Subject-wise partition holding out 4 training subjects strictly for validation and using the official UCI HAR test subjects for final evaluation.
* **Feature Engineering:** 18 rotation-resilient time-domain IMU features per window (per-axis mean, std, min, max, signal energy, plus acceleration magnitude mean, std, and jerk std).
* **Architecture (`EdgeHAR_TinyMLP`):** `Dense(32, ReLU) -> Dropout(0.15) -> Dense(16, ReLU) -> Dense(6, Softmax)` — **1,238 parameters** (4.84 KB).
* **Hard-Case Handling:** Confidence gate ($\tau = 0.65$) flags ambiguous or shaky windows as `UNCERTAIN / TRANSITION` to prevent false alerts.

---

## 4. Key Results (CO2, CO4 & SDG 7)

### TFLite Quantisation Benchmark
| Model Variant | Size (KB) | Size Reduction | Test Accuracy | Avg Latency / Window |
| :--- | :---: | :---: | :---: | :---: |
| TFLite Float32 (Baseline) | 7.11 KB | 0.0% | 82.29% | 0.0080 ms |
| **TFLite Full Int8 (Deployed)** | **5.23 KB** | **-26.4%** | **82.35%** | **0.0135 ms** |

### Edge vs. Cloud Resource Benchmark (100 Windows Extrapolated to 1 Hour)
| Metric | Edge (On-Device Int8) | Cloud (50 Hz JSON Stream) | Improvement |
| :--- | :---: | :---: | :---: |
| End-to-End Latency | **1.04 ms** | 180.85 ms | **173× faster** |
| Data Transmitted / Hour | **0.0012 MB** (event-only) | 4.64 MB | **>99.9% reduction** |
| Device Energy / Hour (Wi-Fi) | **0.35 J** | 7.13 J | **95.1% saved** |
| Device Energy / Hour (4G LTE) | **0.35 J** | 30.88 J | **98.9% saved** |

* **Embedded Memory Footprint:** Input tensor `[1, 18]` (`int8`), output tensor `[1, 6]` (`int8`), estimated tensor arena **1,478 bytes (~1.44 KB SRAM)**.

---

## 5. Acknowledgements
* **Public Dataset:** Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. ESANN.
* **Sensor Acquisition Tool:** RWTH Aachen University — **Phyphox** mobile sensor application.