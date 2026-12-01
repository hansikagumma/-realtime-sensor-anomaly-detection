# -realtime-sensor-anomaly-detection
Real-time telemetry stream parsing and anomaly detection using Isolation Forest in Python.
# Real-Time Data-Stream Parsing & Sensor Anomaly Detection

A Python-based telemetry ingestion and anomaly detection pipeline built to filter noisy sensor streams and detect faults in real time.

## Architecture & Design Choices
* **Algorithm Choice (Isolation Forest):** Selected Isolation Forest over standard clustering methods due to its linear time complexity and low memory overhead, making it suitable for real-time edge/stream processing.
* **Data Integrity & Resilience:** Implemented missing-value reconstruction and signal smoothing to handle packet drops without stalling the pipeline.
* **Fault Tolerance:** Added strict boundary checks and exception handling to prevent buffer/data overflow from corrupted sensor inputs.

## Tech Stack
* **Language:** Python 3
* **Libraries:** Scikit-learn, NumPy, Pandas
* **Environment:** Jupyter Notebook

## How to Run
1. Clone the repository:
   `git clone https://github.com`
2. Install dependencies:
   `pip install scikit-learn pandas numpy`
3. Run the notebook or script to process sample telemetry data.
