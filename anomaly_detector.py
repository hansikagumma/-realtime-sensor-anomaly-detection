import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

class RealTimeSensorFilter:
    def __init__(self, contamination=0.1, min_val=-50.0, max_val=150.0, window_size=3):
        self.contamination = contamination
        self.min_val = min_val
        self.max_val = max_val
        self.window_size = window_size
        self.model = IsolationForest(contamination=self.contamination, random_state=42)

    def validate_and_clamp(self, series: pd.Series) -> pd.Series:
        """Apply boundary checks to prevent overflow from corrupted sensor inputs."""
        if series.empty:
            raise ValueError("Input telemetry stream is empty.")
        return series.clip(lower=self.min_val, upper=self.max_val)

    def reconstruct_and_smooth(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reconstruct dropped packets via linear interpolation and apply moving average."""
        df_clean = df.copy()
        for col in ["temperature", "vibration", "voltage"]:
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
            df_clean[col] = df_clean[col].interpolate(method="linear").bfill().ffill()
            df_clean[col] = self.validate_and_clamp(df_clean[col])
            df_clean[f"{col}_smoothed"] = (
                df_clean[col].rolling(window=self.window_size, min_periods=1).mean()
            )
        return df_clean

    def detect_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run Isolation Forest on preprocessed telemetry features."""
        processed = self.reconstruct_and_smooth(df)
        features = processed[["temperature_smoothed", "vibration_smoothed", "voltage_smoothed"]]
        processed["anomaly_flag"] = self.model.fit_predict(features)
        # Map -1 (anomaly) to True, 1 (normal) to False
        processed["is_anomaly"] = processed["anomaly_flag"] == -1
        return processed

if __name__ == "__main__":
    try:
        raw_stream = pd.read_csv("sample_telemetry.csv")
        pipeline = RealTimeSensorFilter(contamination=0.15)
        results = pipeline.detect_anomalies(raw_stream)
        print("Processed Telemetry Summary:")
        print(results[["timestamp", "temperature", "vibration", "voltage", "is_anomaly"]])
    except Exception as exc:
        print(f"[ERROR] Telemetry pipeline halted safely: {exc}")
