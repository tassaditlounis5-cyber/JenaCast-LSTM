"""Predict one hour beyond the end of a 13-row CSV."""
import sys

import pandas as pd
import torch

from climate import WINDOW, features
from train import Forecast, OUT


def predict(frame):
    if len(frame) != WINDOW + 1 or not frame.index.to_series().diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Expected 13 consecutive hourly observations.")
    frame = frame[["T (degC)", "rh (%)", "p (mbar)", "wv (m/s)"]]
    if frame.isna().any().any() or (frame == -9999).any().any():
        raise ValueError("Missing weather data.")
    saved = torch.load(OUT / "model.pt", map_location="cpu", weights_only=True)
    model = Forecast()
    model.load_state_dict(saved["weights"])
    model.eval()
    x = (features(frame).iloc[1:].to_numpy() - saved["mean"]) / saved["std"]
    with torch.no_grad():
        return frame.iloc[-1, 0] + model(torch.tensor(x[None], dtype=torch.float32)).item()


if __name__ == "__main__":
    inputs = pd.read_csv(sys.argv[1] if len(sys.argv)>1 else "example.csv", index_col=0, parse_dates=[0])
    print(f"{inputs.index[-1] + pd.Timedelta(hours=1)}  {predict(inputs):.2f} °C")
