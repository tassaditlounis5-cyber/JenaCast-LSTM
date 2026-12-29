"""Hourly observations and causal features for Jena."""
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
SHA = "63d757501e92284a7de7cdbef0337f03b24e13ead7ac2b5b8c86a18d8e38ba5b"
TEMP = "T (degC)"
WINDOW = 12


def hourly():
    path = Path("data/jena.zip")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected archive. Check data/jena.zip before continuing.")
    raw = pd.read_csv(path, index_col=0, parse_dates=[0], date_format="%d.%m.%Y %H:%M:%S")
    data = raw.loc[~raw.index.duplicated()].sort_index()
    return data.loc[data.index.minute == 0, [TEMP, "rh (%)", "p (mbar)", "wv (m/s)"]].replace(-9999, np.nan).asfreq("h").loc[:"2016"]


def features(frame):
    t = frame.index
    x = frame.copy()
    for name in [TEMP, "rh (%)", "p (mbar)"]:
        x["delta_" + name] = x[name].diff()
    for name, phase in [("day", t.hour / 24), ("year", (t.dayofyear - 1) / 365.25)]:
        x[name + "_sin"] = np.sin(2 * np.pi * phase)
        x[name + "_cos"] = np.cos(2 * np.pi * phase)
    return x


def samples(frame):
    x = features(frame)
    fit = x.loc[:"2014"]
    mean, std = fit.mean().to_numpy(), fit.std().to_numpy()
    z = ((x.to_numpy() - mean) / std).astype("float32")
    windows = np.lib.stride_tricks.sliding_window_view(z, WINDOW, axis=0)[:-1].transpose(0, 2, 1)
    y = frame[TEMP].to_numpy()[WINDOW:]
    valid = np.isfinite(windows).all(axis=(1, 2)) & np.isfinite(y)
    target = frame.index[WINDOW:][valid]
    last = frame[TEMP].to_numpy()[WINDOW - 1:-1][valid]
    return windows[valid], (y[valid] - last).astype("float32"), last, target, mean, std
