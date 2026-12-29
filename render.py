"""Rebuild the offline dashboard and training figure."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

folder = Path("results")
df = pd.read_csv(folder / "predictions.csv", parse_dates=["time"])
page = Path("template.html").read_text(encoding="utf8")
Path("index.html").write_text(page.replace("DATA_HERE", df.to_json(orient="values")), encoding="utf8")

daily = pd.read_csv(folder / "daily.csv", index_col=0, parse_dates=[0])
history = pd.read_csv(folder / "history.csv")
fig, axes = plt.subplots(2, 1, figsize=(11, 6), layout="constrained")
navy, teal = "#112e44", "#008975"
axes[0].plot(daily.index, daily.iloc[:, 0], color=teal, lw=0.7)
axes[0].axvspan(pd.Timestamp("2015-01-01"), pd.Timestamp("2016-01-01"), color="#f5bb66", alpha=.2)
axes[0].axvspan(pd.Timestamp("2016-01-01"), daily.index[-1], color=navy, alpha=.1)
axes[0].set_title("Température moyenne quotidienne à Jena (°C)   /   Validation en jaune, test en gris", loc="left")
for col, label, color in [("train_mae", "Entraînement", navy), ("val_mae", "Validation", teal)]:
    axes[1].plot(history.epoch, history[col], color=color, label=label, marker=".")
axes[1].axvline(history.epoch[history.val_mae.idxmin()], color="#d87939", ls="--", label="Modèle retenu")
axes[1].legend(frameon=False, ncol=3)
axes[1].set_title("Erreur absolue moyenne (°C) par époque", loc="left")
axes[1].set_xticks(history.epoch)
for ax in axes:
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    ax.margins(x=.01)
fig.savefig(folder / "training.png", dpi=140)
