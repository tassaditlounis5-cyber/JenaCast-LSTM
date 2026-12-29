"""Train on 2009–14, choose by 2015 MAE and evaluate once on 2016."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from climate import hourly, samples

OUT = Path("results")


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(11, 32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        sequence, _ = self.encoder(x)
        return self.head(sequence[:, -1]).squeeze(-1)


def metrics(error):
    return dict(mae=float(abs(error).mean()), rmse=float(np.sqrt((error**2).mean())),
                bias=float(error.mean()))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    OUT.mkdir(exist_ok=True)
    frame = hourly()
    frame.iloc[:, 0].resample("D").mean().to_csv(OUT / "daily.csv")
    x, delta, last, dates, mean, std = samples(frame)
    a, b = dates.searchsorted(["2015-01-01", "2016-01-01"])
    print(a, b-a, len(x)-b)
    x, y = torch.from_numpy(x), torch.from_numpy(delta)
    model = Forecast()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss = nn.SmoothL1Loss(beta=0.5)
    history = []
    best = float("inf")
    for epoch in range(1, 31):
        model.train()
        for indices in torch.randperm(int(a)).split(256):
            optimizer.zero_grad()
            loss(model(x[indices]), y[indices]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            error = (torch.cat([model(batch) for batch in x[:b].split(1024)]) - y[:b]).abs()
        score = error[a:].mean().item()
        history.append([epoch, error[:a].mean().item(), score])
        print(history[-1])
        if score < best:
            best, selected, state = score, epoch, deepcopy(model.state_dict())
        if epoch - selected >= 5:
            break
    pd.DataFrame(history, columns=["epoch", "train_mae", "val_mae"]).to_csv(OUT / "history.csv", index=False)
    model.load_state_dict(state)
    torch.save(dict(weights=state, mean=mean.tolist(), std=std.tolist()), OUT / "model.pt")
    with torch.no_grad():
        forecast = last[b:] + model(x[b:]).numpy()
    actual = frame.loc[dates[b:]].iloc[:, 0].to_numpy()
    df = pd.DataFrame(dict(time=dates[b:], actual=actual, lstm=forecast, persistence=last[b:]))
    df.to_csv(OUT / "predictions.csv", index=False, float_format="%.7f")
    report = dict(counts=list(map(int, [a, b-a, len(df)])), selected_epoch=selected,
                  validation_mae=best, lstm=metrics(forecast-actual),
                  persistence=metrics(last[b:]-actual))
    print(report)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
