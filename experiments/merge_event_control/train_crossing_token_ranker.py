"""Train a residual CtRL-Sim proposal ranker from matched recorded transitions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def load(path, validation_site):
    records = {False: [], True: []}
    sources = set()
    for file in sorted((path / "training").glob("*.npz")):
        with np.load(file, allow_pickle=False) as data:
            source = data["source"].item()
            if source in sources:
                raise ValueError(f"Duplicate source recording {source}")
            sources.add(source)
            if not len(data["steps"]):
                continue
            feasible = data["feasible"]
            use = feasible.any(axis=1)
            if use.any():
                records[data["site"].item() == validation_site].append(
                    [data[key][use] for key in ("features", "cost", "feasible")])
    if not all(records.values()):
        raise ValueError("Both the development and held-out-city sets need usable transitions")
    return [(len(group), *(torch.from_numpy(np.concatenate(items)) for items in zip(*group, strict=True)))
            for group in records.values()]


def teacher(cost, feasible):
    return torch.softmax((-cost / 0.1).masked_fill(~feasible, -torch.inf), dim=-1)


def inspect(scores, cost, feasible):
    tokens = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :32]
    possible = feasible.gather(1, tokens)
    shortlist_cost = cost.gather(1, tokens).masked_fill(~possible, torch.inf).min(dim=1).values
    optimum = cost.masked_fill(~feasible, torch.inf).min(dim=1).values
    usable = possible.any(dim=1)
    return {"steps": len(cost), "feasible_shortlist_steps": int(usable.sum()),
            "full_optimum_in_shortlist": int((shortlist_cost == optimum).sum()),
            "mean_best_cost_gap_m": float((shortlist_cost[usable] - optimum[usable]).mean()) if usable.any() else None}


def train(path, validation_site):
    torch.manual_seed(28)
    torch.set_num_threads(2)
    (train_count, features, costs, feasible), (validation_count, val, val_cost, val_feasible) = load(path, validation_site)
    mean = features.mean(dim=(0, 1))
    scale = features.std(dim=(0, 1)).clamp_min(1e-4)
    x, x_val = [(source - mean) / scale for source in (features, val)]
    model = nn.Sequential(nn.Linear(features.shape[-1], 24), nn.Tanh(), nn.Linear(24, 1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    target, val_target = teacher(costs, feasible), teacher(val_cost, val_feasible)
    initial = features[..., 0]
    val_initial = val[..., 0]
    best_loss = float(F.cross_entropy(val_initial, val_target))
    initial_loss = best_loss
    best_epoch = 0
    best_weights = {key: value.clone() for key, value in model.state_dict().items()}
    for epoch in range(1, 61):
        for batch in torch.randperm(len(x)).split(24):
            optimizer.zero_grad()
            residual = model(x[batch]).squeeze(-1)
            loss = F.cross_entropy(initial[batch] + residual, target[batch]) + 0.01 * residual.square().mean()
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            loss = float(F.cross_entropy(val_initial + model(x_val).squeeze(-1), val_target))
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_weights = {key: value.clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_weights)
    with torch.inference_mode():
        corrected = val_initial + model(x_val).squeeze(-1)
    metrics = {"training_recordings": train_count, "validation_recordings": validation_count,
               "validation_site": validation_site, "selected_epoch": best_epoch,
               "initial_validation_loss": initial_loss, "selected_validation_loss": best_loss,
               "original": inspect(val_initial, val_cost, val_feasible),
               "residual": inspect(corrected, val_cost, val_feasible)}
    torch.save({"model": best_weights, "mean": mean, "scale": scale, "metrics": metrics}, path / "token_ranker.pt")
    (path / "token_ranker_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--validation-site", default="pittsburgh")
    args = parser.parse_args()
    train(args.data, args.validation_site)
