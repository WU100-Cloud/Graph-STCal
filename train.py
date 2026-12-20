"""Train the GCN-GRU base model."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import GCNGRU
from preprocess import load_config


ROOT = Path(__file__).resolve().parent


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


def masked_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    return ((pred - target).abs() * mask).sum() / mask.sum().clamp_min(1.0)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, adj: torch.Tensor) -> float:
    model.eval()
    total = 0.0
    count = 0
    for x, y, mask in loader:
        pred = model(x, adj)
        total += ((pred - y).abs() * mask).sum().item()
        count += mask.sum().item()
    model.train()
    return total / count


def main():
    cfg = load_config()
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    set_seed(train_cfg["seed"])

    adj = torch.from_numpy(np.load(ROOT / data_cfg["adj_path"]))
    train = np.load(ROOT / data_cfg["train_path"])
    val = np.load(ROOT / data_cfg["val_path"])

    x_train = torch.from_numpy(train["x"])
    y_train = torch.from_numpy(train["y"])
    mask_train = torch.from_numpy(train["mask"])
    x_val = torch.from_numpy(val["x"])
    y_val = torch.from_numpy(val["y"])
    mask_val = torch.from_numpy(val["mask"])

    train_loader = DataLoader(
        TensorDataset(x_train, y_train, mask_train),
        batch_size=train_cfg["batch_size"],
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val, mask_val),
        batch_size=train_cfg["batch_size"],
        shuffle=False,
    )

    num_nodes = x_train.shape[1]
    model = GCNGRU(
        num_nodes=num_nodes,
        input_len=data_cfg["input_len"],
        output_len=data_cfg["output_len"],
        hidden_dim=model_cfg["hidden_dim"],
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    checkpoint_dir = ROOT / model_cfg["checkpoint_dir"]
    checkpoint_dir.mkdir(exist_ok=True)
    best_path = checkpoint_dir / "base.pt"
    best_val = float("inf")
    bad_epochs = 0

    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train()
        running = 0.0
        batches = 0
        for x, y, mask in train_loader:
            optimizer.zero_grad()
            pred = model(x, adj)
            loss = masked_mae(pred, y, mask)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.shape[0]
            batches += x.shape[0]

        train_loss = running / batches
        val_loss = evaluate(model, val_loader, adj)
        scheduler.step(val_loss)
        print(f"epoch {epoch:02d} train_mae={train_loss:.4f} val_mae={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            bad_epochs = 0
            torch.save(model.state_dict(), best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= train_cfg["patience"]:
                print("early stopping")
                break

    print(f"best val mae={best_val:.4f}, saved to {best_path}")


if __name__ == "__main__":
    main()
