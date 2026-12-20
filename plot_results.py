"""Generate summary plots from saved result JSON files and prediction curves."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from calibrator import FreqCalibrator
from eval import evaluate_base, evaluate_online, load_config, load_model_and_adj


ROOT = Path(__file__).resolve().parent
PLOT_DIR = ROOT / "plots"


def make_bar_charts():
    PLOT_DIR.mkdir(exist_ok=True)

    clean = json.loads((ROOT / "results_clean.json").read_text())
    drift = json.loads((ROOT / "results_drift.json").read_text())
    ablation = json.loads((ROOT / "results_ablation.json").read_text())

    drift_only = drift["segments"]["drift_only"]
    labels = ["Original test", "Drift (full test)", "Drift-only windows"]
    base = [clean["base"]["mae"], drift["base"]["mae"], drift_only["base"]["mae"]]
    full = [clean["graph_stcal"]["mae"], drift["graph_stcal"]["mae"], drift_only["graph_stcal"]["mae"]]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - width / 2, base, width, label="Base GCN-GRU")
    ax.bar(x + width / 2, full, width, label="Graph-STCal")
    ax.set_ylabel("MAE (mph)")
    ax.set_title("MAE on observed targets")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "mae_bar.png", dpi=150)
    plt.close(fig)

    names = list(ablation.keys())
    maes = [ablation[n]["mae"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, maes)
    ax.set_ylabel("MAE (mph)")
    ax.set_title("Ablation on clean test")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "ablation_bar.png", dpi=150)
    plt.close(fig)


def make_curve():
    cfg = load_config()
    model, adj, means, stds, _ = load_model_and_adj(cfg)
    test = np.load(ROOT / cfg["data"]["test_path"])
    loader = DataLoader(
        TensorDataset(torch.from_numpy(test["x"]), torch.from_numpy(test["y"]), torch.from_numpy(test["mask"])),
        batch_size=1,
        shuffle=False,
    )

    base_pred, target, mask = evaluate_base(model, loader, adj)

    calibrator = FreqCalibrator(
        num_nodes=base_pred.shape[1],
        horizon=cfg["data"]["output_len"],
        adj=np.load(ROOT / cfg["data"]["adj_path"]),
        groups=cfg["calibration"]["groups"],
        graph_alpha=cfg["calibration"]["graph_alpha"],
        use_amplitude=cfg["calibration"]["use_amplitude"],
        use_phase=cfg["calibration"]["use_phase"],
        use_bias=cfg["calibration"]["use_bias"],
    )
    cal_pred, _, _ = evaluate_online(
        model, calibrator, loader, adj, lr=cfg["calibration"]["lr"]
    )

    sensor = 0
    horizon = 0
    start = 1000
    length = 300
    idx = np.arange(start, start + length)
    true_curve = denorm(target[idx, sensor, horizon], means[sensor], stds[sensor])
    true_curve = np.where(mask[idx, sensor, horizon].astype(bool), true_curve, np.nan)
    base_curve = denorm(base_pred[idx, sensor, horizon], means[sensor], stds[sensor])
    cal_curve = denorm(cal_pred[idx, sensor, horizon], means[sensor], stds[sensor])

    PLOT_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(idx, true_curve, label="True", linewidth=1.2)
    ax.plot(idx, base_curve, label="Base", alpha=0.75, linewidth=1)
    ax.plot(idx, cal_curve, label="Graph-STCal", alpha=0.85, linewidth=1)
    ax.set_xlabel("test sample index")
    ax.set_ylabel("speed (mph)")
    ax.set_title(f"Sensor {sensor}, horizon 1 (5 min)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "pred_curve.png", dpi=150)
    plt.close(fig)


def denorm(x, mean, std):
    return x * std + mean


if __name__ == "__main__":
    make_bar_charts()
    make_curve()
    print(f"saved plots to {PLOT_DIR}")
