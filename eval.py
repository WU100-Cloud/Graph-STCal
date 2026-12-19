"""Evaluate base model, graph-smoothed test-time calibration, drift, and ablations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from calibrator import FreqCalibrator
from model import GCNGRU
from preprocess import build_windows, load_config, make_origins
from streaming import OnlineEvaluator


ROOT = Path(__file__).resolve().parent


def denormalize(x: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    return x * stds[None, :, None] + means[None, :, None]


def compute_metrics(pred: np.ndarray, target: np.ndarray, means, stds, valid: np.ndarray) -> dict:
    pred_real = denormalize(pred, means, stds)
    target_real = denormalize(target, means, stds)
    error = pred_real - target_real
    abs_error = np.abs(error)

    mask = valid.astype(bool)
    metrics = {
        "mae": float(abs_error[mask].mean()),
        "rmse": float(np.sqrt((error[mask] ** 2).mean())),
        "observed_count": int(mask.sum()),
    }
    mask_mape = mask & (target_real > 5.0)
    metrics["mape"] = (
        float((abs_error[mask_mape] / target_real[mask_mape]).mean() * 100.0)
        if mask_mape.any() else 0.0
    )

    for h in range(target.shape[-1]):
        hmask = mask[:, :, h]
        metrics[f"mae_h{h + 1}"] = float(abs_error[:, :, h][hmask].mean())
        metrics[f"rmse_h{h + 1}"] = float(np.sqrt((error[:, :, h][hmask] ** 2).mean()))
    return metrics


def make_loader(x: np.ndarray, y: np.ndarray, mask: np.ndarray, batch_size: int = 1) -> DataLoader:
    return DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask)),
        batch_size=batch_size,
        shuffle=False,
    )


def load_model_and_adj(cfg: dict):
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    splits = np.load(ROOT / data_cfg["split_path"])
    num_nodes = int(np.load(ROOT / data_cfg["mean_path"]).shape[0])
    model = GCNGRU(
        num_nodes=num_nodes,
        input_len=data_cfg["input_len"],
        output_len=data_cfg["output_len"],
        hidden_dim=model_cfg["hidden_dim"],
    )
    model.load_state_dict(
        torch.load(ROOT / model_cfg["checkpoint_dir"] / "base.pt", map_location="cpu")
    )
    model.eval()
    adj = torch.from_numpy(np.load(ROOT / data_cfg["adj_path"]))
    means = np.load(ROOT / data_cfg["mean_path"])
    stds = np.load(ROOT / data_cfg["std_path"])
    return model, adj, means, stds, splits


def make_calibrator(cfg: dict, num_nodes: int, adj_np: np.ndarray, **overrides):
    cal_cfg = cfg["calibration"]
    kwargs = {
        "num_nodes": num_nodes,
        "horizon": cfg["data"]["output_len"],
        "adj": adj_np,
        "groups": cal_cfg["groups"],
        "graph_alpha": cal_cfg["graph_alpha"],
        "use_amplitude": cal_cfg["use_amplitude"],
        "use_phase": cal_cfg["use_phase"],
        "use_bias": cal_cfg["use_bias"],
    }
    kwargs.update(overrides)
    return FreqCalibrator(**kwargs)


def evaluate_base(model, loader, adj):
    preds, targets, masks = [], [], []
    with torch.no_grad():
        for x, y, mask in loader:
            preds.append(model(x, adj).numpy())
            targets.append(y.numpy())
            masks.append(mask.numpy())
    return np.concatenate(preds), np.concatenate(targets), np.concatenate(masks)


def evaluate_online(model, calibrator, loader, adj, lr: float = 1e-4):
    online = OnlineEvaluator(
        model,
        calibrator,
        adj,
        queue_len=loader.dataset.tensors[1].shape[-1],
        lr=lr,
    )
    preds, targets, masks = [], [], []
    for x, y, mask in loader:
        base, calibrated = online.predict(x)
        preds.append(calibrated.numpy())
        targets.append(y.numpy())
        masks.append(mask.numpy())
        online.update(x, base, y, mask)
    return np.concatenate(preds), np.concatenate(targets), np.concatenate(masks)


def load_drift_test(cfg: dict, model, adj, means, stds, splits):
    data_cfg = cfg["data"]
    drift_cfg = cfg["drift"]
    raw = np.load(ROOT / data_cfg["raw_path"])
    valid = np.load(ROOT / data_cfg["valid_path"]).astype(np.float32)
    total_steps = int(splits["total_steps"])
    val_end = int(splits["val_end"])

    _, _, test_origins = make_origins(
        total_steps, int(splits["train_end"]), val_end, cfg
    )
    test_len = len(test_origins)
    shift_start = val_end + int(test_len * (1.0 - drift_cfg["shift_ratio"]))

    t = np.arange(total_steps)
    factor = np.ones(total_steps, dtype=np.float32)
    shifted = t >= shift_start
    factor[shifted] = 1.0 + drift_cfg["amplitude"] * np.sin(
        2.0 * np.pi * t[shifted] / drift_cfg["period"]
    )
    drifted_raw = raw * factor[:, None]
    drifted_norm = (drifted_raw - means[None, :]) / stds[None, :]
    x_test, y_test = build_windows(
        drifted_norm, test_origins, data_cfg["input_len"], data_cfg["output_len"]
    )
    _, mask_test = build_windows(valid, test_origins, data_cfg["input_len"], data_cfg["output_len"])
    return make_loader(x_test, y_test, mask_test), test_origins, shift_start


def drift_window_masks(origins: np.ndarray, horizon: int, shift_start: int) -> dict:
    """Partition windows by whether their target timestamps cross the shift."""
    return {
        "pre_drift": origins + horizon - 1 < shift_start,
        "boundary": (origins < shift_start) & (origins + horizon - 1 >= shift_start),
        "drift_only": origins >= shift_start,
    }


def run_clean(cfg: dict):
    data_cfg = cfg["data"]
    model, adj, means, stds, _ = load_model_and_adj(cfg)
    test = np.load(ROOT / data_cfg["test_path"])
    loader = make_loader(test["x"], test["y"], test["mask"])

    base_pred, target, mask = evaluate_base(model, loader, adj)
    base_metrics = compute_metrics(base_pred, target, means, stds, mask)

    calibrator = make_calibrator(cfg, base_pred.shape[1], np.load(ROOT / data_cfg["adj_path"]))
    cal_pred, target, mask = evaluate_online(
        model, calibrator, loader, adj, lr=cfg["calibration"]["lr"]
    )
    cal_metrics = compute_metrics(cal_pred, target, means, stds, mask)

    print_results("clean", base_metrics, cal_metrics)
    return {"base": base_metrics, "graph_stcal": cal_metrics}


def run_drift(cfg: dict):
    data_cfg = cfg["data"]
    model, adj, means, stds, splits = load_model_and_adj(cfg)
    loader, origins, shift_start = load_drift_test(cfg, model, adj, means, stds, splits)

    base_pred, target, mask = evaluate_base(model, loader, adj)
    base_metrics = compute_metrics(base_pred, target, means, stds, mask)

    calibrator = make_calibrator(cfg, base_pred.shape[1], np.load(ROOT / data_cfg["adj_path"]))
    cal_pred, target, mask = evaluate_online(
        model, calibrator, loader, adj, lr=cfg["calibration"]["lr"]
    )
    cal_metrics = compute_metrics(cal_pred, target, means, stds, mask)

    partitions = drift_window_masks(origins, data_cfg["output_len"], shift_start)
    segmented = {}
    for name, selected in partitions.items():
        segmented[name] = {
            "sample_count": int(selected.sum()),
            "base": compute_metrics(base_pred[selected], target[selected], means, stds, mask[selected]),
            "graph_stcal": compute_metrics(cal_pred[selected], target[selected], means, stds, mask[selected]),
        }

    print_results("drift", base_metrics, cal_metrics)
    print_results("drift-only windows", segmented["drift_only"]["base"], segmented["drift_only"]["graph_stcal"])
    return {
        "base": base_metrics,
        "graph_stcal": cal_metrics,
        "shift_start_index": int(shift_start),
        "segments": segmented,
    }


def run_ablation(cfg: dict):
    data_cfg = cfg["data"]
    model, adj, means, stds, _ = load_model_and_adj(cfg)
    test = np.load(ROOT / data_cfg["test_path"])
    loader = make_loader(test["x"], test["y"], test["mask"])
    adj_np = np.load(ROOT / data_cfg["adj_path"])
    num_nodes = test["x"].shape[1]

    variants = {
        "full": {},
        "with_graph": {"graph_alpha": 0.3},
        "no_phase": {"use_phase": False},
        "no_amplitude": {"use_amplitude": False},
        "no_bias": {"use_bias": False},
    }
    results = {}
    for name, overrides in variants.items():
        calibrator = make_calibrator(cfg, num_nodes, adj_np, **overrides)
        pred, target, mask = evaluate_online(
            model, calibrator, loader, adj, lr=cfg["calibration"]["lr"]
        )
        results[name] = compute_metrics(pred, target, means, stds, mask)

    print("\nAblation MAE (clean test):")
    for name, metrics in results.items():
        print(f"  {name:12s} {metrics['mae']:.4f}")
    return results


def print_results(title: str, base: dict, calib: dict):
    print(f"\n{title} results:")
    print(
        f"  base       MAE={base['mae']:.4f} RMSE={base['rmse']:.4f} MAPE={base['mape']:.3f}%"
    )
    print(
        f"  graph_stcal MAE={calib['mae']:.4f} RMSE={calib['rmse']:.4f} MAPE={calib['mape']:.3f}%"
    )
    gain = (base["mae"] - calib["mae"]) / base["mae"] * 100.0
    print(f"  MAE relative gain: {gain:.2f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["clean", "drift", "ablation"], required=True)
    args = parser.parse_args()

    cfg = load_config()
    if args.mode == "clean":
        results = run_clean(cfg)
    elif args.mode == "drift":
        results = run_drift(cfg)
    else:
        results = run_ablation(cfg)

    out_path = ROOT / f"results_{args.mode}.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
