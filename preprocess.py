"""Load METR-LA, build the sensor graph, and create train/val/test windows."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import h5py


ROOT = Path(__file__).resolve().parent


def load_config(path: Path = ROOT / "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_clean_data(cfg: dict):
    """Return raw data, adjacency, train statistics, and split boundaries."""
    data_cfg = cfg["data"]
    h5_path = ROOT / data_cfg["h5_path"]
    loc_path = ROOT / data_cfg["locations_path"]

    with h5py.File(h5_path, "r") as f:
        group = f["df"]
        values = group["block0_values"][:].astype(np.float32)
        h5_ids = [int(x.decode()) for x in group["block0_items"][:]]

    loc = pd.read_csv(loc_path)
    id_col = next(c for c in loc.columns if "sensor" in c.lower())
    loc = loc.sort_values(id_col).reset_index(drop=True)
    column_indices = [h5_ids.index(int(sid)) for sid in loc[id_col]]
    values = np.array(values[:, column_indices], dtype=np.float32, copy=True)

    values = pd.DataFrame(values).interpolate(
        method="linear", limit_direction="both", axis=0
    ).to_numpy(dtype=np.float32, copy=True)

    total_steps = len(values)
    train_end = int(total_steps * data_cfg["train_ratio"])
    val_end = int(total_steps * (data_cfg["train_ratio"] + data_cfg["val_ratio"]))

    train_mean = np.nanmean(values[:train_end], axis=0)
    train_std = np.nanstd(values[:train_end], axis=0) + 1e-6
    residual_nan = np.isnan(values)
    values[residual_nan] = np.take(train_mean, np.where(residual_nan)[1])

    subset_nodes = int(data_cfg.get("subset_nodes", 0) or 0)
    selected = np.arange(values.shape[1])
    if subset_nodes and subset_nodes < values.shape[1]:
        selected = np.argsort(train_std)[::-1][:subset_nodes]
        values = values[:, selected]
        train_mean = train_mean[selected]
        train_std = train_std[selected]

    adj = build_adjacency(loc_path, sigma_scale=0.1, threshold=0.1)
    if len(selected) < adj.shape[0]:
        adj = adj[selected][:, selected]

    return (
        values,
        adj,
        train_mean.astype(np.float32),
        train_std.astype(np.float32),
        total_steps,
        train_end,
        val_end,
    )


def haversine(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat = np.radians(lat.astype(np.float64))
    lon = np.radians(lon.astype(np.float64))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_adjacency(
    locations_path: Path, sigma_scale: float = 0.1, threshold: float = 0.1
) -> np.ndarray:
    loc = pd.read_csv(locations_path)
    id_col = next(c for c in loc.columns if "sensor" in c.lower())
    lat_col = next(c for c in loc.columns if "lat" in c.lower())
    lon_col = next(c for c in loc.columns if "lon" in c.lower())
    loc = loc.sort_values(id_col).reset_index(drop=True)

    dist = haversine(loc[lat_col].to_numpy(), loc[lon_col].to_numpy())
    sigma = sigma_scale * float(np.std(dist[dist > 0]))
    weights = np.exp(-(dist**2) / (2.0 * sigma**2))
    weights[weights < threshold] = 0.0
    np.fill_diagonal(weights, 1.0)

    degree = weights.sum(axis=1)
    degree_inv_sqrt = np.where(degree > 0, 1.0 / np.sqrt(degree), 0.0)
    normalized = degree_inv_sqrt[:, None] * weights * degree_inv_sqrt[None, :]
    return normalized.astype(np.float32)


def build_windows(
    data: np.ndarray, origins: np.ndarray, input_len: int, output_len: int
):
    """Build (samples, nodes, steps) windows from a [time, nodes] array."""
    x = np.zeros((len(origins), data.shape[1], input_len), dtype=np.float32)
    y = np.zeros((len(origins), data.shape[1], output_len), dtype=np.float32)
    for i, origin in enumerate(origins):
        x[i] = data[origin - input_len : origin].T
        y[i] = data[origin : origin + output_len].T
    return x, y


def make_origins(total_steps: int, train_end: int, val_end: int, cfg: dict):
    input_len = cfg["data"]["input_len"]
    output_len = cfg["data"]["output_len"]
    train = np.arange(input_len, train_end - output_len + 1)
    val = np.arange(train_end, val_end - output_len + 1)
    test = np.arange(val_end, total_steps - output_len + 1)
    return train, val, test


def main():
    cfg = load_config()
    values, adj, train_mean, train_std, total_steps, train_end, val_end = (
        load_clean_data(cfg)
    )

    data_cfg = cfg["data"]
    input_len = data_cfg["input_len"]
    output_len = data_cfg["output_len"]

    normalized = (values - train_mean[None, :]) / train_std[None, :]
    train_origins, val_origins, test_origins = make_origins(
        total_steps, train_end, val_end, cfg
    )

    x_train, y_train = build_windows(normalized, train_origins, input_len, output_len)
    x_val, y_val = build_windows(normalized, val_origins, input_len, output_len)
    x_test, y_test = build_windows(normalized, test_origins, input_len, output_len)

    np.save(ROOT / data_cfg["raw_path"], values)
    np.save(ROOT / data_cfg["adj_path"], adj)
    np.save(ROOT / data_cfg["mean_path"], train_mean)
    np.save(ROOT / data_cfg["std_path"], train_std)
    np.savez(
        ROOT / data_cfg["split_path"],
        total_steps=total_steps,
        train_end=train_end,
        val_end=val_end,
    )
    np.savez(ROOT / data_cfg["train_path"], x=x_train, y=y_train)
    np.savez(ROOT / data_cfg["val_path"], x=x_val, y=y_val)
    np.savez(ROOT / data_cfg["test_path"], x=x_test, y=y_test)

    print(
        f"T={total_steps}, N={values.shape[1]}, "
        f"train={x_train.shape[0]}, val={x_val.shape[0]}, test={x_test.shape[0]}"
    )
    print(f"saved adjacency {adj.shape}, mean {train_mean.shape}, std {train_std.shape}")


if __name__ == "__main__":
    main()
