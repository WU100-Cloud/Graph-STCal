"""Write the report from the saved evaluation JSON files."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / f"results_{name}.json").read_text(encoding="utf-8"))


def row(label, result):
    base = result["base"]
    cal = result["graph_stcal"]
    gain = (base["mae"] - cal["mae"]) / base["mae"] * 100
    return f"| {label} | {base['mae']:.4f} | {cal['mae']:.4f} | {gain:+.2f}% |"


def main():
    clean, drift, ablation = (load(name) for name in ("clean", "drift", "ablation"))
    lines = [
        "# Graph-STCal 实验结果（因果预处理版）",
        "",
        "## 数据与方法",
        "",
        "- 数据：DCRNN 官方 METR-LA 原始文件，34,272 个时间点、207 个传感器，5 分钟采样。",
        "- 任务：过去 12 步预测未来 6 步；按时间顺序划分训练/验证/测试：70% / 10% / 20%。",
        "- 零值按缺测处理。历史输入仅使用前向填充，起始空缺使用训练集均值；均值和标准差只使用训练段有效观测。",
        "- 缺测目标不进入训练、在线校准或评估指标。MAPE 另限定真实车速大于 5 mph。",
        "- 基础模型 GCN-GRU，隐层 32；校准层使用频谱幅度与逐传感器偏置；在线队列延迟 6 步更新。",
        "- 6 步预测的 rFFT 产生 4 个频点；校准层配置 2 组：直流频点单独一组，其余 3 个频点一组。",
        "- 漂移实验在测试尾段约 20% 注入周期扰动。测试窗口按目标时间分为未漂移、跨边界、漂移区间完整窗口三段。在线校准器从测试开始持续更新，不在分段处重置。",
        "",
        "## 主要结果",
        "",
        "| 场景 | 基础模型 MAE (mph) | Graph-STCal MAE (mph) | 相对改善 |",
        "|---|---:|---:|---:|",
        row("原始测试集", clean),
        row("周期漂移，全测试段", drift),
        row("周期漂移，仅漂移区间完整窗口", drift["segments"]["drift_only"]),
        "",
        "## 漂移区间与边界窗口",
        "",
        f"扰动从原始时间索引 `{drift['shift_start_index']}` 开始。只有预测目标的全部 {6} 个时间点都位于扰动区间，才计入‘漂移区间完整窗口’；目标跨越起点的窗口单列为‘边界窗口’。",
        "",
        "| 窗口类别 | 窗口数 | 基础模型 MAE (mph) | Graph-STCal MAE (mph) | 相对改善 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in (("pre_drift", "未漂移窗口"), ("boundary", "边界窗口"), ("drift_only", "漂移区间完整窗口")):
        item = drift["segments"][key]
        base, cal = item["base"]["mae"], item["graph_stcal"]["mae"]
        lines.append(f"| {label} | {item['sample_count']:,} | {base:.4f} | {cal:.4f} | {(base-cal)/base*100:+.2f}% |")
    lines += [
        "",
        "| 场景 | 模型 | RMSE (mph) | MAPE | 有效标签数 |",
        "|---|---|---:|---:|---:|",
    ]
    for label, result in (("原始", clean), ("漂移", drift)):
        for model_name, key in (("基础模型", "base"), ("Graph-STCal", "graph_stcal")):
            x = result[key]
            lines.append(f"| {label} | {model_name} | {x['rmse']:.4f} | {x['mape']:.3f}% | {x['observed_count']:,} |")
    lines += [
        "",
        "## 消融实验（原始测试集）",
        "",
        "| 变体 | MAE (mph) |",
        "|---|---:|",
    ]
    labels = {"full": "完整模型", "with_graph": "打开图平滑", "no_phase": "去掉相位校准", "no_amplitude": "去掉幅度校准", "no_bias": "去掉逐传感器偏置"}
    lines += [f"| {labels[k]} | {v['mae']:.4f} |" for k, v in ablation.items()]
    lines += [
        "",
        "## 结果解释",
        "",
        "这次重新训练改变了缺测处理和指标口径，不能将本版数值直接与旧版结果作同条件对比。",
        "生成方法：`python preprocess.py`、`python train.py`、三种模式的 `python eval.py`、`python plot_results.py`。",
        "",
    ]
    (ROOT / "实验结果.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
