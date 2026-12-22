# Graph-STCal

面向交通预测的轻量测试时频谱校准。基础模型为 GCN-GRU，测试阶段使用频谱幅度校准与逐传感器偏置，在线修正预测误差。

## 环境

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 数据

从 [DCRNN 官方仓库](https://github.com/liyaguang/DCRNN) 提供的 [METR-LA 下载入口](https://drive.google.com/drive/folders/10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX) 获取 `metr-la.h5`，并从 [位置文件页面](https://github.com/liyaguang/DCRNN/blob/master/data/sensor_graph/graph_sensor_locations.csv) 获取 `graph_sensor_locations.csv`，分别放到 `data/` 下。Git 仓库不包含原始数据和可再生的预处理缓存。

预处理将零值视为缺测（与 DCRNN 官方评估口径一致），历史输入只做前向填充；训练集均值用于传感器起始缺测，且只在训练段拟合。缺测的预测目标在训练、在线更新和评估中均被掩码排除。旧版结果因预处理和指标口径不同，不可直接比较。

运行预处理：

```powershell
.\.venv\Scripts\python.exe preprocess.py
```

训练基础模型：

```powershell
.\.venv\Scripts\python.exe train.py
```

评估：

```powershell
.\.venv\Scripts\python.exe eval.py --mode clean
.\.venv\Scripts\python.exe eval.py --mode drift
.\.venv\Scripts\python.exe eval.py --mode ablation
.\.venv\Scripts\python.exe plot_results.py
.\.venv\Scripts\python.exe write_results.py
.\.venv\Scripts\python.exe make_ppt.py
```

## 输出

- `checkpoints/base.pt`：训练好的 GCN-GRU。
- `results_clean.json`、`results_drift.json`、`results_ablation.json`：指标结果。
- `plots/`：MAE 对比图、消融图、预测曲线。
- `实验结果.md`、`Graph-STCal_答辩.pptx`：由本次结果文件重新生成。
- `Graph-STCal项目报告_修订版.docx`、`Graph-STCal答辩_修订版.pptx`：组员提交的正式报告与答辩材料。

漂移实验的 `results_drift.json` 同时保存全测试段及 `segments` 下的未漂移窗口、跨注入边界窗口和漂移区间完整窗口指标。漂移区间指标只统计 6 个预测目标时间点全部位于扰动区间的窗口；在线校准器在整个测试流中连续更新。

## 说明

校准层使用 rFFT 将 6 步预测拆成 4 个频点。当前实验配置为 2 组：第 0 组是直流频点，第 1 组是其余 3 个频点。每组分别修正幅度与相位，再叠加逐传感器偏置。测试时使用容量为 6 的 FIFO 队列，等未来 6 步真实值全部出现后才更新校准参数，避免数据泄露。图平滑作为可选扩展保留，但当前实验结果中未带来提升，默认关闭。校准器也支持 1–4 组，并保证每个配置的组至少分配一个频点。
