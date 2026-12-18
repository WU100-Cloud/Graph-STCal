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

将 `metr-la.h5` 放到 `data/`，并准备 `data/graph_sensor_locations.csv`。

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
```

## 输出

- `checkpoints/base.pt`：训练好的 GCN-GRU。
- `results_clean.json`、`results_drift.json`、`results_ablation.json`：指标结果。
- `plots/`：MAE 对比图、消融图、预测曲线。

## 说明

校准层使用 rFFT 将 6 步预测拆成频率分量，对幅度做分组修正，并叠加一个逐传感器偏置。测试时使用容量为 6 的 FIFO 队列，等未来 6 步真实值全部出现后才更新校准参数，避免数据泄露。图平滑作为可选扩展保留，但当前实验结果中未带来提升，默认关闭。
