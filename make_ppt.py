"""Generate a simple defense PPT for the Graph-STCal project."""

from pathlib import Path
import json

from pptx import Presentation
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent


def add_title_slide(prs, title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = title
    slide.placeholders[1].text = subtitle


def add_bullet_slide(prs, title, bullets):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    body = slide.placeholders[1].text_frame
    body.clear()
    for item in bullets:
        p = body.add_paragraph()
        p.text = item
        p.level = 0


def main():
    clean = json.loads((ROOT / "results_clean.json").read_text(encoding="utf-8"))
    drift = json.loads((ROOT / "results_drift.json").read_text(encoding="utf-8"))
    drift_only = drift["segments"]["drift_only"]
    boundary = drift["segments"]["boundary"]
    ablation = json.loads((ROOT / "results_ablation.json").read_text(encoding="utf-8"))

    def result_line(label, result):
        base = result["base"]["mae"]
        calibrated = result["graph_stcal"]["mae"]
        change = (base - calibrated) / base * 100
        return f"{label} MAE：{base:.4f} → {calibrated:.4f}；相对变化 {change:+.2f}%"

    prs = Presentation()

    add_title_slide(
        prs,
        "Graph-STCal：面向交通预测的轻量测试时频谱校准",
        "期末大作业 · 时空数据分析与挖掘",
    )

    add_bullet_slide(
        prs,
        "问题与任务",
        [
            "目标：预测未来 30 分钟 207 个道路传感器的车速",
            "输入：过去 12 步（1 小时），输出：未来 6 步（30 分钟）",
            "数据：METR-LA，207 个传感器，2012 年 3–6 月，5 分钟采样",
            "按时间先后划分训练/验证/测试集：70% / 10% / 20%",
            "难点：空间上相邻道路互相影响，时间上有早晚高峰等周期规律",
        ],
    )

    add_bullet_slide(
        prs,
        "方法总览",
        [
            "基础模型：GCN-GRU，GCN 负责空间邻居交流，GRU 负责时间记忆",
            "训练后冻结基础模型，测试阶段只更新很小的校准层",
            "校准层：rFFT 得到 4 个频点，分为直流和其余频点 2 组，修正幅度与相位并叠加偏置",
            "流式队列：预测先入队，等未来 6 步真实值出现后再更新",
        ],
    )

    add_bullet_slide(
        prs,
        "主要结果",
        [
            result_line("原始测试集", clean),
            result_line("漂移区间完整窗口", drift_only),
            result_line("漂移实验全测试段", drift),
            f"漂移边界窗口 {boundary['sample_count']} 个，单独列于报告；以上 MAE 只统计有效观测",
        ],
    )

    add_bullet_slide(
        prs,
        "消融实验",
        [
            f"完整模型：MAE {ablation['full']['mae']:.4f}",
            f"打开图平滑：MAE {ablation['with_graph']['mae']:.4f}",
            f"去掉幅度校准：MAE {ablation['no_amplitude']['mae']:.4f}",
            f"去掉逐传感器偏置：MAE {ablation['no_bias']['mae']:.4f}",
            f"去掉相位校准：MAE {ablation['no_phase']['mae']:.4f}",
        ],
    )

    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "结果图表"
    try:
        slide.shapes.add_picture(str(ROOT / "plots" / "mae_bar.png"), Inches(0.5), Inches(1.4), width=Inches(4.2))
        slide.shapes.add_picture(str(ROOT / "plots" / "pred_curve.png"), Inches(5.0), Inches(1.4), width=Inches(4.6))
    except FileNotFoundError:
        pass

    add_bullet_slide(
        prs,
        "预处理与结论",
        [
            "METR-LA 中零值按缺测处理；训练损失与评估指标排除缺测标签",
            "输入仅用历史观测前向填充；起始空缺使用训练集均值",
            "均值、标准差只用训练集有效观测拟合",
            "线上校准只在 6 步真值全部到达后更新",
            "结论以重新训练后的原始测试与漂移实验结果为准",
        ],
    )

    out = ROOT / "Graph-STCal_答辩.pptx"
    prs.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
