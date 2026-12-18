"""Generate a simple defense PPT for the Graph-STCal project."""

from pathlib import Path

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
            "难点：空间上相邻道路互相影响，时间上有早晚高峰等周期规律",
        ],
    )

    add_bullet_slide(
        prs,
        "方法总览",
        [
            "基础模型：GCN-GRU，GCN 负责空间邻居交流，GRU 负责时间记忆",
            "训练后冻结基础模型，测试阶段只更新很小的校准层",
            "校准层：rFFT 拆解预测，分组修正幅度，并叠加逐传感器偏置",
            "流式队列：预测先入队，等未来 6 步真实值出现后再更新，防止数据泄露",
        ],
    )

    add_bullet_slide(
        prs,
        "主要结果",
        [
            "干净测试集：MAE 6.7389 → 6.5930，相对提升 2.17%",
            "周期漂移测试集：MAE 6.9971 → 6.8575，相对提升 1.99%",
            "RMSE、MAPE 同步下降，说明误差整体减小",
            "校准层参数量极小，适合 CPU 和在线更新",
        ],
    )

    add_bullet_slide(
        prs,
        "消融实验",
        [
            "完整模型：6.5930",
            "打开图平滑：6.6189，未带来提升，默认关闭",
            "去掉幅度校准：6.6675，明显变差",
            "去掉逐传感器偏置：6.6722，明显变差",
            "去掉相位校准：6.5930，当前短窗口下影响很小",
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
        "分工与结论",
        [
            "A：数据清洗、邻接矩阵与窗口生成",
            "B：GCN-GRU 基础模型与训练",
            "C：频谱校准、偏置与流式队列",
            "D：评估、消融、图表与报告",
            "结论：轻量测试时校准能在不重训大模型的前提下稳定降低预测误差",
        ],
    )

    out = ROOT / "Graph-STCal_答辩.pptx"
    prs.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
