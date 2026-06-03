"""结果可视化：预测值 vs 真实值散点图.

绘制 top-1 特征的预测值 q_pred vs 真实值 q_real 的散点图，
包含 1:1 参考线和标注 R² 与公式的文本框。
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from pipeline.result_sorting import FeatureInfo


def plot_result(
    results: list[FeatureInfo],
    focus: pd.DataFrame,
    data_sis: pd.DataFrame | None,
    output_dir: str,
):
    """绘制最佳特征的预测值 vs 真实值散点图.

    Args:
        results: 排序后的特征结果列表（取 results[0] 绘图）.
        focus: 目标变量 DataFrame.
        data_sis: SIS 筛选后的特征数据（需包含 best.expression 列）.
        output_dir: 输出目录（图片保存为 fit.png）.
    """
    best = results[0]
    c1, *rest = best.coefficients
    b = rest[0] if rest else 0.0

    y_true = focus.to_numpy().flatten()

    if data_sis is not None and best.expression in data_sis.columns:
        feat_vals = data_sis[best.expression].to_numpy()
        y_pred = c1 * feat_vals + b
    else:
        print("  [plot] 警告：未找到特征数据，已跳过绘图（避免误导为完美拟合）")
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_facecolor("white")

    ax.scatter(y_pred, y_true, c="#2563eb", s=20, alpha=0.6, edgecolors="none")

    # 1:1 参考线
    lims = [
        min(y_pred.min(), y_true.min()) - 0.5,
        max(y_pred.max(), y_true.max()) + 0.5,
    ]
    ax.plot(lims, lims, "--", color="gray", linewidth=1.5, label="1:1")

    # 文本框：显示 R² + 公式（化简表达式，便于阅读）
    formula = best.get_formula()
    ax.text(
        0.05,
        0.95,
        f"R² = {best.r2:.4f}\n{formula}",
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="wheat", alpha=0.8),
    )

    ax.set_xlabel("Predicted $q$", fontsize=14)
    ax.set_ylabel("True $q$", fontsize=14)
    ax.set_title("Symbolic Regression — Predicted vs True", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    path = os.path.join(output_dir, "fit.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"图像已保存: {path}")
