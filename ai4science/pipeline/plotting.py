"""绘制拟合效果图 (q_pred vs q_real)."""

import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from core.feature_information import FeatureInformation

logger = logging.getLogger("sisso")


def plot_result(feature: FeatureInformation, target: pd.DataFrame, path: str):
    x = feature.get_full_data().to_numpy().flatten()
    y = target.to_numpy().flatten()

    if len(x) == 0 or len(y) == 0:
        logger.warning("绘图跳过：空数据")
        return

    threecolors = (
        np.array(
            [
                [57, 156, 102],
                [0, 128, 102],
                [77, 133, 189],
                [247, 144, 61],
                [89, 169, 90],
            ]
        )
        / 255.0
    )
    redcolor = np.array([255, 59, 59]) / 255.0

    fig, ax = plt.subplots(figsize=(9, 11))
    ax.set_facecolor("w")

    ax.plot(
        x,
        y,
        "o",
        color=threecolors[0, :],
        markersize=6,
        markerfacecolor=threecolors[0, :],
        markeredgecolor=threecolors[0, :],
        label="Data",
    )

    x_max = float(max(x)) + 1
    y_max = float(max(y)) + 1
    ax.plot(
        [-1, max(x_max, y_max)],
        [-1, max(x_max, y_max)],
        "-",
        color=redcolor,
        linewidth=4,
        label="Fit",
    )

    ax.set_xticks(np.arange(0, x_max + max(x_max // 5, 1), max(x_max // 5, 1)))
    ax.set_yticks(np.arange(0, y_max + max(y_max // 8, 1), max(y_max // 8, 1)))
    ax.set_xlim(-0.3, x_max)
    ax.set_ylim(-0.3, y_max)

    ax.set_xlabel(r"$q_{pre}$", fontsize=30, fontweight="normal", family="DejaVu Sans")
    ax.set_ylabel(r"$q_{real}$", fontsize=30, fontweight="normal", family="DejaVu Sans")

    for spine in ax.spines.values():
        spine.set_linewidth(2)

    ax.tick_params(
        axis="x",
        which="both",
        direction="in",
        length=6,
        width=2,
        labelsize=12,
        top=True,
    )
    ax.tick_params(
        axis="y",
        which="both",
        direction="in",
        length=6,
        width=2,
        labelsize=12,
        right=True,
    )
    ax.tick_params(
        axis="both", which="minor", bottom=False, top=False, left=False, right=False
    )
    ax.tick_params(axis="both", labelsize=25)
    ax.minorticks_on()

    full_path = os.path.join(path, "fit.png")
    plt.savefig(full_path)
    plt.close()
