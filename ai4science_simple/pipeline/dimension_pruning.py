"""量纲剪枝：统一的统计与日志格式。

目标：让所有 preset 的 sisso.log 用同一口径输出量纲过滤效果。

- tolerance < 0: 不启用量纲剪枝（直接返回原数据）
- soft 策略：严格兼容不足 min_keep 时，按量纲距离从近到远补齐

注意：这里的"表达式"就是 DataFrame 的列名。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd
from core.dimensions import expression_dimension_distance

logger = logging.getLogger("sisso_simple")


@dataclass(frozen=True)
class DimensionPruneStats:
    tolerance: float
    min_keep: int

    n_input: int
    n_compatible: int

    n_selected: int
    n_supplemented: int
    max_selected_distance: float


def prune_by_dimension(
    data: pd.DataFrame,
    tolerance: float,
    *,
    min_keep: int = 1,
) -> tuple[pd.DataFrame, DimensionPruneStats]:
    if tolerance < 0 or data.shape[1] == 0:
        stats = DimensionPruneStats(
            tolerance=float(tolerance),
            min_keep=int(min_keep),
            n_input=int(data.shape[1]),
            n_compatible=int(data.shape[1]),
            n_selected=int(data.shape[1]),
            n_supplemented=0,
            max_selected_distance=0.0,
        )
        return data, stats

    cols = list(data.columns)
    dists: list[float] = [expression_dimension_distance(c) for c in cols]

    n_input = len(cols)
    compatible_idx = [i for i, d in enumerate(dists) if d <= tolerance]
    n_compatible = int(len(compatible_idx))

    # soft 策略：严格量纲不足时，用距离最近的候选补齐到 min_keep。
    target_keep = min(n_input, max(1, int(min_keep)))
    if n_compatible >= target_keep:
        selected_idx = compatible_idx
    else:
        selected_set: set[int] = set(compatible_idx)
        selected_idx = list(compatible_idx)
        # dist 从小到大补齐（inf 最后）
        for i in sorted(range(n_input), key=lambda k: dists[k]):
            if i in selected_set:
                continue
            selected_set.add(i)
            selected_idx.append(i)
            if len(selected_idx) >= target_keep:
                break

    selected_cols = [cols[i] for i in selected_idx]
    if selected_cols:
        max_dist = max(dists[i] for i in selected_idx)
    else:
        max_dist = float("inf")

    n_selected = int(len(selected_cols))
    n_supplemented = int(max(0, n_selected - n_compatible))

    stats = DimensionPruneStats(
        tolerance=float(tolerance),
        min_keep=int(min_keep),
        n_input=n_input,
        n_compatible=n_compatible,
        n_selected=n_selected,
        n_supplemented=n_supplemented,
        max_selected_distance=float(max_dist),
    )

    return data[selected_cols], stats


def log_dimension_pruning(stats: DimensionPruneStats, *, prefix: str = "  ") -> None:
    """统一口径打印量纲剪枝效果（尽量一屏内读完）。"""
    if stats.tolerance < 0:
        logger.info(
            "%s量纲剪枝: 未启用 (tolerance=%.3g)",
            prefix,
            stats.tolerance,
        )
        return

    # 剪枝比例按“严格兼容”计（soft 会补齐，不代表剪枝失败）
    if stats.n_input > 0:
        compat_rate = 100.0 * stats.n_compatible / stats.n_input
    else:
        compat_rate = 0.0

    extra = f", min_keep={stats.min_keep}"

    if stats.n_supplemented > 0:
        logger.info(
            "%s量纲剪枝: 输入 %d | 严格兼容 %d (%.2f%%) | 输出 %d (补齐 %d, max_dist=%.3g)"
            " [tolerance=%.3g%s]",
            prefix,
            stats.n_input,
            stats.n_compatible,
            compat_rate,
            stats.n_selected,
            stats.n_supplemented,
            stats.max_selected_distance,
            stats.tolerance,
            extra,
        )
    else:
        logger.info(
            "%s量纲剪枝: 输入 %d | 严格兼容 %d (%.2f%%) | 输出 %d"
            " [tolerance=%.3g%s]",
            prefix,
            stats.n_input,
            stats.n_compatible,
            compat_rate,
            stats.n_selected,
            stats.tolerance,
            extra,
        )
