"""特征空间构造：通过算子注册表调度扩展 — FeatureSpace + 数值指纹去重.

量纲约束与特征多样性策略:
  1. 数值指纹去重 — 基于样本点数值快速检测重复，替代 SymPy 主循环化简
  2. 频率惩罚 — 限制单个基础特征在复合表达式中出现次数
  3. 目标量纲过滤 — 生成完成后仅保留量纲与目标匹配的特征
"""

import logging
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from core.dimension import Dimension, dim_is_zero, dim_sub
from core.feature_space import FeatureSpace
from core.operators import OperatorRegistry
from core.simplify_str import expression_complexity
from core.simplify_str import simplify as _simplify_expr

logger = logging.getLogger("sisso")


# ===================================================================
# 特征空间膨胀追踪（§9.6.3 实验报告要求）
# ===================================================================
@dataclass
class OpExpansionRecord:
    """单个算子的特征膨胀记录."""

    operator: str
    n_input: int
    n_estimated: int
    n_raw: int = 0
    n_after_dedup: int = 0
    n_output: int = 0
    skipped: bool = False
    skip_reason: str = ""


def log_expansion_summary(
    records: list[OpExpansionRecord],
    n_initial: int,
    n_final: int,
    n_after_dim_filter: int | None = None,
):
    """以表格形式输出每算子膨胀日志."""
    if not records:
        return

    lines = ["\n=== 特征空间膨胀统计 ==="]
    has_freq = any(not r.skipped and r.n_after_dedup != r.n_output for r in records)

    head = f"{'算子':<10} {'输入':>6} {'预估':>6} {'原始':>8} {'去重后':>8}"
    if has_freq:
        head += f" {'频率后':>8}"
    head += f" {'最终':>8}  {'状态':<12}"
    head += "\n" + "─" * 80
    lines.append(head)

    for r in records:
        if r.skipped:
            row = (
                f"{r.operator:<10} {r.n_input:>6} {r.n_estimated:>6} {'—':>8} {'—':>8}"
            )
            if has_freq:
                row += f" {'—':>8}"
            row += f" {'—':>8}  跳过({r.skip_reason})"
        else:
            row = (
                f"{r.operator:<10} {r.n_input:>6} {r.n_estimated:>6} "
                f"{r.n_raw:>8} {r.n_after_dedup:>8}"
            )
            if has_freq:
                row += f" {r.n_output:>8}"
            row += f" {r.n_output:>8}  ✓"
        lines.append(row)

    lines.append("─" * 80)
    ratio = f"{n_final / n_initial:.1f}" if n_initial else "N/A"
    lines.append(f"汇总: {n_initial} 个 → {n_final} 个  (膨胀比: {ratio}×)")
    if n_after_dim_filter is not None:
        lines.append(f"量纲过滤后: {n_after_dim_filter} 个特征")

    logger.info("\n".join(lines))


@dataclass
class LevelExpansionRecord:
    """单梯级的膨胀记录."""

    level: int
    n_input: int
    n_output: int
    n_raw_increase: int = 0
    n_after_dedup: int = 0


def log_level_summary(
    records: list[LevelExpansionRecord],
    n_initial: int,
    n_final: int,
    n_after_dim_filter: int | None = None,
):
    """以表格形式输出梯级膨胀日志."""
    if not records:
        return

    lines = ["\n=== 梯级膨胀统计 ==="]
    head = (
        f"{'Level':<6} {'输入':>6} {'原始增加':>10} {'去重后':>8} {'最终':>8}"
        "\n" + "─" * 50
    )
    lines.append(head)

    for r in records:
        if r.level == 0:
            lines.append(
                f"{r.level:<6} {r.n_input:>6} {'—':>10} {'—':>8} {r.n_output:>8}"
            )
        else:
            lines.append(
                f"{r.level:<6} {r.n_input:>6} {r.n_raw_increase:>10} "
                f"{r.n_after_dedup:>8} {r.n_output:>8}"
            )

    lines.append("─" * 50)
    ratio = f"{n_final / n_initial:.1f}" if n_initial else "N/A"
    lines.append(f"汇总: {n_initial} 个 → {n_final} 个 (膨胀比: {ratio}×)")
    if n_after_dim_filter is not None:
        lines.append(f"量纲过滤后: {n_after_dim_filter} 个特征")

    logger.info("\n".join(lines))


def _numerical_fingerprint(values: np.ndarray) -> int:
    """对特征列取全量数据四舍五入后 tobytes 哈希，作为数值指纹用于去重.

    全量比较避免稀疏采样漏判/误判（20 行数据仅采 5 个点会导致不同幂次特征被误判为重复）.
    统一使用 float64 避免 float32/float64 路径差异导致跨路径去重失效.
    """
    rounded = np.round(values.astype(np.float64), decimals=10)
    return hash(rounded.tobytes())


def _parse_base_feature_counts(expr: str, base_names: set[str]) -> dict[str, int]:
    """统计表达式字符串中每个基础特征的出现次数."""
    tokens = re.findall(r"[a-zA-Z_]\w*", expr)
    counts: dict[str, int] = {}
    for t in tokens:
        if t in base_names:
            counts[t] = counts.get(t, 0) + 1
    return counts


def _apply_numerical_dedup(
    space: FeatureSpace,
    existing_fingerprints: set[int],
    n_old: int = 0,
) -> FeatureSpace:
    """基于数值指纹丢弃重复特征（仅检查索引 >= n_old 的新增列）.\\
    """
    if n_old >= space.num_features:
        return space
    # 保留旧特征
    keep_indices = list(range(n_old))
    for i in range(n_old, space.num_features):
        vals = space.tensor[:, i].cpu().numpy()
        fp = _numerical_fingerprint(vals)
        if fp not in existing_fingerprints:
            existing_fingerprints.add(fp)
            keep_indices.append(i)
        else:
            logger.debug(f"数值去重丢弃: {space.names[i]}")
    if len(keep_indices) == space.num_features:
        return space
    return space.select(keep_indices)


def _apply_frequency_penalty(
    space: FeatureSpace,
    base_names: set[str],
    max_freq: int,
) -> FeatureSpace:
    """丢弃任一基础特征出现次数超过 max_freq 的复合特征."""
    if max_freq <= 0:
        return space
    keep_indices = []
    for i in range(space.num_features):
        name = space.names[i]
        counts = _parse_base_feature_counts(name, base_names)
        if not counts or max(counts.values()) <= max_freq:
            keep_indices.append(i)
    if len(keep_indices) == space.num_features:
        return space
    return space.select(keep_indices)


def _filter_by_target_dim(
    space: FeatureSpace,
    target_dim: list[float],
) -> FeatureSpace:
    """仅保留量纲与 target_dim 匹配的特征."""
    keep_indices = []
    for i in range(space.num_features):
        name = space.names[i]
        d = space.dims.get(name)
        if d is not None and dim_is_zero(dim_sub(d, target_dim)):
            keep_indices.append(i)
    if len(keep_indices) == space.num_features:
        return space
    return space.select(keep_indices)


def _match_dims_to_columns(
    data: pd.DataFrame,
    dims: dict[str, Dimension] | None,
) -> dict[str, Dimension] | None:
    """修正量纲键名与列名不匹配（简化名 vs 原始结构化名）."""
    if not dims:
        return dims
    matched = {}
    unmatched = []
    for col in data.columns:
        col_str = str(col)
        if col_str in dims:
            matched[col_str] = dims[col_str]
            continue
        col_simplified = _simplify_expr(col_str)
        found = False
        for key, val in dims.items():
            if key == col_str:
                matched[col_str] = val
                found = True
                break
            if _simplify_expr(key) == col_str:
                matched[col_str] = val
                found = True
                break
        if not found and col_simplified != col_str:
            for key, val in dims.items():
                if _simplify_expr(key) == col_simplified:
                    matched[col_str] = val
                    found = True
                    break
        if not found:
            unmatched.append(col_str)
    if unmatched:
        logger.debug(
            f"_match_dims_to_columns: {len(unmatched)}/{len(data.columns)} 列未匹配量纲: {unmatched[:5]}"
        )
    return matched


def expand(
    data: "pd.DataFrame | FeatureSpace",
    registry: OperatorRegistry,
    operator_names: list[str],
    max_features: int = -1,
    dims: dict[str, Dimension] | None = None,
    max_feature_freq: int = -1,
    target_dimensions: list[float] | None = None,
    max_complexity: int = -1,
) -> tuple["pd.DataFrame", dict[str, Dimension]]:
    """对输入特征依次应用指定算子，返回扩展后的 DataFrame 和量纲字典.

    内部以 FeatureSpace 运作，仅在出入口转换 DataFrame.
    Parameters 同原接口.
    """
    # 入口：统一转为 FeatureSpace
    if isinstance(data, FeatureSpace):
        space = data
    else:
        matched_dims = _match_dims_to_columns(data, dims)
        space = FeatureSpace.from_dataframe(data, matched_dims)

    base_names = set(space.names)
    ops_applied = 0
    remaining_ops = list(operator_names)
    records: list[OpExpansionRecord] = []
    n_initial = space.num_features

    while remaining_ops:
        name = remaining_ops[0]
        op = registry.get(name)
        n_before = space.num_features
        est = op.complexity_estimate(n_before)

        if max_features > 0 and n_before + est > max_features:
            logger.warning(
                f"算子 {name} 预估增加 {est} 个特征（当前 {n_before}），"
                f"超过 max_features={max_features}，移除该算子"
            )
            records.append(
                OpExpansionRecord(
                    operator=name,
                    n_input=n_before,
                    n_estimated=est,
                    skipped=True,
                    skip_reason=f"max_features={max_features}",
                )
            )
            remaining_ops.pop(0)
            continue

        # 记录当前指纹（用于本轮去重）
        existing_fingerprints: set[int] = set()
        for j in range(space.num_features):
            vals = space.tensor[:, j].cpu().numpy()
            existing_fingerprints.add(_numerical_fingerprint(vals))

        space = op.apply(space)
        ops_applied += 1
        remaining_ops.pop(0)
        n_raw = space.num_features
        n_after_dedup = n_raw

        # 对本轮新特征应用数值去重（仅检查新增列）
        if space.num_features > n_before:
            n_before_dedup = space.num_features
            space = _apply_numerical_dedup(space, existing_fingerprints, n_before)
            n_after_dedup = space.num_features
            pruned = n_before_dedup - space.num_features
            if pruned > 0:
                logger.debug(f"  {name}: 数值去重移除 {pruned} 个重复特征")

            # 频率惩罚
            if max_feature_freq > 0:
                space = _apply_frequency_penalty(space, base_names, max_feature_freq)

        n_output = space.num_features
        records.append(
            OpExpansionRecord(
                operator=name,
                n_input=n_before,
                n_estimated=est,
                n_raw=n_raw,
                n_after_dedup=n_after_dedup,
                n_output=n_output,
            )
        )

    if ops_applied == 0 and operator_names:
        logger.warning(
            "所有算子均被 max_features=%d 限制跳过，"
            "将使用未扩展的原始特征继续（结果可能无意义）",
            max_features,
        )

    # 目标量纲过滤
    n_after_dim_filter = None
    if target_dimensions is not None and space.dims:
        n_before_df = space.num_features
        space = _filter_by_target_dim(space, target_dimensions)
        n_after_dim_filter = space.num_features
        n_dropped = n_before_df - n_after_dim_filter
        if n_dropped > 0:
            logger.info(
                f"目标量纲过滤: 移除 {n_dropped}/{n_before_df} 个量纲不匹配特征"
            )

    # 结构复杂度过滤
    if max_complexity > 0:
        n_before = space.num_features
        keep_idx = [
            i
            for i in range(space.num_features)
            if expression_complexity(space.names[i]) <= max_complexity
        ]
        if len(keep_idx) < space.num_features:
            space = space.select(keep_idx)
            n_dropped = n_before - space.num_features
            logger.info(
                f"结构复杂度过滤: 移除 {n_dropped} 个超限特征 (max_complexity={max_complexity})"
            )

    if max_features > 0 and space.num_features > max_features:
        raise MemoryError(
            f"所有算子处理完后仍有 {space.num_features} 个特征，"
            f"超过 max_features={max_features}"
        )

    log_expansion_summary(records, n_initial, space.num_features, n_after_dim_filter)

    return space.to_dataframe(), dict(space.dims)


def expand_levels(
    data: "pd.DataFrame | FeatureSpace",
    registry: OperatorRegistry,
    operator_names: list[str],
    max_levels: int = 2,
    max_features: int = -1,
    dims: dict[str, Dimension] | None = None,
    max_feature_freq: int = -1,
    target_dimensions: list[float] | None = None,
    max_complexity: int = -1,
) -> tuple["pd.DataFrame", dict[str, Dimension]]:
    """逐层递归构建特征空间（梯级策略）— FeatureSpace 版.

    Parameters 同原接口.
    """
    if isinstance(data, FeatureSpace):
        phi_0 = data
    else:
        # 修正量纲键名与列名不匹配
        matched_dims = _match_dims_to_columns(data, dims)
        phi_0 = FeatureSpace.from_dataframe(data, matched_dims)

    out_dims: dict[str, Dimension] = dict(dims) if dims else {}
    out_dims.update(phi_0.dims)  # 确保基础特征量纲不丢失
    all_seen_names: set[str] = set(phi_0.names)

    # 构建指纹库（跨级别去重）
    all_fingerprints: set[int] = set()
    for j in range(phi_0.num_features):
        vals = phi_0.tensor[:, j].cpu().numpy()
        all_fingerprints.add(_numerical_fingerprint(vals))

    level_spaces: list[FeatureSpace] = [phi_0]
    base_names = set(phi_0.names)
    current_space = phi_0
    level_records: list[LevelExpansionRecord] = [
        LevelExpansionRecord(
            level=0, n_input=phi_0.num_features, n_output=phi_0.num_features
        )
    ]

    for level in range(1, max_levels + 1):
        logger.info(
            f"  梯级 Level {level}/{max_levels}: 输入 {current_space.num_features} 特征"
        )
        n_input_level = current_space.num_features

        level_new_tensors = []
        level_new_names = []
        level_new_dims = {}

        for op_name in operator_names:
            op = registry.get(op_name)
            est = op.complexity_estimate(current_space.num_features)
            total_seen = len(all_seen_names) + len(level_new_names)
            if max_features > 0 and total_seen + est > max_features:
                logger.warning(
                    f"  梯级 Level {level} 算子 {op_name} 预估 {est} 特征，"
                    f"超 max_features={max_features}，跳过"
                )
                continue

            # 在 current_space 的副本上应用算子
            op_result = op.apply(current_space)
            if op_result.num_features <= current_space.num_features:
                continue

            # 仅提取新特征
            for j in range(current_space.num_features, op_result.num_features):
                name = op_result.names[j]
                if name not in all_seen_names and name not in level_new_names:
                    level_new_tensors.append(op_result.tensor[:, j].unsqueeze(1))
                    level_new_names.append(name)
                    if name in op_result.dims:
                        level_new_dims[name] = op_result.dims[name]

        if not level_new_tensors:
            logger.info(f"  梯级 Level {level}: 无新特征，提前终止")
            break

        # 构建本级新特征 FeatureSpace
        new_tensor = torch.cat(level_new_tensors, dim=1)
        level_new_space = FeatureSpace(new_tensor, level_new_names, level_new_dims)

        # 数值去重（跨级别）
        n_before = level_new_space.num_features
        level_new_space = _apply_numerical_dedup(level_new_space, all_fingerprints)
        n_after_dedup = level_new_space.num_features
        if level_new_space.num_features == 0:
            logger.info(f"  梯级 Level {level}: 全部重复，提前终止")
            break

        # 频率惩罚
        if max_feature_freq > 0:
            level_new_space = _apply_frequency_penalty(
                level_new_space, base_names, max_feature_freq
            )
        if level_new_space.num_features == 0:
            logger.info(f"  梯级 Level {level}: 频率惩罚后无保留特征")
            break

        pruned = n_before - level_new_space.num_features
        if pruned > 0:
            logger.debug(f"  梯级 Level {level}: 去重/频率惩罚移除 {pruned} 特征")

        # 记录本级膨胀统计
        n_output_level = level_new_space.num_features
        level_records.append(
            LevelExpansionRecord(
                level=level,
                n_input=n_input_level,
                n_raw_increase=n_before,
                n_after_dedup=n_after_dedup,
                n_output=n_output_level,
            )
        )

        # 更新状态
        for name in level_new_space.names:
            all_seen_names.add(name)
            if name in level_new_space.dims:
                out_dims[name] = level_new_space.dims[name]

        level_spaces.append(level_new_space)
        current_space = level_new_space

        logger.info(
            f"  梯级 Level {level}: 新增 {level_new_space.num_features} 特征 "
            f"(累计 {len(all_seen_names)})"
        )

    # 合并所有级
    all_tensors = [s.tensor for s in level_spaces]
    all_names = []
    for s in level_spaces:
        all_names.extend(s.names)
    result_tensor = torch.cat(all_tensors, dim=1)

    # 去重列名（同一列在多级出现时只保留第一个）
    seen = set()
    final_names = []
    final_indices = []
    for i, name in enumerate(all_names):
        if name not in seen:
            seen.add(name)
            final_names.append(name)
            final_indices.append(i)

    if len(final_indices) < len(all_names):
        result_tensor = result_tensor[:, final_indices]

    result_space = FeatureSpace(result_tensor, final_names, out_dims)

    # 目标量纲过滤
    n_after_dim_filter = None
    if target_dimensions is not None and result_space.dims:
        n_before_df = result_space.num_features
        result_space = _filter_by_target_dim(result_space, target_dimensions)
        n_after_dim_filter = result_space.num_features
        n_dropped = n_before_df - n_after_dim_filter
        if n_dropped > 0:
            logger.info(
                f"  目标量纲过滤: 移除 {n_dropped}/{n_before_df} 个量纲不匹配特征"
            )

    # 结构复杂度过滤
    if max_complexity > 0:
        n_before = result_space.num_features
        keep_idx = [
            i
            for i in range(result_space.num_features)
            if expression_complexity(result_space.names[i]) <= max_complexity
        ]
        if len(keep_idx) < result_space.num_features:
            result_space = result_space.select(keep_idx)
            n_dropped = n_before - result_space.num_features
            logger.info(
                f"  结构复杂度过滤: 移除 {n_dropped} 个超限特征 (max_complexity={max_complexity})"
            )

    if max_features > 0 and result_space.num_features > max_features:
        raise MemoryError(
            f"梯级构建后仍有 {result_space.num_features} 个特征，"
            f"超过 max_features={max_features}"
        )

    log_level_summary(
        level_records, phi_0.num_features, result_space.num_features, n_after_dim_filter
    )

    logger.info(
        f"  梯级构建完成: {phi_0.num_features} → {result_space.num_features} 特征 "
        f"(共 {max_levels} 级)"
    )
    return result_space.to_dataframe(), dict(result_space.dims)
