"""特征扩展：算子模式 + 组合展开模式.

算子模式 (expand):
    依次对特征空间施加 power→binary→ternary 等算子，
    每步记录膨胀统计，以表格输出。

组合展开模式 (expand_combinatorial):
    一步到位生成所有幂变体 × K元笛卡尔积。
    全 PyTorch 向量化实现，无 Python 列循环。
"""

from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from core.dimensions import BASE_DIMS, TARGET_DIM
from core.feature_space import FeatureSpace
from core.operators import OperatorRegistry
from tqdm import tqdm

from core.timer import Timer
from operators.power import PowerOperator
from pipeline.dimension_pruning import log_dimension_pruning, prune_by_dimension

logger = logging.getLogger("sisso_simple")


@dataclass
class OpExpansionRecord:
    """单个算子的特征膨胀记录（用于日志表格统计）."""

    operator: str  # 算子名称
    n_input: int  # 输入特征数
    n_estimated: int  # 预估输出特征数
    n_raw: int = 0  # 实际生成原始特征数
    n_after_dedup: int = 0  # 去重后特征数
    n_output: int = 0  # 最终输出特征数（可能被 max_features 截断）
    elapsed: float = 0.0  # 该算子耗时（秒）
    skipped: bool = False  # 是否被跳过
    skip_reason: str = ""  # 跳过原因


def log_expansion_summary(
    records: list[OpExpansionRecord],
    n_initial: int,
    n_final: int,
):
    """以表格形式输出每算子膨胀统计到日志."""
    if not records:
        return

    lines = ["\n=== 特征空间膨胀统计 ==="]
    head = (
        f"{'算子':<12} {'输入':>6} {'预估':>8} {'原始':>8} {'去重后':>8} {'最终':>8} {'耗时':>7}  {'状态':<12}"
        + "\n"
        + "─" * 80
    )
    lines.append(head)

    for r in records:
        if r.skipped:
            row = (
                f"{r.operator:<12} {r.n_input:>6} {r.n_estimated:>8} "
                f"{'—':>8} {'—':>8} {'—':>8} {'—':>8}  跳过({r.skip_reason})"
            )
        else:
            row = (
                f"{r.operator:<12} {r.n_input:>6} {r.n_estimated:>8} "
                f"{r.n_raw:>8} {r.n_after_dedup:>8} {r.n_output:>8} {r.elapsed:>6.3f}s  ✓"
            )
        lines.append(row)

    lines.append("─" * 80)
    ratio = f"{n_final / n_initial:.1f}" if n_initial else "N/A"
    lines.append(f"汇总: {n_initial} 个 → {n_final} 个 (膨胀比: {ratio}×)")

    logger.info("\n".join(lines))


def expand(
    data: pd.DataFrame | FeatureSpace,
    registry: OperatorRegistry,
    operator_names: list[str],
    max_features: int = -1,
    device: torch.device | None = None,
    dim_tolerance: float = -1.0,
) -> pd.DataFrame:
    """单轮算子特征扩展：按顺序依次应用各算子.

    每步操作:
    1. 预估复杂度 → 若超 max_features 则跳过
    2. 应用算子生成新特征
    3. 数值指纹去重
    4. (dim_tolerance>=0) 量纲剪枝 + 日志
    5. max_features 截断

    Args:
        data: 输入特征数据或 FeatureSpace.
        registry: 算子注册表.
        operator_names: 要依次应用的算子名称列表.
        max_features: 特征总数上限（-1 表示无限制）.
        device: 张量所在设备（None=CPU）.
        dim_tolerance: 量纲过滤 L∞ 容差（-1=关闭过滤）.

    Returns:
        扩展后的 DataFrame.
    """
    space = (
        FeatureSpace.from_dataframe(data, device=device)
        if isinstance(data, pd.DataFrame)
        else data
    )

    n_initial = space.num_features
    records: list[OpExpansionRecord] = []
    expand_timer = Timer()

    for op_name in operator_names:
        op = registry.get(op_name)
        n_before = space.num_features
        est = op.complexity_estimate(n_before)

        # 爆炸守卫：预估超限时跳过该算子
        if 0 < max_features < n_before + est:
            logger.info(f"  跳过 {op_name}: 预估 {est} 超 max_features={max_features}")
            records.append(
                OpExpansionRecord(
                    operator=op_name,
                    n_input=n_before,
                    n_estimated=est,
                    skipped=True,
                    skip_reason=f"max_features={max_features}",
                )
            )
            continue

        # 构建当前指纹库（用于本轮去重）— 批量化均值计算，单次 CPU 传输
        means = space.tensor.to(torch.float64).mean(dim=0).cpu().numpy()
        existing_fingerprints: set[int] = {hash(round(m, 12)) for m in means}

        n_before_op = space.num_features
        op_timer = Timer()
        space = op.apply(space)
        n_raw = space.num_features - n_before_op  # 新增原始特征数（不含原始特征）
        op_elapsed = op_timer.stop()

        # 对新增部分做数值去重
        if space.num_features > n_before_op:
            new_start = n_before_op
            space = space.numerical_dedup(existing_fingerprints, start=new_start)
            n_after_dedup = space.num_features - n_before_op
        else:
            n_after_dedup = 0

        # 量纲剪枝（仅在 dim_tolerance>=0 时生效）
        dim_prune_stats = None
        if dim_tolerance >= 0 and space.num_features > 0:
            dim_timer = Timer()
            df = space.to_dataframe()
            df, dim_prune_stats = prune_by_dimension(df, dim_tolerance)
            space = FeatureSpace.from_dataframe(df, device=device)
            op_elapsed += dim_timer.stop()

        if dim_prune_stats is not None:
            log_dimension_pruning(dim_prune_stats, prefix=f"  [{op_name}] ")

        records.append(
            OpExpansionRecord(
                operator=op_name,
                n_input=n_before,
                n_estimated=est,
                n_raw=n_raw,
                n_after_dedup=n_after_dedup,
                n_output=space.num_features,
                elapsed=op_elapsed,
            )
        )

        # max_features 截断
        if 0 < max_features < space.num_features:
            logger.info(f"  {op_name}: 达到 max_features={max_features}，截断")
            space = space.select(list(range(min(max_features, space.num_features))))
            records[-1].n_output = space.num_features

    log_expansion_summary(records, n_initial, space.num_features)
    return space.to_dataframe()


# ─── 组合展开 ─────────────────────────────────────────────────────────────────

# 幂变体直接复用 PowerOperator.POWERS，避免两处维护
_POWERS_LIST = PowerOperator.POWERS  # list[tuple[float, str]]

# 超越函数注册表：算子名 → (函数, clamp参数)
_UNARY_REG = {
    "log": (torch.log, {"min": 1e-10}),
    "exp": (torch.exp, {"max": 50}),
    "sin": (torch.sin, None),
    "cos": (torch.cos, None),
}


def _n_variants(operator_names: list[str]) -> int:
    """根据算子列表计算每特征基变体数."""
    n = len(_POWERS_LIST) if "power" in operator_names else 0
    n += sum(1 for op in operator_names if op in _UNARY_REG)
    return n


def _build_variant_matrix(
    data: pd.DataFrame,
    device: torch.device,
    operator_names: list[str],
) -> tuple[list[str], list[torch.Tensor], list[list[str]]]:
    """根据算子列表为每个特征生成基变体.

    仅包含 operator_names 中列出的算子：
      "power" → 幂变体 (x², √x, 1/x, ...)
      "log"/"exp"/"sin"/"cos" → 对应超越函数变体
    """
    cols = list(data.columns)
    n = len(cols)
    op_set = set(operator_names)
    nv = _n_variants(operator_names)
    active_unary = [(op, fn, kw) for op, (fn, kw) in _UNARY_REG.items() if op in op_set]

    variants_list: list[torch.Tensor] = []
    var_names_list: list[str] = []

    for col in cols:
        x = torch.tensor(data[col].to_numpy(), dtype=torch.float32, device=device)

        # 幂变体（仅当 power 在算子列表中时）
        if "power" in op_set:
            xc = x.clamp(min=1e-10)
            for exponent, label in _POWERS_LIST:
                if exponent == -1:
                    variants_list.append(1.0 / xc)
                    var_names_list.append(f"({col}**-1)")
                elif exponent == -2:
                    variants_list.append(1.0 / (xc ** 2))
                    var_names_list.append(f"({col}**-2)")
                else:
                    variants_list.append(torch.pow(xc, exponent))
                    var_names_list.append(f"({col}**{label})")

        # 超越函数变体（按算子列表中的名称生成）
        for op_name, func, clamp_kw in active_unary:
            inp = x.clamp(**clamp_kw) if clamp_kw else x
            variants_list.append(func(inp))
            var_names_list.append(f"{op_name}({col})")

    var_matrix = torch.stack(variants_list, dim=1)
    base_groups = [var_matrix[:, i * nv : (i + 1) * nv] for i in range(n)]
    base_str_groups = [var_names_list[i * nv : (i + 1) * nv] for i in range(n)]

    return var_names_list, base_groups, base_str_groups


def _combinatorial_product(
    groups: list[torch.Tensor], order: int, nv: int, max_cols: int = 300000
) -> torch.Tensor:
    """向量化 K 元乘积：通过 broadcasting 逐维扩展.

    对大输出（> max_cols 列）做分块计算以控制峰值内存。
    groups: list of K tensors, each (n, nv).
    returns: (n, nv^K).
    """
    prod = groups[0]  # (n, nv)
    for i in range(1, order):
        # 仅在最后一轮做分块（避免中间步提前 return 丢后续组合）
        if i == order - 1 and nv ** (i + 1) > max_cols:
            chunks = []
            chunk_cols = max_cols // nv
            for start in range(0, prod.shape[1], chunk_cols):
                end = min(start + chunk_cols, prod.shape[1])
                chunk = prod[:, start:end].unsqueeze(-1) * groups[i].unsqueeze(1)
                chunks.append(chunk.reshape(-1, (end - start) * nv))
            return torch.cat(chunks, dim=1)
        prod = prod.unsqueeze(-1) * groups[i].unsqueeze(1)
        prod = prod.reshape(-1, nv ** (i + 1))
    return prod


def expand_combinatorial(
    data: pd.DataFrame,
    max_order: int = 5,
    max_features: int = -1,
    dim_tolerance: float = -1.0,
    operator_names: list[str] | None = None,
) -> pd.DataFrame:
    """组合展开：幂变体 + 超越函数 + K 元笛卡尔积.

    对 N 个原始特征:
    1. 每个特征生成 nv 个基变体（幂变体 + log/exp/sin/cos）.
    2. 对 K=2..max_order: C(N, K) × nv^K 个组合乘积.

    全 PyTorch broadcasting 向量化，无 Python 列循环。

    当 dim_tolerance >= 0 时，对每个组合表达式计算量纲，仅保留
    L∞ 距离 ≤ tolerance 的特征（从物理上筛掉量纲不合理的表达式）。

    Args:
        data: 输入 DataFrame.
        max_order: 最大组合阶数.
        max_features: 返回特征上限.
        dim_tolerance: 量纲过滤 L∞ 容差（-1=关闭, >=0=启用）.
        operator_names: 使用的算子名列表（power/log/exp/sin/cos）.
                        None = 全部启用.

    Returns:
        扩展后的 DataFrame.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_timer = Timer()
    cols = list(data.columns)
    n = len(cols)
    if operator_names is None:
        operator_names = ["power", "log", "exp", "sin", "cos"]
    nv = _n_variants(operator_names)

    dim_enabled = dim_tolerance >= 0
    if dim_enabled:
        logger.info("  量纲过滤: 容差=%s (L∞ ≤ %s)", dim_tolerance, dim_tolerance)

    build_timer = Timer()
    var_names, base_groups, base_str_groups = _build_variant_matrix(data, device, operator_names)
    build_elapsed = build_timer.stop()

    all_tensors: list[torch.Tensor] = []
    all_names: list[str] = []

    # 阶数 1：直接使用基变体
    all_tensors.append(torch.cat(base_groups, dim=1))
    all_names.extend(var_names)
    cur_features = n * nv

    # 预计算量纲表：每特征 nv 个变体的量纲向量
    # 前 n_powers 个为幂变体（缩放 BASE_DIMS），剩余为超越函数变体（无量纲）
    n_powers = len(_POWERS_LIST)
    if dim_enabled:
        dim_tables = []
        for name in cols:
            base = BASE_DIMS.get(name, TARGET_DIM)
            table = torch.zeros(nv, 7, dtype=torch.float32)
            # 幂变体的量纲 = base * exponent
            for k in range(n_powers):
                for j in range(7):
                    table[k, j] = base[j] * _POWERS_LIST[k][0]
            # 超越函数变体量纲 = 0（无量纲），已初始化为 0
            dim_tables.append(table)

    # 阶数 2..max_order
    total_combos = sum(
        1 for o in range(2, max_order + 1) for _ in itertools.combinations(range(n), o)
    )
    combo_timer = Timer()
    dim_check_total = 0.0
    with tqdm(total=total_combos, desc="组合展开", unit="组合") as pbar:
        for order in range(2, max_order + 1):
            # 预估算：本阶最坏情况（无过滤）会新增多少特征
            n_combos = math.comb(n, order)
            est_new = n_combos * (nv ** order)
            if 0 < max_features < cur_features + est_new:
                logger.info(f"  [组合] 阶数 {order}: 最坏情况 +{est_new} (已有 {cur_features}) ≥ max_features={max_features}，跳过")
                break
            n_new = 0
            for group_idx in itertools.combinations(range(n), order):
                groups = [base_groups[i] for i in group_idx]
                str_groups = [base_str_groups[i] for i in group_idx]

                prod = _combinatorial_product(groups, order, nv)  # (n, nv^order)
                if dim_enabled:
                    # 量纲过滤：张量化并行计算所有组合的量纲
                    dt = Timer()
                    combo_dims = dim_tables[group_idx[0]].clone()  # (nv, 7)
                    for k in range(1, order):
                        combo_dims = (
                            combo_dims.unsqueeze(1) + dim_tables[group_idx[k]].unsqueeze(0)
                        ).reshape(-1, 7)
                    # 向量化 L∞ 容差检查
                    target_t = torch.tensor(TARGET_DIM, dtype=torch.float32)
                    mask = (combo_dims - target_t).abs().max(dim=1).values <= dim_tolerance
                    keep_idx_np = mask.nonzero(as_tuple=False).squeeze(1).numpy()
                    if len(keep_idx_np) > 0:
                        flat_to_indices = [
                            (np.unravel_index(int(f), [nv] * order))
                            for f in keep_idx_np
                        ]
                        batch_names = [
                            "(" + "*".join(str_groups[k][idx[k]] for k in range(order)) + ")"
                            for idx in flat_to_indices
                        ]
                        prod = prod[:, keep_idx_np.tolist()]
                        all_tensors.append(prod)
                        all_names.extend(batch_names)
                        n_new += len(keep_idx_np)
                    dim_check_total += dt.stop()
                else:
                    all_tensors.append(prod)
                    for combo in itertools.product(*str_groups):
                        all_names.append("(" + "*".join(combo) + ")")
                    n_new += nv**order

                pbar.update(1)

            cur_features += n_new
            pbar.set_postfix_str(f"阶数 {order}: +{n_new} (累计 {cur_features})")

            # 逐阶截断：已达 max_features 则停止更高阶，避免全量 cat 爆内存
            if 0 < max_features < cur_features:
                logger.info(f"  [组合] 累计 {cur_features} ≥ max_features={max_features}，停止于阶数 {order}")
                break
    combo_elapsed = combo_timer.stop()
    if dim_enabled:
        logger.info(f"  [组合] 量纲检查耗时: {dim_check_total:.3f}s (占组合阶段 {100*dim_check_total/combo_elapsed:.1f}%)")

    # 合并所有阶数
    merge_timer = Timer()
    full_tensor = torch.cat(all_tensors, dim=1)  # (n_samples, total)
    full_names = all_names

    # 剔除无效列（NaN/inf）
    mask = ~(torch.isnan(full_tensor).any(dim=0) | torch.isinf(full_tensor).any(dim=0))
    valid_idx = mask.nonzero(as_tuple=False).squeeze(1).tolist()
    n_total = len(valid_idx)

    # 去重列名
    seen_names: set[str] = set()
    dedup_idx = []
    for i in valid_idx:
        name = full_names[i]
        if name not in seen_names:
            seen_names.add(name)
            dedup_idx.append(i)
    valid_idx = dedup_idx

    # max_features 截断
    if 0 < max_features < len(valid_idx):
        valid_idx = valid_idx[:max_features]

    full_tensor = full_tensor[:, valid_idx]
    full_names = [full_names[i] for i in valid_idx]
    n_kept = len(valid_idx)

    logger.info(f"  [组合] 清理后: {n_total} → {n_kept} 特征")
    logger.info(f"  扩展: {n} → {n_kept} 特征 ({n_kept / n:.1f}×)")

    # 量纲剪枝日志（统一口径）
    merge_elapsed = merge_timer.stop()
    prune_elapsed = 0.0
    if dim_enabled:
        prune_timer = Timer()
        df_out = pd.DataFrame(full_tensor.cpu().numpy(), columns=full_names)
        _, prune_stats = prune_by_dimension(df_out, dim_tolerance)
        log_dimension_pruning(prune_stats, prefix="  [组合] ")
        prune_elapsed = prune_timer.stop()
        logger.info(f"  [组合] 最终量纲剪枝日志: {prune_elapsed:.3f}s")

    total_elapsed = total_timer.stop()
    logger.info(
        f"  组合展开总耗时: {total_elapsed:.3f}s "
        f"(构建变体={build_elapsed:.3f}s, 组合={combo_elapsed:.3f}s, "
        f"量纲检查={dim_check_total:.3f}s, 合并+清理={merge_elapsed:.3f}s)"
    )

    return pd.DataFrame(full_tensor.cpu().numpy(), columns=full_names)


# ─── 膨胀定量分析 ──────────────────────────────────────────────────────────────


@dataclass
class _AnalysisRecord:
    """单次膨胀测试的记录."""
    config_name: str          # 配置描述
    n_input: int              # 输入特征数
    n_output: int             # 输出特征数
    ratio: float              # 膨胀比 (n_output / n_input)
    elapsed: float            # 耗时（秒）


class ExpansionAnalyzer:
    """特征空间膨胀定量分析.

    对不同的算子组合、顺序、阶数系统性地测量符号空间膨胀程度，
    输出 markdown 表格供实验报告使用。

    4 组测试:
      1. 单算子膨胀效果 (从原始特征出发各算子独立运行)
      2. 算子逐次叠加 (每轮增加一个算子)
      3. 算子顺序影响 (power/binary/ternary 全排列)
      4. 组合展开阶数影响 (不同 max_order)
    """

    ALL_OPS = ["power", "binary", "ternary", "log", "exp", "sin", "cos"]

    def __init__(
        self,
        data: pd.DataFrame,
        registry: OperatorRegistry,
        device: torch.device | None = None,
        max_features: int = -1,
        dim_tolerance: float = -1.0,
    ):
        self.data = data
        self.registry = registry
        self.device = device or torch.device("cpu")
        self.max_features = max_features
        self.dim_tolerance = dim_tolerance
        self.n_base = data.shape[1]

    def _run_expand(self, ops: list[str]) -> tuple[pd.DataFrame, float]:
        """执行一次算子扩展并返回 (结果, 耗时)."""
        ti = Timer()
        result = expand(self.data, self.registry, ops,
                        max_features=self.max_features,
                        device=self.device,
                        dim_tolerance=self.dim_tolerance)
        elapsed = ti.stop()
        return result, elapsed

    def analyze_single_operators(self) -> list[_AnalysisRecord]:
        """一、单算子膨胀效果."""
        records = []
        for op in self.ALL_OPS:
            result, elapsed = self._run_expand([op])
            n_out = result.shape[1]
            records.append(_AnalysisRecord(
                config_name=op,
                n_input=self.n_base,
                n_output=n_out,
                ratio=n_out / self.n_base if self.n_base else 0,
                elapsed=elapsed,
            ))
        return records

    def analyze_cumulative(self) -> list[_AnalysisRecord]:
        """二、算子逐次叠加效果."""
        records = []
        for i in range(1, len(self.ALL_OPS) + 1):
            ops = self.ALL_OPS[:i]
            result, elapsed = self._run_expand(ops)
            n_out = result.shape[1]
            records.append(_AnalysisRecord(
                config_name="+".join(ops),
                n_input=self.n_base,
                n_output=n_out,
                ratio=n_out / self.n_base if self.n_base else 0,
                elapsed=elapsed,
            ))
        return records

    def analyze_order_effects(self) -> list[_AnalysisRecord]:
        """三、算子顺序影响：power/binary/ternary 全排列."""
        from itertools import permutations
        records = []
        core_ops = ["power", "binary", "ternary"]
        for perm in permutations(core_ops):
            ops = list(perm)
            result, elapsed = self._run_expand(ops)
            n_out = result.shape[1]
            records.append(_AnalysisRecord(
                config_name=" → ".join(ops),
                n_input=self.n_base,
                n_output=n_out,
                ratio=n_out / self.n_base if self.n_base else 0,
                elapsed=elapsed,
            ))
        return records

    def analyze_combinatorial_orders(
        self,
        max_orders: list[int] | None = None,
        operator_names: list[str] | None = None,
    ) -> list[_AnalysisRecord]:
        """四、组合展开阶数影响."""
        if max_orders is None:
            max_orders = [2, 3, 4, 5]
        if operator_names is None:
            operator_names = ["power", "log", "exp", "sin", "cos"]
        records = []
        for order in max_orders:
            ti = Timer()
            result = expand_combinatorial(
                self.data, max_order=order, max_features=self.max_features,
                dim_tolerance=self.dim_tolerance, operator_names=operator_names,
            )
            elapsed = ti.stop()
            n_out = result.shape[1]
            records.append(_AnalysisRecord(
                config_name=f"max_order={order}",
                n_input=self.n_base,
                n_output=n_out,
                ratio=n_out / self.n_base if self.n_base else 0,
                elapsed=elapsed,
            ))
        return records

    def run_all(self, output_dir: str | None = None):
        """执行全部 4 组分析，日志输出表格."""
        sep = "─" * 70

        # 一、单算子
        logger.info("\n" + sep)
        logger.info("一、单算子膨胀效果（从原始特征出发，仅应用单个算子）")
        logger.info(sep)
        for line in self._fmt_lines(self.analyze_single_operators()):
            logger.info("  %s", line)

        # 二、叠加
        logger.info("\n" + sep)
        logger.info(f"二、算子逐次叠加（顺序: {' → '.join(self.ALL_OPS)}）")
        logger.info(sep)
        for line in self._fmt_lines(self.analyze_cumulative()):
            logger.info("  %s", line)

        # 三、顺序
        logger.info("\n" + sep)
        logger.info("三、算子顺序影响（power / binary / ternary 全排列）")
        logger.info(sep)
        for line in self._fmt_lines(self.analyze_order_effects()):
            logger.info("  %s", line)

        # 四、组合展开
        logger.info("\n" + sep)
        logger.info("四、组合展开阶数影响（算子: power + log + exp + sin + cos）")
        logger.info(sep)
        for line in self._fmt_lines(self.analyze_combinatorial_orders()):
            logger.info("  %s", line)

    @staticmethod
    def _fmt_lines(records: list[_AnalysisRecord]) -> list[str]:
        """将记录格式化为日志行列表."""
        lines = [
            f"  {'配置':<30} {'输入':>6} {'输出':>8} {'膨胀比':>8} {'耗时':>8}",
            f"  {'─'*30} {'─'*6} {'─'*8} {'─'*8} {'─'*8}",
        ]
        for r in records:
            lines.append(
                f"  {r.config_name:<30} {r.n_input:>6} {r.n_output:>8} "
                f"{r.ratio:>6.1f}× {r.elapsed:>7.3f}s"
            )
        return lines
