"""循环迭代搜索（§9.6.4 主控制器）.

expand_next 策略 + stop 策略 + 主循环 + 断点续跑.
"""

import logging
import re
import signal
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import psutil
from core.checkpoint import CheckpointManager
from core.dimension import Dimension
from core.feature_information import FeatureInformation
from core.operators import OperatorRegistry
from core.simplify_str import simplify as _simplify_dims
from pipeline.expansion import expand
from pipeline.fitting import fit
from pipeline.sis_ana import sis
from pipeline.sorting import sort_result

from search.result_tree import ResultTree

logger = logging.getLogger("sisso")


# ===================================================================
# 优雅中断处理器
# ===================================================================
class _IterationInterrupt:
    """SIGINT 处理器：设置标志位，让当前迭代安全完成后退出.

    第一次 Ctrl+C → 设置标志位，当前迭代完成后保存 checkpoint 退出。
    第二次 Ctrl+C → 立即退出（KeyboardInterrupt）。
    """

    def __init__(self):
        self.stopped = False
        self._original_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._handler)

    def _handler(self, signum, frame):
        if not self.stopped:
            self.stopped = True
            logger.warning(
                "收到中断信号 (Ctrl+C)，当前迭代完成后退出...再按一次 Ctrl+C 立即退出"
            )
        else:
            logger.warning("立即退出")
            signal.signal(signal.SIGINT, self._original_handler)
            raise KeyboardInterrupt()

    def restore(self):
        """恢复原始 SIGINT 处理器."""
        signal.signal(signal.SIGINT, self._original_handler)


# 表达式 token 提取：用于精确的父子关系匹配而非字符串包含
_TOKEN_PAT = re.compile(r"[A-Za-z][A-Za-z0-9]*")


def _expr_tokens(expr: str) -> set[str]:
    """提取表达式中的变量 token 集合."""
    return set(_TOKEN_PAT.findall(expr))


# ===================================================================
# 断点恢复辅助函数
# ===================================================================
def _reconstruct_data_expanded(
    base_features,
    registry,
    operator_names,
    max_features,
    dims,
    max_feature_freq,
    max_complexity,
) -> pd.DataFrame:
    """重建最近一轮的 data_expanded，用于 checkpoint 恢复后的 SO 步骤.

    使用保存的 base_features（含已发现特征）而非原始数据，确保列覆盖完整.
    """
    data_expanded, _ = expand(
        base_features,
        registry,
        operator_names,
        max_features=max_features,
        dims=dims,
        max_feature_freq=max_feature_freq,
        max_complexity=max_complexity,
    )
    return data_expanded


def _reconstruct_prev_results(
    tree: ResultTree,
    data_sis: pd.DataFrame | None,
    top_n: int,
) -> list[FeatureInformation]:
    """从 tree 最后迭代的节点 + data_sis 重建 prev_results（FeatureInformation 列表）.

    用于 checkpoint 恢复时，在进入 while 循环前重建上一轮的结果，
    供 expand_strategy.compute() 使用.

    注意：tree 中 expression 已简化（SymPy），data_sis 列名为原始表达式，
    需要建立简化名→原始名的映射进行匹配.
    """
    if tree.iteration_count == 0 or data_sis is None:
        return []

    # 建立简化名 → 原始列名映射（data_sis 列是原始表达式）
    simplified_to_raw: dict[str, str] = {}
    for col in data_sis.columns:
        c_str = str(col)
        simplified_to_raw[c_str] = c_str  # 原始名自映射
        simplified = _simplify_dims(c_str)
        if simplified != c_str:
            simplified_to_raw[simplified] = c_str  # 简化名 → 原始名

    last_nodes = tree._iterations[-1]
    results: list[FeatureInformation] = []

    for node in last_nodes[:top_n]:
        expr = node.expression  # 已简化（tree 存储的是简化名）
        raw_col = simplified_to_raw.get(expr)
        if raw_col is None or raw_col not in data_sis.columns:
            continue

        fi = FeatureInformation(
            node.id,
            pd.DataFrame({expr: data_sis[raw_col].values}),
            node.coefficients,
            node.r2,
            node.loss,
            parent_ids=node.parent_ids,
        )
        results.append(fi)

    return results


# ===================================================================
# expand_next 策略
# ===================================================================
class BaseExpandNext(ABC):
    @abstractmethod
    def compute(
        self,
        base_features: pd.DataFrame,
        prev_results: list[FeatureInformation],
        registry: OperatorRegistry | None = None,
        top_n: int = 5,
        prev_dims: dict[str, Dimension] | None = None,
        name_to_dim: dict[str, Dimension] | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Dimension]]: ...


class AppendStrategy(BaseExpandNext):
    """将上轮 Top-N 特征追加到原始特征集，含量纲传播."""

    def compute(
        self,
        base_features,
        prev_results,
        registry,
        top_n=5,
        prev_dims=None,
        name_to_dim=None,
    ):
        new_features = base_features.copy()
        new_dims = dict(prev_dims) if prev_dims else {}
        seen = set(new_features.columns)
        for r in prev_results[:top_n]:
            name = r.get_name()
            if name not in seen:
                new_features[name] = r.get_full_data().iloc[:, 0].values
                seen.add(name)
                if name_to_dim and name in name_to_dim:
                    new_dims[name] = name_to_dim[name]
        return new_features, new_dims


class ReplaceStrategy(BaseExpandNext):
    """用上轮 Top-N 特征替换原始特征集，含量纲传播."""

    def compute(
        self,
        base_features,
        prev_results,
        registry,
        top_n=5,
        prev_dims=None,
        name_to_dim=None,
    ):
        cols = {}
        new_dims = {}
        for r in prev_results[:top_n]:
            name = r.get_name()
            cols[name] = r.get_full_data().iloc[:, 0].values
            if name_to_dim and name in name_to_dim:
                new_dims[name] = name_to_dim[name]
        return pd.DataFrame(cols, index=base_features.index), new_dims


class HybridStrategy(BaseExpandNext):
    """始终从原始特征出发 + 上轮 Top-N 特征，去重，含量纲传播.

    与 Append 的区别：Append 累积所有历史特征（不断膨胀），
    Hybrid 每轮重置到原始特征再追加 Top-N（基大小 = n_original + top_N）.
    """

    def __init__(self, original_data: pd.DataFrame | None = None):
        self._original = original_data

    def compute(
        self,
        base_features,
        prev_results,
        registry,
        top_n=5,
        prev_dims=None,
        name_to_dim=None,
    ):
        # 始终从原始特征重建（而非累积）
        source = self._original if self._original is not None else base_features
        cols = {}
        new_dims = {}
        if prev_dims and self._original is not None:
            for c in self._original.columns:
                if c in prev_dims:
                    new_dims[c] = prev_dims[c]
        for c in source.columns:
            cols[c] = source[c].values
        for r in prev_results[:top_n]:
            name = r.get_name()
            if name not in cols:
                cols[name] = r.get_full_data().iloc[:, 0].values
                if name_to_dim and name in name_to_dim:
                    new_dims[name] = name_to_dim[name]
        return pd.DataFrame(cols, index=source.index), new_dims


STRATEGIES = {
    "append": AppendStrategy,
    "replace": ReplaceStrategy,
    "hybrid": HybridStrategy,
}


# ===================================================================
# 终止策略
# ===================================================================
class StopCriteria(ABC):
    @abstractmethod
    def should_stop(self, tree: ResultTree, iteration: int) -> bool: ...


class MaxIterationStop(StopCriteria):
    def __init__(self, max_iterations: int):
        self.max_iterations = max_iterations

    def should_stop(self, tree, iteration):
        return iteration >= self.max_iterations


class R2ThresholdStop(StopCriteria):
    def __init__(self, threshold: float):
        self.threshold = threshold

    def should_stop(self, tree, iteration):
        return tree.best_r2 >= self.threshold


class SlidingWindowStop(StopCriteria):
    def __init__(self, window_size: int = 10, min_improvement: float = 1e-6):
        self.window_size = window_size
        self.min_improvement = min_improvement
        self._best_r2_history: list[float] = []

    def should_stop(self, tree, iteration):
        best_r2 = tree.best_r2
        self._best_r2_history.append(best_r2)
        if len(self._best_r2_history) < self.window_size:
            return False
        recent = self._best_r2_history[-self.window_size :]
        old_best = (
            self._best_r2_history[-self.window_size - 1]
            if len(self._best_r2_history) > self.window_size
            else recent[0]
        )
        improvement = max(recent) - old_best
        return improvement < self.min_improvement


class ValidationSlidingWindowStop(StopCriteria):
    """基于验证集 R² 的早停策略.

    跟踪每轮验证 R²，连续 window_size 轮无提升则终止.
    """

    def __init__(self, window_size: int = 10, min_improvement: float = 1e-6):
        self.window_size = window_size
        self.min_improvement = min_improvement
        self._val_r2_history: list[float] = []

    def update(self, val_r2: float):
        self._val_r2_history.append(val_r2)

    @property
    def best_val_r2(self) -> float:
        return max(self._val_r2_history) if self._val_r2_history else -1e9

    def should_stop(self, tree, iteration):
        if len(self._val_r2_history) < self.window_size:
            return False
        recent = self._val_r2_history[-self.window_size :]
        old_best = (
            max(self._val_r2_history[: -self.window_size])
            if len(self._val_r2_history) > self.window_size
            else recent[0]
        )
        improvement = max(recent) - old_best
        return improvement < self.min_improvement


class CompositeStop(StopCriteria):
    def __init__(self, criteria: list[StopCriteria]):
        self.criteria = criteria

    def should_stop(self, tree, iteration):
        for c in self.criteria:
            if c.should_stop(tree, iteration):
                return True
        return False


def build_stop_criteria(
    iterative_config: dict,
) -> tuple[StopCriteria, ValidationSlidingWindowStop | None]:
    criteria: list[StopCriteria] = []
    val_stop: ValidationSlidingWindowStop | None = None
    window_size = iterative_config.get("sliding_window", 0)
    min_improvement = iterative_config.get("min_improvement", 1e-6)

    if iterative_config.get("max_iterations"):
        criteria.append(MaxIterationStop(iterative_config["max_iterations"]))
    if iterative_config.get("r2_threshold"):
        criteria.append(R2ThresholdStop(iterative_config["r2_threshold"]))
    if window_size > 0:
        criteria.append(SlidingWindowStop(window_size, min_improvement))
    if window_size > 0:
        val_stop = ValidationSlidingWindowStop(window_size, min_improvement)
        criteria.append(val_stop)
    if not criteria:
        criteria.append(MaxIterationStop(50))
        logger.info("未配置终止条件，使用默认 MaxIterationStop(50)")
    return CompositeStop(criteria), val_stop


# ===================================================================
# 迭代 SIS 维度守卫
# ===================================================================
# ===================================================================
# 主循环
# ===================================================================
def iterative_search(
    data: pd.DataFrame,
    focus: pd.Series,
    registry: OperatorRegistry,
    operator_names: list[str],
    device,
    iterative_config: dict,
    sis_config: dict,
    fitting_config: dict,
    dims: dict[str, Dimension] | None = None,
    max_features: int = -1,
    target_dimensions: list[float] | None = None,
    max_feature_freq: int = -1,
    max_complexity: int = -1,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
    complexity_penalty: float = 0.0,
    ckpt_manager: CheckpointManager | None = None,
    resume: bool = False,
    ckpt_extra: dict | None = None,
) -> tuple[ResultTree, pd.DataFrame | None, dict, pd.DataFrame]:
    strategy_name = iterative_config.get("expand_next_strategy", "hybrid")
    if strategy_name == "hybrid":
        expand_strategy = HybridStrategy(original_data=data)
    else:
        expand_strategy = STRATEGIES[strategy_name]()
    stop_criteria, val_stop = build_stop_criteria(iterative_config)
    tree = ResultTree()

    # ===================================================================
    # 断点恢复：检测并加载已有 checkpoint
    # ===================================================================
    resume_iteration = 0
    saved_base_features: pd.DataFrame | None = None
    saved_data_sis: pd.DataFrame | None = None
    saved_current_dims: dict | None = None

    if resume and ckpt_manager is not None:
        latest_iter = ckpt_manager.detect()
        if latest_iter is not None and latest_iter >= 1:
            logger.info(f"检测到 checkpoint iter {latest_iter}，尝试恢复续跑...")
            ckpt_state = ckpt_manager.load_iteration(latest_iter)
            tree = ckpt_state["tree"]
            saved_base_features = ckpt_state["base_features"]
            saved_data_sis = ckpt_state["data_sis"]
            saved_current_dims = ckpt_state["current_dims"]
            resume_iteration = latest_iter
            logger.info(
                f"恢复成功：已加载 {tree.iteration_count} 轮迭代，"
                f"{len(tree._nodes)} 个表达式"
            )

    interrupt = _IterationInterrupt()

    top_n_sis = sis_config["top_n"]
    top_n_sort = sis_config["top_n"]
    top_n_expand = iterative_config.get("top_n_expand_next", 5)
    sis_enabled = sis_config["enabled"]
    lambda_reg = fitting_config["analytical"]["lambda_reg"]
    fit_method = fitting_config["method"]
    reg_type = fitting_config.get("reg_type", "ridge")
    focus_np = focus.to_numpy()
    eps = sis_config.get("epsilon", 1e-8)
    coll_threshold = sis_config.get("collinearity_threshold", 0.0)
    dim_boost = sis_config.get("dim_boost", 1.0)

    # 缓存简化名→原始列名的映射，供 _compute_val_r2 使用
    _val_simplified_to_raw: dict[str, str] = {}

    def _compute_val_r2(
        val_sis: pd.DataFrame,
        y_val: pd.Series,
        coefs: list[float],
        feat_name: str,
    ) -> float | None:
        nonlocal _val_simplified_to_raw
        if len(coefs) < 1:
            return None
        # 构建简化名映射缓存
        if val_sis is not None and not _val_simplified_to_raw:
            for c in val_sis.columns:
                c_str = str(c)
                simplified = _simplify_dims(c_str)
                _val_simplified_to_raw[simplified] = c_str
                _val_simplified_to_raw[c_str] = c_str
        # 尝试精确匹配，再尝试简化名匹配
        col_name = (
            feat_name
            if feat_name in val_sis.columns
            else _val_simplified_to_raw.get(feat_name)
        )
        if col_name is None or col_name not in val_sis.columns:
            return None
        xv = np.asarray(val_sis[col_name].values, dtype=float)
        yv = np.asarray(
            y_val.values if isinstance(y_val, pd.Series) else y_val, dtype=float
        ).ravel()
        w, b = coefs[0], coefs[1] if len(coefs) > 1 else 0.0
        y_pred = xv * w + b
        ss_res = ((yv - y_pred) ** 2).sum()
        ss_tot = ((yv - yv.mean()) ** 2).sum()
        return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    data_sis = None
    iteration = 1

    # ===================================================================
    # 第一轮（或从 checkpoint 恢复）
    # ===================================================================
    if resume and resume_iteration >= 1:
        # 从 checkpoint 恢复：跳过已完成的迭代
        logger.info(
            f"跳过前 {resume_iteration} 轮，从第 {resume_iteration + 1} 轮开始恢复"
        )

        # 用已恢复的 saved_current_dims 重建 name_to_dim
        current_dims = saved_current_dims or {}
        name_to_dim: dict[str, Dimension] = {}
        if current_dims:
            for key, val in current_dims.items():
                name_to_dim[key] = val
                simplified = _simplify_dims(key)
                if simplified != key:
                    name_to_dim[simplified] = val

        # 从 tree 中重建最后一轮 prev_results（FeatureInformation）
        prev_results = _reconstruct_prev_results(tree, saved_data_sis, top_n_sort)

        # base_features 是上一轮 expand_strategy 的输出，
        # 用作下一轮 expand_strategy.compute 的输入
        base_features = (
            saved_base_features if saved_base_features is not None else data.copy()
        )

        # data_sis 用于 SO 步骤
        data_sis = saved_data_sis

        # 从 tree 中提取 data_expanded（重建所需）
        data_expanded = _reconstruct_data_expanded(
            base_features,
            registry,
            operator_names,
            max_features,
            dims,
            max_feature_freq,
            max_complexity,
        )

        # 跳过第一轮迭代代码，直接进入 while 循环
        # 将 iteration 设为 resume_iteration，while 循环顶部会 +1
        iteration = resume_iteration
        logger.info(f"恢复续跑准备完成，继续第 {iteration + 1} 轮")

        # 如果所有迭代已完成，跳过 while 循环直接返回
        max_iters = iterative_config.get("max_iterations", 50)
        if iteration >= max_iters:
            logger.info(f"所有迭代已完成 (max_iterations={max_iters})，跳过续跑循环")
            interrupt.restore()
            return (
                tree,
                data_sis if data_sis is not None else pd.DataFrame(),
                dict(current_dims) if current_dims else {},
                data_expanded,
            )
    else:
        # ---- 正常第一轮迭代 ----
        logger.info(f"=== Iteration {iteration} ===")

        data_expanded, current_dims = expand(
            data,
            registry,
            operator_names,
            max_features=max_features,
            dims=dims,
            max_feature_freq=max_feature_freq,
            max_complexity=max_complexity,
        )
        logger.info(f"  扩展: {data.shape[1]} → {data_expanded.shape[1]} 特征")

        # 同步扩展验证集（如果提供）
        val_expanded = None
        val_sis = None
        if X_val is not None:
            val_expanded, _ = expand(
                X_val,
                registry,
                operator_names,
                max_features=max_features,
                dims=dims,
                max_feature_freq=max_feature_freq,
                max_complexity=max_complexity,
            )

        if sis_enabled:
            data_sis = sis(
                data_expanded,
                focus_np,
                top_n_sis,
                eps,
                collinearity_threshold=coll_threshold,
                dim_boost=dim_boost,
                dims=current_dims,
                target_dim=target_dimensions,
            )
            logger.info(f"  SIS: {data_sis.shape[1]} 特征")
        else:
            data_sis = data_expanded
        if not isinstance(data_sis, pd.DataFrame):
            raise TypeError("iterative_search 需要 DataFrame 类型")

        # 从验证扩展集中提取与 SIS 结果相同的列
        if val_expanded is not None:
            common_cols = [c for c in data_sis.columns if c in val_expanded.columns]
            val_sis = val_expanded[common_cols]
        else:
            val_sis = None

        r2_list, coef_list, loss_list, _elapsed_list = fit(
            data_sis,
            focus_np,
            device,
            method=fit_method,
            lambda_reg=lambda_reg,
            reg_type=reg_type,
        )
        results = sort_result(
            data_sis.to_numpy(),
            data_sis.columns.to_numpy(),
            r2_list,
            coef_list,
            loss_list,
            top_n_sort,
            complexity_penalty=complexity_penalty,
        )

        # 构建量纲查找表
        name_to_dim = {}
        if current_dims:
            for key, val in current_dims.items():
                name_to_dim[key] = val
                simplified = _simplify_dims(key)
                if simplified != key:
                    name_to_dim[simplified] = val

        result_dims = []
        for fi in results:
            d = name_to_dim.get(fi.get_name())
            result_dims.append(tuple(d) if d is not None else None)
        tree.add_iteration(results, result_dims)

        # 本轮 checkpoint：第一轮完成后保存，以备中断后恢复
        if ckpt_manager is not None:
            ckpt_manager.save_iteration(
                tree,
                iteration,
                {},  # config 由外部 main.py 存，这里传空
                data_sis=data_sis,
                base_features=data.copy(),
                current_dims=current_dims,
                extra=ckpt_extra,
            )

        # 验证集评分
        if (
            val_stop is not None
            and val_sis is not None
            and y_val is not None
            and results
        ):
            best_feat = results[0]
            val_r2 = _compute_val_r2(
                val_sis, y_val, best_feat.get_coef(), best_feat.get_name()
            )
            if val_r2 is not None:
                val_stop.update(val_r2)
                logger.info(
                    f"  Iter {iteration} | Val R²={val_r2:.4f}, "
                    f"best val R²={val_stop.best_val_r2:.4f}"
                )

        mem_mb = psutil.Process().memory_info().rss / 1024**2
        best_name = results[0].get_name() if results else "N/A"
        logger.info(
            f"  Iter {iteration} | Memory: {mem_mb:.0f} MB | "
            f"Features: {len(results)} | Best: {best_name}  R²={tree.best_r2:.4f}"
        )

        if interrupt.stopped or stop_criteria.should_stop(tree, iteration):
            interrupt.restore()
            return (
                tree,
                data_sis if data_sis is not None else pd.DataFrame(),
                dict(current_dims) if current_dims else {},
                data_expanded,
            )

        # 设置循环状态
        base_features = data.copy()
        prev_results = results

    # ===================================================================
    # 后续轮次（主循环）
    # ===================================================================
    while True:
        if interrupt.stopped:
            logger.info("中断标志已设置，停止迭代")
            break

        iteration += 1
        logger.info(f"=== Iteration {iteration} ===")

        new_base, new_dims = expand_strategy.compute(
            base_features,
            prev_results,
            registry,
            top_n=top_n_expand,
            prev_dims=current_dims,
            name_to_dim=name_to_dim,
        )

        # 记录上一轮 top-N 的 FeatureInformation 及其 ID（用于显式父节点追踪）
        parent_fis: dict[str, int] = {}
        for fi in prev_results[:top_n_expand]:
            parent_fis[fi.get_name()] = fi.get_id()

        logger.info(
            f"  expand_next ({strategy_name}): {base_features.shape[1]} → {new_base.shape[1]} 特征"
        )

        data_expanded, current_dims = expand(
            new_base,
            registry,
            operator_names,
            max_features=max_features,
            dims=new_dims,
            max_feature_freq=max_feature_freq,
            max_complexity=max_complexity,
        )
        logger.info(f"  扩展: {new_base.shape[1]} → {data_expanded.shape[1]} 特征")

        # 同步扩展验证集（从原始特征直接扩展，不经过 expand_next）
        if X_val is not None:
            val_expanded, _ = expand(
                X_val,
                registry,
                operator_names,
                max_features=max_features,
                dims=dims,
                max_feature_freq=max_feature_freq,
                max_complexity=max_complexity,
            )
        else:
            val_expanded = None

        if sis_enabled:
            data_sis = sis(
                data_expanded,
                focus_np,
                top_n_sis,
                eps,
                collinearity_threshold=coll_threshold,
                dim_boost=dim_boost,
                dims=current_dims,
                target_dim=target_dimensions,
            )
        else:
            data_sis = data_expanded
        if not isinstance(data_sis, pd.DataFrame):
            raise TypeError("iterative_search 循环内需要 DataFrame 类型")

        # 从验证扩展集中提取与 SIS 结果相同的列
        if val_expanded is not None:
            common_cols = [c for c in data_sis.columns if c in val_expanded.columns]
            val_sis = val_expanded[common_cols]
        else:
            val_sis = None

        r2_list, coef_list, loss_list, _elapsed_list = fit(
            data_sis,
            focus_np,
            device,
            method=fit_method,
            lambda_reg=lambda_reg,
            reg_type=reg_type,
        )

        results = sort_result(
            data_sis.to_numpy(),
            data_sis.columns.to_numpy(),
            r2_list,
            coef_list,
            loss_list,
            top_n_sort,
            complexity_penalty=complexity_penalty,
        )

        # 构建简化名→量纲映射（算子输出量纲优先传播，可覆盖 HybridStrategy 错误量纲）
        name_to_dim = {}
        for col in data_sis.columns:
            c_str = str(col)
            if current_dims and c_str in current_dims:
                name_to_dim[c_str] = current_dims[c_str]
                simplified = _simplify_dims(c_str)
                if simplified != c_str:
                    name_to_dim[simplified] = current_dims[c_str]

        # 为每个结果特征设置父节点 ID（基于精确 token 匹配而非字符串包含）
        for fi in results:
            fi_name = fi.get_name()
            parent_ids: list[int] = []
            raw_tokens = _expr_tokens(fi_name)
            for parent_name, parent_id in parent_fis.items():
                parent_tokens = _expr_tokens(parent_name)
                if parent_tokens.issubset(
                    raw_tokens
                ):  # 父节点 token 全部存在于子节点中
                    parent_ids.append(parent_id)
            if parent_ids:
                fi.set_parent_ids(parent_ids)

        result_dims = []
        for fi in results:
            d = name_to_dim.get(fi.get_name())
            result_dims.append(tuple(d) if d is not None else None)

        tree.add_iteration(results, result_dims)

        # 每轮 checkpoint：保存树 + data_sis + base_features + 量纲
        if ckpt_manager is not None:
            ckpt_manager.save_iteration(
                tree,
                iteration,
                {},
                data_sis=data_sis,
                base_features=new_base,
                current_dims=current_dims,
                extra=ckpt_extra,
            )

        base_features = new_base
        prev_results = results

        # 计算本轮最佳结果在验证集上的 R²
        if (
            val_stop is not None
            and val_sis is not None
            and y_val is not None
            and results
        ):
            _val_simplified_to_raw.clear()  # 重建缓存（迭代间 val_sis 列可能变化）
            best_feat = results[0]
            val_r2 = _compute_val_r2(
                val_sis, y_val, best_feat.get_coef(), best_feat.get_name()
            )
            if val_r2 is not None:
                val_stop.update(val_r2)
                logger.info(
                    f"  Iter {iteration} | Val R²={val_r2:.4f}, "
                    f"best val R²={val_stop.best_val_r2:.4f}"
                )

        mem_mb = psutil.Process().memory_info().rss / 1024**2
        best_name = results[0].get_name() if results else "N/A"
        logger.info(
            f"  Iter {iteration} | Memory: {mem_mb:.0f} MB | "
            f"Features: {len(results)} | Best: {best_name}  R²={tree.best_r2:.4f}"
        )

        if interrupt.stopped or stop_criteria.should_stop(tree, iteration):
            break

    interrupt.restore()
    return tree, data_sis, dict(current_dims) if current_dims else {}, data_expanded
