"""迭代搜索主循环 + 演化树存储.

模块：
1. expand_next — 根据上一轮结果引导下一次特征扩展（§9.6.4）
2. check_stop  — 迭代终止策略（5 种条件，量纲正确守卫）
3. ResultTree  — 演化树存储每轮结果及父子关系

设计参考 (§9.6.4):
- HybridStrategy: 每轮重置到原始特征再追加 Top-N，控制 base 大小
- 字符串包含父节点匹配: 父表达式是子表达式的子串 ⇔ 由父演化而来
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass

import pandas as pd
import sympy as sp
from core.operators import OperatorRegistry
from core.timer import Timer
from tqdm import tqdm

from pipeline.coefficients_fitting import fit
from pipeline.expansion import expand
from pipeline.result_sorting import sort_result
from pipeline.sis_ana import sis

logger = logging.getLogger("sisso_simple")

# ─── 辅助函数 ─────────────────────────────────────────────────────────────


def expand_next(
    top_results: list,
    top_n_expand_next: int,
    data_sis: pd.DataFrame,
    base_df: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """根据上一轮 top 特征选择下一轮扩展的基础特征集.

    从 SIS 结果中取 top_n_expand_next 个特征所在列，
    作为下轮 expand 的输入。

    当传入 base_df 时，自动过滤已在 base 中的表达式，
    避免同表达式跨轮重复添加（§9.6.4："需注意扩充后的表达式重复问题"）。
    """
    top_names = [r.expression for r in top_results[:top_n_expand_next]]
    if base_df is not None:
        existing = set(base_df.columns)
        top_names = [n for n in top_names if n not in existing]
    available = [c for c in top_names if c in data_sis.columns]
    if not available:
        return None
    return data_sis[available]


def check_stop(
    best_r2: float,
    r2_threshold: float,
    best_r2_history: list[float],
    sliding_window: int,
    min_improvement: float,
    iteration: int,
    max_iterations: int,
    *,
    min_rounds: int = 3,
    best_expr_history: list[str] | None = None,
    best_dim_distance: float = 0.0,
    dim_correct_best_r2: float | None = None,
    dim_correct_r2_history: list[float] | None = None,
    dim_tolerance: float = 0.0,
) -> tuple[bool, str]:
    """检查是否满足任一终止条件.

    在 min_rounds 轮之前仅检查 R² 阈值和 max_iterations，
    给搜索足够轮次积累表达式复杂度。

    dim_tolerance 与扩展阶段的量纲容差保持一致，
    避免"扩展通过但停止不认"的不一致（扩展用 tolerance=1.0 放行，
    停止却要求 dim_distance==0 过于严格）。

    条件（任一满足即停止）:
    1. 量纲可接受的表达式 R² 达到 r2_threshold.
    2. R²>0.9 且量纲可接受、连续 2 轮表达式相同 → 收敛.
    3. R²>0.9 且量纲可接受、连续 2 轮提升均不足 → 早期收敛.
    4. sliding_window 轮量纲可接受 R² 无提升 → 停滞.
    5. 达到 max_iterations.
    """
    # 条件 1: 量纲可接受的 R² 达到阈值
    r2_for_threshold = (
        dim_correct_best_r2 if dim_correct_best_r2 is not None else best_r2
    )
    if r2_for_threshold >= r2_threshold:
        return True, f"R²={r2_for_threshold:.4f} ≥ {r2_threshold} (量纲可接受)"

    # min_rounds 内只检查 R² 阈值，不检查收敛
    if iteration <= min_rounds:
        return False, ""

    # 与扩展阶段同一容差标准：dim_distance ≤ tolerance 即认为量纲可接受
    is_dim_ok = best_dim_distance <= dim_tolerance

    # 以下条件（2-5）仅在量纲可接受的表达式上触发，
    # 避免量纲错误但 R² 虚高的表达式误导停止决策。
    if not is_dim_ok:
        if iteration >= max_iterations:
            return (
                True,
                f"达到最大迭代次数 {max_iterations}（最佳表达式量纲偏差 {best_dim_distance:.2f} > {dim_tolerance}）",
            )
        return False, ""

    # 条件 2: 连续 2 轮相同表达式 → 收敛（R²>0.9 即可触发）
    if best_r2 > 0.9 and best_expr_history is not None and len(best_expr_history) >= 2:
        if best_expr_history[-1] == best_expr_history[-2]:
            return True, f"量纲正确 + 表达式收敛: {best_expr_history[-1]}"

    # 条件 3: 连续 2 轮 R² 提升均不足 → 早期收敛
    if best_r2 > 0.9 and len(best_r2_history) >= 3:
        imp_last = best_r2_history[-1] - best_r2_history[-2]
        imp_prev = best_r2_history[-2] - best_r2_history[-3]
        if imp_last < min_improvement and imp_prev < min_improvement:
            return (
                True,
                f"量纲正确 + 连续 2 轮 R² 提升 {imp_last:.4f}/{imp_prev:.4f} 均 < {min_improvement}",
            )

    # 条件 4: sliding_window 轮量纲正确 R² 无提升 → 停滞
    r2_hist = (
        dim_correct_r2_history
        if dim_correct_r2_history is not None
        else best_r2_history
    )
    if best_r2 > 0.5 and len(r2_hist) >= sliding_window + 1:
        # 检测"最近 N 轮"的平台期：最后 sliding_window 轮的总提升 < min_improvement
        # 避免原逻辑与初始轮对比导致永远测不出平台期的问题
        recent = r2_hist[-sliding_window:]
        total_imp = recent[-1] - recent[0]
        if total_imp < min_improvement:
            return (
                True,
                f"量纲正确: 近 {sliding_window} 轮 R² 总提升 {total_imp:.4f} < {min_improvement}",
            )

    if iteration >= max_iterations:
        return True, f"达到最大迭代次数 {max_iterations}"
    return False, ""


# ─── 主循环 ────────────────────────────────────────────────────────────────


def iterative_search(
    data: pd.DataFrame,
    focus: pd.DataFrame,
    cfg,
    registry: OperatorRegistry,
    device,
    output_dir: str | None = None,
) -> tuple[list, pd.DataFrame | None, pd.DataFrame, ResultTree]:
    """迭代搜索主循环：多轮 expand→SIS→fit→sort→expand_next.

    每轮从上一轮 top 特征出发再次扩展，
    实现渐进式符号空间探索。

    终止条件（任一满足即停止）:
    - R² 达到 r2_threshold.
    - sliding_window 轮内总提升小于 min_improvement.
    - 达到 max_iterations.
    - 无可用的下轮特征.

    Returns:
        (top_results, last_full_expanded, last_sis, result_tree).
    """
    y = focus.to_numpy()
    max_features = cfg.expansion.max_features
    lambda_reg = cfg.fitting.lambda_reg
    ic = cfg.iterative

    best_r2_history: list[float] = []
    best_expr_history: list[str] = []
    dim_correct_r2_history: list[float] = []  # 量纲正确表达式的 R² 历史（用于停止判断）
    last_full_expanded = None
    total_timer = Timer()

    # 增量合并 SIS 输出（代替 sis_pool list + 尾部 concat，减少内存）
    combined_sis = pd.DataFrame()
    combined_sis_seen: set[str] = set()

    result_tree = ResultTree()
    base_df = data
    parent_candidates: dict[
        str, str
    ] = {}  # {raw_expr: raw_expr}, 上一轮 top 表达式作为本轮父候选

    pbar = tqdm(total=ic.max_iterations, desc="迭代搜索", unit="轮", ncols=80)
    for iteration in range(1, ic.max_iterations + 1):
        logger.info(f"\n{'=' * 50}")
        logger.info(f"第 {iteration} 轮迭代")
        iter_timer = Timer()

        # 算子扩展：min_rounds 前不设量纲过滤，之后按配置容差开启
        dt = -1.0 if iteration <= ic.min_rounds else cfg.expansion.dim_tolerance
        data_expanded = expand(
            base_df,
            registry,
            cfg.expansion.operators,
            max_features=max_features,
            device=device,
            dim_tolerance=dt,
        )
        if data_expanded.shape[1] == 0:
            logger.info("  无新特征，停止")
            pbar.close()
            break
        last_full_expanded = data_expanded

        # SIS 筛选：全轮保持 sis_top_n 个候选
        data_sis = sis(
            data_expanded,
            y,
            ic.sis_top_n,
            collinearity_threshold=cfg.sis.collinearity_threshold,
        )
        # 增量合并 SIS（避免尾部全量 concat + duplicated，减少内存峰值）
        new_sis_cols = [c for c in data_sis.columns if c not in combined_sis_seen]
        if new_sis_cols:
            combined_sis = pd.concat([combined_sis, data_sis[new_sis_cols]], axis=1)
            combined_sis_seen.update(new_sis_cols)
        logger.info(f"  SIS: {data_expanded.shape[1]} → {data_sis.shape[1]} 特征")

        # 系数拟合
        r2_list, coef_list, loss_list, _ = fit(
            data_sis,
            y,
            device,
            lambda_reg,
            method=cfg.fitting.method,
            neural_epochs=cfg.fitting.neural_epochs,
            neural_batch=cfg.fitting.neural_batch,
            neural_lr=cfg.fitting.neural_lr,
        )

        # 排序取 top
        n_top = max(ic.top_n_expand_next, 10)
        top_results = sort_result(
            data_sis.columns.to_numpy(),
            r2_list,
            coef_list,
            loss_list,
            n_top,
        )

        best = top_results[0]
        best_r2_history.append(best.r2)
        best_expr_history.append(best.simplified)

        # 跟踪量纲正确表达式的 R²（用于停止判断，避免量纲错误的 R² 虚高导致误停）
        dim_tol = cfg.expansion.dim_tolerance
        dim_correct_this_round = [r for r in top_results if r.dim_distance <= dim_tol]
        dim_best_r2 = (
            max(d.r2 for d in dim_correct_this_round) if dim_correct_this_round else 0.0
        )
        dim_correct_r2_history.append(dim_best_r2)

        c1, *rest = best.coefficients
        b = rest[0] if rest else 0.0
        logger.info(
            f"  最佳: R²={best.r2:.6f}  q = {c1:.6f}*({best.simplified}) + {b:.6f}"
        )
        if dim_correct_this_round:
            logger.info(
                f"  量纲正确最佳: R²={dim_best_r2:.6f}  ({dim_correct_this_round[0].simplified})"
            )
        logger.info(f"  耗时: {iter_timer.stop():.3f}s")

        # 更新进度条（显示整体 R² + 量纲正确 R²）
        pbar.update(1)
        dim_str = (
            f" |DimOK={dim_best_r2:.4f}"
            if dim_best_r2 > 0 and dim_best_r2 < best.r2
            else ""
        )
        pbar.set_description(f"迭代搜索 (R²={best.r2:.4f}{dim_str})")

        # 存入演化树（字符串包含匹配: 父表达式 ∈ 子表达式 ⇔ 父子关系）
        result_tree.add_iteration(top_results, iteration, parent_candidates)

        # ── 终止判断 ──────────────────────────────────────────────────────
        should_stop, reason = check_stop(
            best.r2,
            ic.r2_threshold,
            best_r2_history,
            ic.sliding_window,
            ic.min_improvement,
            iteration,
            ic.max_iterations,
            min_rounds=ic.min_rounds,
            best_expr_history=best_expr_history,
            best_dim_distance=best.dim_distance,
            dim_correct_best_r2=dim_best_r2 if dim_best_r2 > 0 else None,
            dim_correct_r2_history=dim_correct_r2_history,
            dim_tolerance=cfg.expansion.dim_tolerance,
        )
        if should_stop:
            logger.info(f"  ✓ 停止: {reason}")
            pbar.close()
            break

        # 准备下一轮 base：原始特征 + top 表达式（自动去重）
        next_base = expand_next(
            top_results, ic.top_n_expand_next, data_sis, base_df=base_df
        )
        if next_base is None:
            logger.info("  无可用特征进入下一轮，停止")
            pbar.close()
            break
        # 用 next_base 的列名更新父候选（供下一轮 add_iteration 做字符串包含匹配）
        parent_candidates = {col: col for col in next_base.columns}
        base_df = pd.concat([data, next_base], axis=1)

    pbar.close()
    elapsed = total_timer.stop()
    logger.info(f"\n迭代结束, 共 {iteration} 轮, 总耗时 {elapsed:.3f}s")

    # 结束时保存完整演化树（仅一次，代替每轮写盘）
    if output_dir:
        tree_path = os.path.join(output_dir, "evolution_tree_final.json")
        with open(tree_path, "w", encoding="utf-8") as f:
            json.dump(result_tree.to_dict(), f, indent=2, ensure_ascii=False)

    result_tree.log_summary()

    return result_tree.top_k(50), last_full_expanded, combined_sis, result_tree


# ─── 迭代演化树 ─────────────────────────────────────────────────────────


@dataclass
class ResultNode:
    """表达式节点，记录一个表达式的迭代上下文.

    字段名与 FeatureInfo 兼容（rank / r2 / coefficients / loss），
    可直接传入 display_result() 和 plot_result().
    """

    expression: str
    simplified: str
    r2: float
    coefficients: list[float]
    loss: float
    dim_distance: float = 0.0  # 量纲 L∞ 距离
    rank: int = 0  # 本轮排名（top_k() 时更新为全局排名）
    iteration: int = 0
    parent_expressions: tuple[str, ...] = ()

    def get_formula(self) -> str:
        c1, *rest = self.coefficients
        b = rest[0] if rest else 0.0
        return f"{c1:.6f}*({self.simplified}) + {b:.6f}"


class ResultTree:
    """迭代结果树：按轮次存储表达式，可查询全局 Top-K 和演化路径."""

    def __init__(self):
        self._iterations: list[list[ResultNode]] = []
        self._all_nodes: list[ResultNode] = []
        self._seen: set[str] = set()

    def add_iteration(
        self,
        results: list,
        iteration: int,
        parent_expressions: dict | list | None = None,
    ) -> list[ResultNode]:
        """存入一轮结果到演化树.

        parent_expressions 支持两种模式:
        - list[str]:          所有节点共享同一组父表达式（向后兼容）
        - dict:               父表达式字典，keys 为原始表达式字符串，
                              子表达式通过字符串包含匹配查找父（子串 ∈ 子表达式 ⇔ 父子关系）
        """
        use_parent_map = isinstance(parent_expressions, dict)
        shared_parents = (
            tuple(parent_expressions)
            if isinstance(parent_expressions, (list, tuple))
            else ()
        )

        nodes = []
        for rank, r in enumerate(results):
            if r.expression not in self._seen:
                self._seen.add(r.expression)

                # 字符串包含匹配：父 ∈ 子 ⇔ 有演化关系
                if use_parent_map:
                    actual_parents = tuple(
                        p for p in parent_expressions if p in r.expression
                    )
                else:
                    actual_parents = shared_parents

                node = ResultNode(
                    expression=r.expression,
                    simplified=r.simplified,
                    r2=r.r2,
                    coefficients=r.coefficients,
                    loss=r.loss,
                    dim_distance=getattr(r, "dim_distance", 0.0),
                    rank=rank + 1,
                    iteration=iteration,
                    parent_expressions=actual_parents,
                )
                self._all_nodes.append(node)
                nodes.append(node)
        self._iterations.append(nodes)
        return nodes

    def get_iteration(self, iteration: int) -> list[ResultNode]:
        idx = iteration - 1
        return self._iterations[idx] if 0 <= idx < len(self._iterations) else []

    def top_k(self, k: int = 50) -> list[ResultNode]:
        """全局 top-K（按 R² 降序），同时更新 rank."""
        sorted_nodes = sorted(self._all_nodes, key=lambda n: n.r2, reverse=True)[:k]
        for i, n in enumerate(sorted_nodes):
            n.rank = i + 1
        return sorted_nodes

    def _build_evolution_tree(
        self, node: ResultNode, visited: set[str] | None = None
    ) -> dict:
        """递归构建从节点到初始特征的完整演化树.

        以 node 为根，沿 parent_expressions 向上回溯所有分支，
        直到叶节点（无父表达式 / 原始特征）。

        Args:
            node: 当前节点（以最佳表达式为根递归调用）.
            visited: 已访问的表达式集合，防止循环引用.

        Returns:
            嵌套 dict，每层含 expression / simplified / r2 / iteration，
            如有父节点则含 parents: [...]（递归结构）.
        """
        if visited is None:
            visited = set()
        # 环检测（安全兜底，不应发生）
        if node.expression in visited:
            return {"expression": node.expression, "r2": node.r2, "cycle": True}
        visited.add(node.expression)

        result = {
            "expression": node.expression,
            "simplified": node.simplified,
            "r2": node.r2,
            "iteration": node.iteration,
        }

        if node.parent_expressions:
            parents = []
            for parent_expr in node.parent_expressions:
                parent_node = next(
                    (n for n in self._all_nodes if n.expression == parent_expr),
                    None,
                )
                if parent_node:
                    parents.append(
                        self._build_evolution_tree(parent_node, visited.copy())
                    )
                else:
                    # 父表达式不在树中（原始特征或未被 top-N 收录）
                    parents.append({"expression": parent_expr, "in_tree": False})
            result["parents"] = parents
        elif node.iteration == 1:
            # 第 1 轮表达式由原始特征经算子生成，无父节点
            result["from_base"] = True

        return result

    def to_dict(self) -> dict:
        """序列化为 JSON 可存储的 dict（含完整演化树）."""
        best = self.top_k(1)[0] if self._all_nodes else None
        return {
            "n_iterations": self.n_iterations,
            "total_expressions": self.total_count(),
            "best_r2": best.r2 if best else None,
            "best_expression": best.expression if best else None,
            "iterations": [
                {
                    "iteration": it + 1,
                    "nodes": [
                        {
                            "expression": n.expression,
                            "simplified": n.simplified,
                            "r2": n.r2,
                            "coefficients": n.coefficients,
                            "loss": n.loss,
                            "dim_distance": n.dim_distance,
                            "rank": n.rank,
                            "parent_expressions": list(n.parent_expressions),
                        }
                        for n in nodes
                    ],
                }
                for it, nodes in enumerate(self._iterations)
            ],
            "evolution_tree": (self._build_evolution_tree(best) if best else None),
        }

    def total_count(self) -> int:
        return len(self._all_nodes)

    @property
    def n_iterations(self) -> int:
        return len(self._iterations)

    def log_summary(self):
        if not self._all_nodes:
            return
        best = self.top_k(1)[0]  # 按 R² 取全局最佳
        logger.info("\n=== 迭代演化摘要 ===")
        logger.info(f"总轮次: {self.n_iterations}, 去重表达式: {self.total_count()}")
        logger.info(
            f"全局最佳 (第 {best.iteration} 轮): R²={best.r2:.6f}  {best.simplified}"
        )
        for it in range(1, self.n_iterations + 1):
            nodes = self.get_iteration(it)
            if nodes:
                top = max(nodes, key=lambda n: n.r2)
                logger.info(f"  第 {it} 轮最佳: R²={top.r2:.6f}  {top.simplified}")
        if best.parent_expressions:
            logger.info("最佳表达式演化树:")
            _log_tree(self._build_evolution_tree(best), depth=0)


def _log_tree(node: dict, depth: int = 0, is_last: bool = True):
    """递归打印演化树：父表达式子树 + 新生因子叶子节点."""
    branch = "" if depth == 0 else ("└─ " if is_last else "├─ ")
    prefix = "  " * depth + branch if depth > 0 else ""
    raw = node.get("expression", "")
    simplified = node.get("simplified", "")
    r2_str = f"  R²={node['r2']:.4f}" if "r2" in node else ""
    indent = "  " * (depth + 1)

    logger.info(f"{prefix}{raw}{r2_str}")
    if raw != simplified:
        logger.info(f"{indent}→ {simplified}")

    if node.get("from_base"):
        logger.info(f"{indent}← 原始特征经算子生成")
        return

    parents = node.get("parents", [])

    # 收集所有显示项：父子树 + 新生因子
    children = [(p, "parent") for p in parents]
    if parents and simplified:
        try:
            # SymPy 代数因子分解（无字符串解析）
            child_expr = sp.sympify(simplified, evaluate=False)
            child_factors = sp.Mul.make_args(child_expr)
            parent_vars = {
                p.get("simplified", ""): sp.sympify(p.get("simplified", "")).atoms(
                    sp.Symbol
                )
                for p in parents
            }
            for cf in child_factors:
                cf_vars = cf.atoms(sp.Symbol)
                cf_str = sp.sstr(cf)
                # 新生判定：该因子引入父表达式不存在的变量
                novel = all(
                    not cf_vars.issubset(pv) or len(cf_vars) == 0
                    for pv in parent_vars.values()
                )
                # 除非该因子字符串正好包含在父简化表达式中（如 gam ∈ sqrt(gam*omeg)）
                inherited_by_str = any(
                    cf_str in ps or ps in cf_str for ps in parent_vars
                )
                if novel and not inherited_by_str:
                    children.append((cf_str, "new"))
        except Exception:
            pass

    for idx, (item, kind) in enumerate(children):
        last = idx == len(children) - 1
        if kind == "parent":
            _log_tree(item, depth + 1, is_last=last)
        else:
            nf_branch = "└─ " if last else "├─ "
            nf_prefix = "  " * (depth + 1) + nf_branch
            logger.info(f"{nf_prefix}{item}  ← 本轮新生")
