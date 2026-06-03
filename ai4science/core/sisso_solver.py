"""SISSOSolver：完整的 SISSO 符号回归协调器.

封装 FeatureEngineer（梯级扩展）→ SISSelector → SparsifyingOperator → Fit
为单一 fit() 调用，支持实验对比与结果聚合.
"""

import logging
from typing import Any, Literal

import pandas as pd
import torch
from pipeline.display import display_result
from pipeline.expansion import expand, expand_levels
from pipeline.fitting import fit
from pipeline.plotting import plot_result
from pipeline.sis_ana import sis
from pipeline.sorting import sort_result
from pipeline.sparsifying import SparsifyingOperator

from core.dimension import Dimension, dim_is_zero, dim_sub
from core.feature_information import FeatureInformation
from core.operators import OperatorRegistry

logger = logging.getLogger("sisso")


class SISSOSolver:
    """SISSO 顶层求解器.

    Parameters
    ----------
    data : pd.DataFrame — 输入特征
    focus : pd.Series — 目标变量
    operators : list[str] — 使用的算子名列表
    dims : dict — 输入特征的量纲
    target_dimensions : list[float] — 目标量纲
    device : str | torch.device
    """

    def __init__(
        self,
        data: pd.DataFrame,
        focus: pd.Series | pd.DataFrame,
        operators: list[str] | None = None,
        dims: dict[str, Dimension] | None = None,
        target_dimensions: list[float] | None = None,
        device: str | torch.device = "auto",
        registry: OperatorRegistry | None = None,
    ):
        self.data = data
        self.focus = focus.iloc[:, 0] if isinstance(focus, pd.DataFrame) else focus
        self.operators = operators or ["power", "binary"]
        self.dims = dims
        self.target_dimensions = target_dimensions

        if isinstance(device, str):
            if device == "auto":
                self.device = torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                )
            else:
                self.device = torch.device(device)
        else:
            self.device = device

        if registry is None:
            raise ValueError(
                "registry is required. Create one before constructing SISSOSolver:\n"
                "  from operators import register_all\n"
                "  from core.operators import OperatorRegistry\n"
                "  reg = OperatorRegistry(); register_all(reg)"
            )
        self._registry = registry

        # 默认配置：SIS 池增大到 100
        self._sis_top_n = 100
        self._max_n_terms = 3
        self._lambda_reg = 1e-6
        self._expansion_max_levels = 1
        self._collinearity_threshold = 0.0
        self._max_features = -1
        self._max_complexity = -1
        self._dim_mode: Literal["strict", "lenient", "intra_term"] = "strict"
        self._dim_filter = False
        self._min_r2_improvement = 1e-6
        self._reg_type = "ridge"

        self._results: list[FeatureInformation] = []
        self._so_result: dict | None = None

    def set_sis(
        self,
        top_n: int = 100,
        collinearity_threshold: float = 0.0,
        dim_filter: bool = False,
    ):
        self._sis_top_n = top_n
        self._collinearity_threshold = collinearity_threshold
        self._dim_filter = dim_filter
        return self

    def set_sparsifying(
        self,
        max_n_terms: int = 3,
        min_r2_improvement: float = 1e-6,
        dim_mode: Literal["strict", "lenient", "intra_term"] = "strict",
    ):
        self._max_n_terms = max_n_terms
        self._min_r2_improvement = min_r2_improvement
        self._dim_mode = dim_mode
        return self

    def set_expansion(
        self, max_levels: int = 1, max_features: int = -1, max_complexity: int = -1
    ):
        self._expansion_max_levels = max_levels
        self._max_features = max_features
        self._max_complexity = max_complexity
        return self

    def set_fitting(self, lambda_reg: float = 1e-6, reg_type: str = "ridge"):
        self._lambda_reg = lambda_reg
        self._reg_type = reg_type
        return self

    def fit(self) -> dict:
        """执行完整 SISSO 流程."""
        focus_np = self.focus.to_numpy()

        # 1. 特征空间构造
        if self._expansion_max_levels > 1:
            data_exp, current_dims = expand_levels(
                self.data,
                self._registry,
                self.operators,
                max_levels=self._expansion_max_levels,
                max_features=self._max_features,
                dims=self.dims,
                target_dimensions=self.target_dimensions,
                max_complexity=self._max_complexity,
            )
        else:
            data_exp, current_dims = expand(
                self.data,
                self._registry,
                self.operators,
                max_features=self._max_features,
                dims=self.dims,
                target_dimensions=self.target_dimensions,
                max_complexity=self._max_complexity,
            )
        logger.info(f"扩展: {self.data.shape[1]} → {data_exp.shape[1]} 特征")

        # 2. SIS 筛选（池增大到 100）
        sis_kwargs = {}
        if self._dim_filter and self.target_dimensions and current_dims:
            sis_kwargs["dims"] = current_dims
            sis_kwargs["target_dim"] = self.target_dimensions
        if self._collinearity_threshold > 0:
            sis_kwargs["collinearity_threshold"] = self._collinearity_threshold

        data_sis = sis(data_exp, focus_np, self._sis_top_n, 1e-8, **sis_kwargs)
        if not isinstance(data_sis, pd.DataFrame):
            raise TypeError("SISSOSolver 单次搜索使用 DataFrame 路径")
        logger.info(f"SIS: {data_sis.shape[1]} 特征")

        # 3. SO：全局穷举组合搜索（量纲模式由 dim_mode 控制）
        so = SparsifyingOperator(
            max_n_terms=self._max_n_terms,
            min_r2_improvement=self._min_r2_improvement,
            device=self.device,
            dim_mode=self._dim_mode,
        )
        so_kwargs: dict[str, Any] = {"lambda_reg": self._lambda_reg}
        if self.target_dimensions and current_dims:
            so_kwargs["feature_dims"] = current_dims
            so_kwargs["target_dim"] = self.target_dimensions
        so_kwargs["full_features"] = data_exp
        so_result = so.find_sparse_model(data_sis, focus_np, **so_kwargs)

        # 量纲校验：lenient 模式下若选中特征与目标量纲不匹配则给出警告
        if so_result.get("n_params", 0) > 0 and self.target_dimensions and current_dims:
            mismatched = [
                name
                for name in so_result.get("selected", [])
                if name in current_dims
                and not dim_is_zero(dim_sub(current_dims[name], self.target_dimensions))
            ]
            if mismatched:
                logger.warning(
                    f"SO 结果中 {len(mismatched)}/{len(so_result['selected'])} 个特征量纲不匹配目标: "
                    f"{mismatched}. 考虑使用 strict dim_mode 过滤."
                )

        # 4. 单特征对比
        r2_list, coef_list, loss_list, _ = fit(
            data_sis,
            focus_np,
            self.device,
            method="analytical",
            lambda_reg=self._lambda_reg,
            reg_type=self._reg_type,
        )
        single_results = sort_result(
            data_sis.to_numpy(),
            data_sis.columns.to_numpy(),
            r2_list,
            coef_list,
            loss_list,
            min(self._sis_top_n, len(r2_list)),
        )

        self._results = single_results
        self._so_result = so_result

        best_expr = self._format_expression(so_result)

        return {
            "method": "sisso",
            "input_features": self.data.shape[1],
            "expanded_features": data_exp.shape[1],
            "sis_features": data_sis.shape[1],
            "so_result": so_result,
            "single_results": single_results,
            "best_expression": best_expr,
            "best_r2": so_result.get("r2", -1e9),
            "best_loss": so_result.get("loss", float("inf")),
        }

    @staticmethod
    def _format_expression(so_result: dict) -> str:
        if not so_result.get("selected"):
            return "（无有效组合）"
        coef = so_result["coef"]
        selected = so_result["selected"]
        n_params = so_result.get("n_params", len(selected) + 1)
        bias = coef[-1]
        terms: list[str] = []
        for i in range(n_params - 1):
            coef_val = coef[i]
            if coef_val >= 0:
                terms.append(f"{coef_val:.6f}*{selected[i]}")
            else:
                terms.append(f"-{abs(coef_val):.6f}*{selected[i]}")
        expr = " + ".join(terms)
        if bias >= 0:
            expr += f" + {bias:.6f}"
        else:
            expr += f" - {abs(bias):.6f}"
        return expr

    def display(self, top_n: int = 10, output_dir: str = "."):
        display_result(self._results, min(top_n, len(self._results)), output_dir)
        if self._so_result:
            logger.info(
                f"\n=== SO 多 term 模型 ===\n"
                f"  表达式: {self._format_expression(self._so_result)}\n"
                f"  R²={self._so_result['r2']:.6f}, "
                f"Loss={self._so_result['loss']:.6f}\n"
                f"  选择特征: {self._so_result['selected']}\n"
                f"  SO 耗时: {self._so_result.get('elapsed', 0) * 1000:.1f}ms"
            )

    def plot(self, output_dir: str = "."):
        if self._so_result and self._results:
            plot_result(self._results[0], self.focus.to_frame(), output_dir)
