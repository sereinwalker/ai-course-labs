"""配置校验：Pydantic 模型 + YAML loader"""

from copy import deepcopy
from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    ValidationError,
    field_validator,
)


class DataConfig(BaseModel):
    data_path: str
    focus_path: str
    sample_rows: int = -1  # -1 = 全量


class DataSplitConfig(BaseModel):
    train_ratio: float = Field(default=0.7, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)


class ExpansionConfig(BaseModel):
    operators: list[str] = Field(min_length=1)
    max_features: int = Field(gt=0)
    max_levels: int = Field(default=1, ge=1)  # 梯级递归层数
    max_feature_freq: int = Field(default=-1, ge=-1)  # -1=禁用, >=0 频率惩罚上限
    max_complexity: int = Field(default=-1, ge=-1)  # -1=禁用; >0 丢弃结构复杂度超限特征


class SisConfig(BaseModel):
    enabled: StrictBool
    top_n: int = Field(gt=0)
    epsilon: float = Field(gt=0.0)
    dim_boost: float = Field(
        default=1.0, ge=1.0
    )  # 无量纲特征相关性权重（>1 给优势但不排除非无量纲）
    collinearity_threshold: float = Field(default=0.0, ge=0.0, lt=1.0)  # 共线性过滤阈值


class AnalyticalConfig(BaseModel):
    lambda_reg: float = Field(gt=0.0)


class NeuralConfig(BaseModel):
    num_epochs: StrictInt = Field(gt=0)
    batch_size: StrictInt = Field(gt=0)
    lr: float = Field(gt=0.0)
    generator_seed: StrictInt


class FittingConfig(BaseModel):
    method: Literal["analytical", "neural", "both"]
    reg_type: Literal["ridge", "lasso"] = "ridge"
    complexity_penalty: float = Field(default=1.0, ge=0.0)  # BIC 复杂度惩罚权重
    analytical: AnalyticalConfig = AnalyticalConfig(lambda_reg=1e-6)
    neural: NeuralConfig


class IterativeSearchConfig(BaseModel):
    enabled: StrictBool
    max_iterations: StrictInt = Field(default=50, gt=0)
    sliding_window: StrictInt = Field(default=10, gt=0)
    min_improvement: float = Field(default=1e-6, ge=0.0)
    r2_threshold: float = Field(default=0.99, gt=0.0, le=1.0)
    expand_next_strategy: Literal["append", "replace", "hybrid"] = "append"
    top_n_expand_next: int = Field(default=5, gt=0)


class SparsifyingConfig(BaseModel):
    enabled: StrictBool = True
    max_n_terms: int = Field(default=3, gt=0)
    min_r2_improvement: float = Field(default=1e-6, ge=0.0)
    dim_mode: Literal["strict", "lenient", "intra_term"] = "strict"
    n_select: int = Field(default=15, gt=0)  # 残差驱动筛选每轮最多新增候选数


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]


# 量纲维度: [质量, 长度, 时间, 电流, 温度, 物质的量, 发光强度]
DIMENSION_SIZE = 7


class ProfileConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device: Literal["auto", "cpu", "cuda"] = (
        "auto"  # auto 在 main.py 中解析为 cuda if available else cpu
    )
    deterministic: StrictBool = True  # cudnn deterministic（保证可重复性，影响性能）
    cudnn_benchmark: StrictBool = False  # cudnn auto-tuner（True 提升 GPU 吞吐）
    num_threads: StrictInt = Field(default=0, ge=0)  # torch 线程数; 0=auto
    seed: StrictInt = Field(default=42, ge=0)
    data: DataConfig
    data_split: DataSplitConfig = DataSplitConfig()
    expansion: ExpansionConfig
    sis: SisConfig
    fitting: FittingConfig
    iterative_search: IterativeSearchConfig
    sparsifying: SparsifyingConfig = SparsifyingConfig()
    logging: LoggingConfig
    dimensions: dict[str, list[float]]
    target_dimensions: list[float] | None = None

    @field_validator("dimensions")
    @classmethod
    def _check_dimensions(cls, v: dict[str, list[float]]) -> dict[str, list[float]]:
        from math import isinf, isnan

        for key, vec in v.items():
            if len(vec) != DIMENSION_SIZE:
                raise ValueError(
                    f"量纲 '{key}' 长度应为 {DIMENSION_SIZE}，收到 {len(vec)}"
                )
            for x in vec:
                if isnan(x) or isinf(x):
                    raise ValueError(f"量纲 '{key}' 中的值必须是有限数值，收到 {x}")
        return v

    @field_validator("target_dimensions")
    @classmethod
    def _check_target_dimensions(cls, v: list[float] | None) -> list[float] | None:
        if v is None:
            return v
        from math import isinf, isnan

        if len(v) != DIMENSION_SIZE:
            raise ValueError(f"目标量纲长度应为 {DIMENSION_SIZE}，收到 {len(v)}")
        for x in v:
            if isnan(x) or isinf(x):
                raise ValueError(f"目标量纲中的值必须是有限数值，收到 {x}")
        return v


def deep_merge(base: dict, patch: dict) -> dict:
    """递归合并两个字典（patch 覆盖 base），返回新字典."""
    result = deepcopy(base)
    for k, v in patch.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = deepcopy(v)
    return result


def load_config(
    config_path: str = "configs.yaml",
    profile: str = "local",
    overrides: dict | None = None,
) -> dict:
    """加载并校验 YAML 配置，返回指定 profile 的字典."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"未找到配置文件: {path.resolve()}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise TypeError("配置文件必须是 YAML 字典")

    defaults = raw.get("defaults", {})
    if profile not in raw:
        raise KeyError(
            f"配置中缺少 profile: {profile} (可用: {[k for k in raw if k != 'defaults']})"
        )

    # 合并 defaults + profile
    cfg = deepcopy(defaults)
    profile_cfg = raw[profile]

    cfg = deep_merge(cfg, profile_cfg)

    if overrides:
        cfg = deep_merge(cfg, overrides)

    try:
        validated = ProfileConfig.model_validate(cfg)
    except ValidationError as e:
        raise ValueError(f"配置校验失败:\n{e}") from e

    return validated.model_dump()
