"""Pydantic 配置模型：从 YAML 加载并校验所有实验参数.

支持默认值、类型校验、嵌套结构。缺失字段自动使用默认值。
"""

import yaml
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    """数据路径配置."""

    data_path: str = "data/data.csv"  # 特征数据 CSV（列为特征，行为样本）
    focus_path: str = "data/focus.csv"  # 目标变量 CSV（单列 q）


class ExpansionConfig(BaseModel):
    """特征扩展配置."""

    operators: list[str] = Field(default_factory=lambda: ["power", "binary"])
    max_features: int = 1_000_000  # 扩展后特征总数上限（爆炸守卫）
    max_order: int = 0  # 0=算子逐轮扩展, >0=组合展开阶数
    dim_tolerance: float = 1.0  # 量纲过滤 L∞ 容差（-1=关闭过滤）


class SisConfig(BaseModel):
    """SIS 筛选配置."""

    enabled: bool = True  # True=执行 SIS 筛选, False=跳过
    top_n: int = 500  # 保留的 top 特征数（按 |Pearson| 降序）
    collinearity_threshold: float = (
        0.0  # 共线性剔除阈值：0=关闭, >0 时剔除相关性超过此值的冗余特征
    )


class FittingConfig(BaseModel):
    """系数拟合配置."""

    lambda_reg: float = 0.01  # 正则化强度（用于 XTX + λI）
    method: str = "analytical"  # "analytical"=闭式解, "neural"=Adam
    neural_epochs: int = 200  # neural 模式训练轮数
    neural_batch: int = 128  # neural 模式 batch size
    neural_lr: float = 0.1  # neural 模式 Adam 学习率


class SparsifyingConfig(BaseModel):
    """SO 稀疏优化配置."""

    enabled: bool = True  # 是否在 SIS→fit→sort 后执行 SO
    max_n_terms: int = 3  # 最多项数（含常数项）
    min_r2_improvement: float = 0.0001  # 新增一项要求的最小 R² 提升，低于则回退


class IterativeConfig(BaseModel):
    """迭代搜索配置."""

    enabled: bool = True  # True=启用多轮 expand→SIS→fit→sort 循环
    max_iterations: int = 15  # 最多迭代轮数
    min_rounds: int = 3  # 最低轮次：在此之前只检查 R² 阈值，不因停滞终止
    r2_threshold: float = 0.95  # 目标 R²，达到即收敛停止
    sliding_window: int = 3  # 判定"提升不足"的窗口大小（连续 N 轮）
    min_improvement: float = 0.005  # sliding_window 轮总提升低于此值则停止
    top_n_expand_next: int = 30  # 每轮取 top N 个特征作为下轮 base
    sis_top_n: int = 500  # 每轮 SIS 保留的特征数


class Config(BaseModel):
    """顶层配置：聚合所有子配置."""

    seed: int = 42  # 全局随机种子
    data: DataConfig = DataConfig()
    expansion: ExpansionConfig = ExpansionConfig()
    sis: SisConfig = SisConfig()
    fitting: FittingConfig = FittingConfig()
    sparsifying: SparsifyingConfig = SparsifyingConfig()
    iterative: IterativeConfig = IterativeConfig()


def load_config(path: str) -> Config:
    """从 YAML 文件加载配置，缺失字段使用 Pydantic 默认值.

    Args:
        path: YAML 配置文件路径.

    Returns:
        校验后的 Config 对象.
    """
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(**raw.get("defaults", raw))
