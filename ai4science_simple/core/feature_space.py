"""特征空间：封装数值张量 + 特征名称列表，提供基础操作.

FeatureSpace 是整个流水线中特征数据的核心容器，
算子通过 apply(space) 接收它，返回扩展后的新 FeatureSpace。

关键能力：
- 特征追加 add_features()
- 列选择 select()
- 无效列剔除 drop_invalid()
- 数值指纹去重 numerical_dedup()
"""

from __future__ import annotations

import pandas as pd
import torch

from core.operators import drop_invalid_cols_mask


class FeatureSpace:
    """特征空间容器.

    Attributes:
        tensor: 形状 (n_samples, n_features) 的 float32 张量.
        names:  长度为 n_features 的特征名称列表.
    """

    def __init__(self, tensor: torch.Tensor, names: list[str]):
        assert tensor.shape[1] == len(names), (
            f"tensor cols {tensor.shape[1]} != names len {len(names)}"
        )
        self.tensor = tensor
        self.names = names

    @classmethod
    def from_dataframe(
        cls, df: pd.DataFrame, device: torch.device | None = None
    ) -> "FeatureSpace":
        """从 DataFrame 构建 FeatureSpace（列名作为特征名）."""
        return cls(
            torch.tensor(df.to_numpy(), dtype=torch.float32, device=device),
            list(df.columns),
        )

    def to_dataframe(self) -> pd.DataFrame:
        """转回 pandas DataFrame（列名保留）."""
        return pd.DataFrame(self.tensor.cpu().numpy(), columns=self.names)

    @property
    def num_features(self) -> int:
        """当前特征数量."""
        return len(self.names)

    def add_features(
        self, new_tensor: torch.Tensor, new_names: list[str]
    ) -> "FeatureSpace":
        """在右侧追加新特征，返回新 FeatureSpace（不修改自身）."""
        return FeatureSpace(
            torch.cat([self.tensor, new_tensor], dim=1),
            self.names + new_names,
        )

    def select(self, indices: list[int]) -> "FeatureSpace":
        """按列索引选择子集，返回新 FeatureSpace."""
        return FeatureSpace(
            self.tensor[:, indices],
            [self.names[i] for i in indices],
        )

    def drop_invalid(self) -> "FeatureSpace":
        """剔除含 NaN 或 inf 的列."""
        mask = drop_invalid_cols_mask(self.tensor)
        idx = mask.nonzero(as_tuple=False).squeeze(1).tolist()
        return self.select(idx)

    def numerical_dedup(
        self, existing_fingerprints: set[int], start: int = 0
    ) -> "FeatureSpace":
        """基于数值指纹去重，与已有指纹库对比.

        start 参数用于跳过已有特征，仅检查新增部分.
        指纹 = hash(round(mean, 12))，与 expansion.py 初始化方式一致.
        """
        keep = list(range(start))
        if start < self.num_features:
            means = self.tensor[:, start:].to(torch.float64).mean(dim=0).cpu().numpy()
            for j, m in enumerate(means):
                fp = hash(round(m, 12))
                if fp not in existing_fingerprints:
                    existing_fingerprints.add(fp)
                    keep.append(start + j)
        return self.select(keep)

    def __repr__(self) -> str:
        return f"FeatureSpace({self.tensor.shape[0]}×{self.num_features})"
