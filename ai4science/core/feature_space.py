"""张量存储 + 列名元数据，替代 DataFrame 在 pipeline 中传递以实现零拷贝."""

from __future__ import annotations

import pandas as pd
import torch

from core.dimension import Dimension


class FeatureSpace:
    """基于 torch.Tensor 的特征空间容器，携带列名和量纲信息.

    N: 样本数, M: 特征数.
    """

    def __init__(
        self,
        tensor: torch.Tensor,
        names: list[str],
        dims: dict[str, Dimension] | None = None,
    ):
        if tensor.ndim != 2:
            raise ValueError(f"FeatureSpace 需要 2D 张量，收到 {tensor.ndim}D")
        if tensor.shape[1] != len(names):
            raise ValueError(f"列数 ({tensor.shape[1]}) 与名称数 ({len(names)}) 不匹配")
        self.tensor = tensor
        self.names = list(names)
        self.dims = dict(dims) if dims else {}

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        dims: dict[str, Dimension] | None = None,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ) -> FeatureSpace:
        tensor = torch.tensor(df.to_numpy(dtype=float), device=device, dtype=dtype)
        return cls(tensor, list(df.columns), dims)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.tensor.cpu().numpy(), columns=self.names)

    @property
    def num_features(self) -> int:
        return self.tensor.shape[1]

    @property
    def shape(self):
        """兼容 DataFrame.shape，返回 (N, M) 元组."""
        return self.tensor.shape

    @property
    def num_samples(self) -> int:
        return self.tensor.shape[0]

    def get_column(self, name: str) -> torch.Tensor:
        idx = self.names.index(name)
        return self.tensor[:, idx]

    def select(self, indices: list[int]) -> FeatureSpace:
        """按列索引选取子集."""
        names = [self.names[i] for i in indices]
        dims = {n: self.dims[n] for n in names if n in self.dims}
        return FeatureSpace(self.tensor[:, indices].contiguous(), names, dims)

    def select_by_name(self, names: list[str]) -> FeatureSpace:
        indices = [self.names.index(n) for n in names]
        return self.select(indices)

    def add_features(
        self,
        new_tensor: torch.Tensor,
        new_names: list[str],
        new_dims: dict[str, Dimension] | None = None,
    ) -> FeatureSpace:
        """拼接新特征到当前空间，返回新 FeatureSpace."""
        combined = torch.cat([self.tensor, new_tensor], dim=1)
        all_names = self.names + list(new_names)
        all_dims = {**self.dims, **(new_dims or {})}
        return FeatureSpace(combined, all_names, all_dims)

    def drop_nan_inf(self) -> FeatureSpace:
        """移除包含 NaN 或 Inf 的列."""
        valid = ~(
            torch.isnan(self.tensor).any(dim=0) | torch.isinf(self.tensor).any(dim=0)
        )
        return self.select(valid.nonzero(as_tuple=False).squeeze(1).tolist())

    def __repr__(self) -> str:
        return f"FeatureSpace({self.num_samples}×{self.num_features}, names={self.names[:5]}{'...' if len(self.names) > 5 else ''})"
