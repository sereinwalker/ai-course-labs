"""数学函数算子：log, exp, 三角函数 — FeatureSpace 版.

量纲约束：仅无量纲变量可取 log/exp/sin/cos.
"""

import torch
from core.dimension import dim_is_zero
from core.feature_space import FeatureSpace
from core.operators import BaseOperator, drop_invalid_cols_mask


class LogOperator(BaseOperator):
    name = "log"

    def apply(self, space: FeatureSpace, dims=None) -> FeatureSpace:
        new_tensors = []
        new_names = []
        new_dims = {}

        for i, col in enumerate(space.names):
            vals = space.tensor[:, i]
            if space.dims:
                if col not in space.dims or not dim_is_zero(space.dims[col]):
                    continue
            if (vals <= 0).any():
                continue
            new_tensors.append(torch.log(vals))
            new_names.append(f"ln({col})")
            # ln 结果无量纲
            new_dims[f"ln({col})"] = [0.0] * 7

        if not new_tensors:
            return space

        new_data = torch.stack(new_tensors, dim=1)
        result = space.add_features(new_data, new_names, new_dims)
        mask = drop_invalid_cols_mask(result.tensor)
        return result.select(mask.nonzero(as_tuple=False).squeeze(1).tolist())

    def complexity_estimate(self, n_input_features):
        return n_input_features


class ExpOperator(BaseOperator):
    name = "exp"

    def apply(self, space: FeatureSpace, dims=None) -> FeatureSpace:
        new_tensors = []
        new_names = []
        new_dims = {}

        for i, col in enumerate(space.names):
            vals = space.tensor[:, i]
            if space.dims:
                if col not in space.dims or not dim_is_zero(space.dims[col]):
                    continue
            new_tensors.append(torch.exp(vals))
            new_names.append(f"exp({col})")
            new_dims[f"exp({col})"] = [0.0] * 7

        if not new_tensors:
            return space

        new_data = torch.stack(new_tensors, dim=1)
        result = space.add_features(new_data, new_names, new_dims)
        mask = drop_invalid_cols_mask(result.tensor)
        return result.select(mask.nonzero(as_tuple=False).squeeze(1).tolist())

    def complexity_estimate(self, n_input_features):
        return n_input_features


class TrigOperator(BaseOperator):
    name = "trig"

    def apply(self, space: FeatureSpace, dims=None) -> FeatureSpace:
        new_tensors = []
        new_names = []
        new_dims = {}

        for i, col in enumerate(space.names):
            vals = space.tensor[:, i]
            if space.dims:
                if col not in space.dims or not dim_is_zero(space.dims[col]):
                    continue
            new_tensors.append(torch.sin(vals))
            new_tensors.append(torch.cos(vals))
            new_names.append(f"sin({col})")
            new_names.append(f"cos({col})")
            new_dims[f"sin({col})"] = [0.0] * 7
            new_dims[f"cos({col})"] = [0.0] * 7

        if not new_tensors:
            return space

        new_data = torch.stack(new_tensors, dim=1)
        result = space.add_features(new_data, new_names, new_dims)
        mask = drop_invalid_cols_mask(result.tensor)
        return result.select(mask.nonzero(as_tuple=False).squeeze(1).tolist())

    def complexity_estimate(self, n_input_features):
        return n_input_features * 2
