"""幂次算子：x², x³, √x, ∛x, 1/x — FeatureSpace 版."""

import torch
from core.dimension import dim_scale
from core.feature_space import FeatureSpace
from core.operators import BaseOperator, drop_invalid_cols_mask


class PowerOperator(BaseOperator):
    name = "power"

    POWERS = [
        (2, "2"),
        (3, "3"),
        (1 / 2, "(1/2)"),
        (1 / 3, "(1/3)"),
        (-1, "-1"),
    ]

    def apply(self, space: FeatureSpace, dims=None) -> FeatureSpace:
        new_tensors = []
        new_names = []
        new_dims = {}

        for i, col in enumerate(space.names):
            vals = space.tensor[:, i]
            base_dim = space.dims.get(col)
            for p, label in self.POWERS:
                # 外包装双层括号：确保 SymPy 的 right-assoc ** 正确解析
                # (e.g. ((gam**(1/3))**-1) vs 歧义的 (gam**(1/3)**-1) = gam**3)
                new_name = f"(({col})**{label})"
                if new_name in space.names or new_name in new_names:
                    continue
                # 定义域守卫：sqrt 要求非负，1/x 要求分母非零
                if p == 0.5 and (vals < 0).any():
                    continue
                if p == -1 and (vals == 0).any():
                    continue
                # 立方根：用 sign*abs 避免 PyTorch 对负数返回 NaN
                if p == 1 / 3:
                    new_tensors.append(torch.sign(vals) * torch.abs(vals) ** p)
                else:
                    new_tensors.append(vals**p)
                if base_dim is not None:
                    new_dims[new_name] = dim_scale(base_dim, p)
                new_names.append(new_name)

        if not new_tensors:
            return space

        new_data = torch.stack(new_tensors, dim=1)
        result = space.add_features(new_data, new_names, new_dims)
        mask = drop_invalid_cols_mask(result.tensor)
        return result.select(mask.nonzero(as_tuple=False).squeeze(1).tolist())

    def complexity_estimate(self, n_input_features):
        return n_input_features * len(self.POWERS)
