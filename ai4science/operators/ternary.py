"""三元组合算子：所有特征三三组合 — FeatureSpace 版."""

import itertools

import torch
from core.dimension import dim_add
from core.feature_space import FeatureSpace
from core.operators import BaseOperator, drop_invalid_cols_mask
from tqdm import tqdm


class TernaryOperator(BaseOperator):
    name = "ternary"

    def apply(self, space: FeatureSpace, dims=None) -> FeatureSpace:
        cols = space.names
        n = len(cols)
        new_tensors = []
        new_names = []
        new_names_set: set[str] = set()
        new_dims = {}

        total = n * (n - 1) * (n - 2) // 6
        for idx1, idx2, idx3 in tqdm(
            itertools.combinations(range(n), 3),
            total=total,
            desc="ternary 三元乘",
            unit="ops",
            leave=False,
            mininterval=0.5,
            miniters=1,
        ):
            ci, cj, ck = cols[idx1], cols[idx2], cols[idx3]
            new_name = f"({ci}*{cj}*{ck})"
            if new_name in new_names_set:
                continue
            new_tensors.append(
                space.tensor[:, idx1] * space.tensor[:, idx2] * space.tensor[:, idx3]
            )
            new_names.append(new_name)
            new_names_set.add(new_name)
            if (
                space.dims
                and ci in space.dims
                and cj in space.dims
                and ck in space.dims
            ):
                new_dims[new_name] = dim_add(
                    dim_add(space.dims[ci], space.dims[cj]), space.dims[ck]
                )

        if not new_tensors:
            return space

        new_data = torch.stack(new_tensors, dim=1)
        result = space.add_features(new_data, new_names, new_dims)
        mask = drop_invalid_cols_mask(result.tensor)
        return result.select(mask.nonzero(as_tuple=False).squeeze(1).tolist())

    def complexity_estimate(self, n_input_features):
        if n_input_features < 3:
            return 0
        return n_input_features * (n_input_features - 1) * (n_input_features - 2) // 6
