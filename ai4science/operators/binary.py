"""二元组合算子：两两相乘（含自乘）+ 两两相除 — FeatureSpace 版."""

import logging

import torch
from core.dimension import Dimension, dim_add, dim_sub
from core.feature_space import FeatureSpace
from core.operators import BaseOperator, drop_invalid_cols_mask
from tqdm import tqdm

logger = logging.getLogger("sisso")


class BinaryOperator(BaseOperator):
    name = "binary"

    def apply(self, space: FeatureSpace, dims=None) -> FeatureSpace:
        cols = space.names
        n = len(cols)
        new_tensors: list[torch.Tensor] = []
        new_names: list[str] = []
        new_names_set: set[str] = set()
        new_dims: dict[str, Dimension] = {}

        # 用 set 实现 O(1) 名称查重（space.names 是 list，重复查询会退化到 O(n²)）
        space_names_set: set[str] = set(space.names)
        _name_seen = space_names_set.__contains__

        total_ops = n * (n + 1) // 2 + n * (n - 1)  # mul + original-div
        total_new_est = n * (3 * n - 1)
        # 扩展除法爆炸守卫：新特征数达到上限时截断
        _ext_div_max = max(100_000, 3 * total_new_est)

        # --- Multiplication + Division （同一条进度条）---
        with tqdm(
            total=total_ops,
            desc="binary 乘/除",
            unit="ops",
            leave=True,
            mininterval=0.5,
            miniters=1,
        ) as pbar:
            # Multiplication
            for i in range(n):
                vi = space.tensor[:, i]
                for j in range(i, n):
                    ci, cj = cols[i], cols[j]
                    name = f"({ci}*{cj})"
                    pbar.update(1)
                    if _name_seen(name) or name in new_names_set:
                        continue
                    new_tensors.append(vi * space.tensor[:, j])
                    new_names.append(name)
                    new_names_set.add(name)
                    if space.dims and ci in space.dims and cj in space.dims:
                        new_dims[name] = dim_add(space.dims[ci], space.dims[cj])

            n_mul = len(new_names)

            # Division (ordered i ≠ j, over original operands)
            for i in range(n):
                vi = space.tensor[:, i]
                for j in range(n):
                    if i == j:
                        continue
                    ci, cj = cols[i], cols[j]
                    name = f"({ci}/{cj})"
                    pbar.update(1)
                    if _name_seen(name) or name in new_names_set:
                        continue
                    new_tensors.append(vi / space.tensor[:, j])
                    new_names.append(name)
                    new_names_set.add(name)
                    if space.dims and ci in space.dims and cj in space.dims:
                        new_dims[name] = dim_sub(space.dims[ci], space.dims[cj])

        # --- Extended division: use multiplication results as operands ---
        # 修复传播错误：除法循环只有原始列，看不到本轮乘法新特征。
        # 例如 (alpl**(1/3)*sqrt(gam)/((kT*ras)**2)) 需要先乘后除，
        # 乘法结果在同一 binary 调用的除法中不可用，导致量纲无法正确传播。

        if n_mul > 0:
            _ext_total = n_mul * n
            truncated = False
            with tqdm(
                total=_ext_total,
                desc="binary 扩展除法",
                unit="ops",
                leave=False,
                mininterval=0.5,
                miniters=1,
            ) as ext_pbar:
                for mi in range(n_mul):
                    v_mul = new_tensors[mi]
                    name_mul = new_names[mi]
                    dim_mul = new_dims.get(name_mul)
                    for j in range(n):
                        cj = cols[j]

                        # 爆炸守卫：超过天花板时截断
                        if len(new_tensors) >= _ext_div_max:
                            truncated = True
                            break

                        ext_pbar.update(1)

                        # (mul_result / original)
                        d1_name = f"({name_mul}/{cj})"
                        if not (_name_seen(d1_name) or d1_name in new_names_set):
                            new_tensors.append(v_mul / space.tensor[:, j])
                            new_names.append(d1_name)
                            new_names_set.add(d1_name)
                            dim_cj = space.dims.get(cj) if space.dims else None
                            if dim_mul is not None and dim_cj is not None:
                                new_dims[d1_name] = dim_sub(dim_mul, dim_cj)
                        # (original / mul_result)
                        d2_name = f"({cj}/{name_mul})"
                        if not (_name_seen(d2_name) or d2_name in new_names_set):
                            new_tensors.append(space.tensor[:, j] / v_mul)
                            new_names.append(d2_name)
                            new_names_set.add(d2_name)
                            dim_cj = space.dims.get(cj) if space.dims else None
                            if dim_mul is not None and dim_cj is not None:
                                new_dims[d2_name] = dim_sub(dim_cj, dim_mul)

                    if truncated:
                        break
            if truncated:
                logger.info(f"  binary 扩展除法: 达到上限 {_ext_div_max}，截断")

        if not new_tensors:
            return space

        new_data = torch.stack(new_tensors, dim=1)
        result = space.add_features(new_data, new_names, new_dims)
        mask = drop_invalid_cols_mask(result.tensor)
        return result.select(mask.nonzero(as_tuple=False).squeeze(1).tolist())

    def complexity_estimate(self, n_input_features):
        # 基准：乘法 n(n+1)/2 + 原始除法 n(n-1) = n(3n-1)/2
        # 扩展除法：至多 2 * n * n_mul ≈ n³，但大部分乘法结果已在空间中存在
        # （expand_levels 中上级已生成），实际新增远小于上界。
        # 取 2× 基准作为实际估计：特征量级从 O(n²) → ~O(2n²)。
        return n_input_features * (3 * n_input_features - 1)
