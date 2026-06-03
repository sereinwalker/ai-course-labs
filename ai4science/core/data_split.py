"""数据集划分：按比例拆分为 train/val/test，确保可复现."""

import numpy as np
import pandas as pd


def train_val_test_split(
    data: pd.DataFrame,
    focus: pd.Series | pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """按比例划分数据，返回 (X_train, X_val, X_test, y_train, y_val, y_test).

    使用固定 seed 做随机 shuffle 后切片，确保可复现.
    test_ratio = 1 - train_ratio - val_ratio.
    """
    n = len(data)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)

    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_idx = idx[:train_end]
    val_idx = idx[train_end:val_end]
    test_idx = idx[val_end:]

    y = focus.iloc[:, 0] if isinstance(focus, pd.DataFrame) else focus

    X_train = data.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    X_val = data.iloc[val_idx].reset_index(drop=True)
    y_val = y.iloc[val_idx].reset_index(drop=True)
    X_test = data.iloc[test_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)

    return X_train, X_val, X_test, y_train, y_val, y_test
