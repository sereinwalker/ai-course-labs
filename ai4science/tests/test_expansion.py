"""验证特征扩展模块的基本功能."""

import pandas as pd
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.operators import OperatorRegistry
from operators import register_all
from pipeline.expansion import expand


def test_expand_with_registry():
    df = pd.DataFrame({"x": [1.0, 4.0], "y": [2.0, 3.0]})
    reg = OperatorRegistry()
    register_all(reg)

    result, dims = expand(df, reg, ["power"])

    # 应该包含原始列 + 5 个幂变换 = 12 列
    assert result.shape[0] == 2
    assert "x" in result.columns
    assert "(x**2)" in result.columns
    print(f"  [PASS] expand power: {df.shape[1]} → {result.shape[1]} 列")

    result2, _ = expand(result, reg, ["binary"])
    assert result2.shape[1] > result.shape[1], "binary 扩展应增加特征数"
    print(f"  [PASS] expand binary: {result.shape[1]} → {result2.shape[1]} 列")


def test_memory_guard_graceful_degradation():
    """max_features 超限时自动跳过算子而非抛异常."""
    df = pd.DataFrame({"x": [1.0], "y": [2.0], "z": [3.0]})
    reg = OperatorRegistry()
    register_all(reg)

    # power 算子预估 3*5=15 个新特征，total=18 > 5 → 跳过 power
    # 结果应只保留原始 3 列
    result, _dims = expand(df, reg, ["power"], max_features=5)
    assert result.shape[1] == 3, f"应保留原始 3 列, 实际 {result.shape[1]}"
    print(f"  [PASS] MemoryGuard graceful degradation: 原始 3 列 → {result.shape[1]} 列")


if __name__ == "__main__":
    test_expand_with_registry()
    test_memory_guard_graceful_degradation()
    print("\n所有测试通过!")
