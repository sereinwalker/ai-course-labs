"""§9.6.2 性能对比 benchmark：AnalyticalFitter vs NeuralFitter.

在不同数据量级下分别计时，输出对比表供实验报告使用.
"""

import sys
import os
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from pipeline.fitting import analytical_solving, net_solving


def benchmark_row_count(n_rows: int, n_features: int = 5,
                        num_epochs: int = 100, batch_size: int = 64, lr: float = 0.01):
    """在 n_rows × n_features 数据上测试两种方法的单列耗时."""
    np.random.seed(42)
    torch.manual_seed(42)

    X = torch.tensor(np.random.randn(n_rows, 1))
    y = 2.5 * X + 1.0 + torch.randn(n_rows, 1) * 0.1

    # Analytical
    t0 = time.perf_counter()
    r2_a, coef_a, loss_a, t_a = analytical_solving(X, y, lambda_reg=1e-6)
    t1 = time.perf_counter()
    elapsed_a = t1 - t0

    # Neural
    t0 = time.perf_counter()
    r2_n, coef_n, loss_n, t_n = net_solving(
        X, y, num_epochs=num_epochs, batch_size=batch_size, lr=lr, generator_seed=42,
    )
    t1 = time.perf_counter()
    elapsed_n = t1 - t0

    return {
        "rows": n_rows,
        "analytical_r2": r2_a,
        "analytical_ms": t_a * 1000,
        "analytical_wall_ms": elapsed_a * 1000,
        "neural_r2": r2_n,
        "neural_ms": t_n * 1000,
        "neural_wall_ms": elapsed_n * 1000,
        "speed_ratio": f"{t_n/t_a:.1f}x" if t_a > 1e-9 else "N/A",
    }


def run_benchmark():
    print(f"\n{'='*80}")
    print(f"{'Benchmark: Analytical vs Neural Fitting':^80}")
    print(f"{'='*80}")
    print(f"{'Rows':>8} | {'Analytical R²':>12} | {'Analytical(ms)':>14} | {'Neural R²':>10} | {'Neural(ms)':>11} | {'Ratio':>8}")
    print(f"{'-'*8}-+-{'-'*12}-+-{'-'*14}-+-{'-'*10}-+-{'-'*11}-+-{'-'*8}")

    rows = [100, 1000, 10000, 50000]
    for n in rows:
        result = benchmark_row_count(n)
        print(
            f"{result['rows']:>8} | "
            f"{result['analytical_r2']:>12.4f} | "
            f"{result['analytical_ms']:>13.2f}ms | "
            f"{result['neural_r2']:>10.4f} | "
            f"{result['neural_ms']:>10.2f}ms | "
            f"{result['speed_ratio']:>8}"
        )

    print(f"{'-'*8}-+-{'-'*12}-+-{'-'*14}-+-{'-'*10}-+-{'-'*11}-+-{'-'*8}")
    print("注: analytical 计时仅包裹 XᵀX 求逆; neural 计时仅包裹 for epoch 训练循环")
    print("运行环境: 单列线性拟合 y = 2.5x + 1.0 + noise")


if __name__ == "__main__":
    run_benchmark()
