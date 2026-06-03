"""验证拟合模块：analytical_solving + net_solving + fit() dispatcher."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch

from pipeline.fitting import analytical_solving, net_solving, fit


def test_analytical_solving_perfect():
    """解析解对完美线性关系应得 R²=1.0."""
    X = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
    y = 3.0 * X + 2.0  # y = 3x + 2

    r2, coef, loss, _t = analytical_solving(X, y)
    assert r2 > 0.9999, f"R² 应≈1.0, got {r2}"
    assert len(coef) == 2
    assert abs(coef[0] - 3.0) < 0.01, f"slope={coef[0]}"
    assert abs(coef[1] - 2.0) < 0.01, f"intercept={coef[1]}"
    print("  [PASS] analytical_solving 完美线性")


def test_analytical_solving_noise():
    """解析解对带噪声数据应正常工作."""
    np.random.seed(42)
    X = torch.tensor(np.linspace(0, 10, 50).reshape(-1, 1))
    y_true = 2.5 * X + 1.5
    y = y_true + torch.randn(50, 1) * 0.5

    r2, coef, loss, _t = analytical_solving(X, y)
    assert 0.8 < r2 < 1.0, f"R²={r2:.4f} 应在 0.8~1.0 之间"
    print(f"  [PASS] analytical_solving 噪声数据 R²={r2:.4f}")


def test_net_solving_convergence():
    """神经网络对简单线性关系应能收敛."""
    np.random.seed(42)
    torch.manual_seed(42)
    # 使用小范围数据避免梯度爆炸
    X = torch.tensor(np.linspace(-1, 1, 200).reshape(-1, 1))
    y = 2.0 * X + 1.0 + torch.randn(200, 1) * 0.05

    r2, coef, loss, _t = net_solving(
        X, y, num_epochs=200, batch_size=32, lr=0.1, generator_seed=42,
    )
    assert r2 > 0.7, f"NN R²={r2:.4f} 应>0.7"
    print(f"  [PASS] net_solving 收敛 R²={r2:.4f}")


def test_net_solving_reproducible():
    """固定 seed 后两次 NN 训练结果应一致."""
    np.random.seed(99)
    torch.manual_seed(99)
    X = torch.tensor(np.linspace(-1, 1, 100).reshape(-1, 1))
    y = 4.0 * X - 2.0

    r2_a, coef_a, loss_a, _t = net_solving(
        X, y, num_epochs=100, batch_size=16, lr=0.1, generator_seed=123,
    )
    r2_b, coef_b, loss_b, _t = net_solving(
        X, y, num_epochs=100, batch_size=16, lr=0.1, generator_seed=123,
    )
    assert abs(r2_a - r2_b) < 1e-6, f"R²={r2_a} vs {r2_b} 不一致"
    print(f"  [PASS] net_solving 可复现性 R²={r2_a:.4f}")


def test_fit_dispatcher_analytical():
    """fit() dispatcher analytical 模式."""
    df = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0], "f2": [2.0, 4.0, 6.0, 8.0]})
    y = np.array([3.0, 6.0, 9.0, 12.0])

    r2_list, coef_list, loss_list, _t_list = fit(
        df, y, torch.device("cpu"), method="analytical",
    )
    assert len(r2_list) == 2
    assert all(r > 0.9 for r in r2_list), f"R²={r2_list}"
    print(f"  [PASS] fit dispatcher analytical R²={[round(r, 4) for r in r2_list]}")


def test_fit_dispatcher_neural():
    """fit() dispatcher neural 模式."""
    np.random.seed(1)
    torch.manual_seed(1)
    df = pd.DataFrame({"f1": [-1.0, -0.5, 0.0, 0.5, 1.0]})
    y = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    r2_list, coef_list, loss_list, _t_list = fit(
        df, y, torch.device("cpu"), method="neural",
        neural_num_epochs=300, neural_batch_size=5, neural_lr=0.05,
        neural_generator_seed=42,
    )
    assert len(r2_list) == 1
    assert r2_list[0] > 0.5, f"NN R²={r2_list[0]:.4f}"
    print(f"  [PASS] fit dispatcher neural R²={r2_list[0]:.4f}")


def test_fit_dispatcher_both():
    """fit() dispatcher both 模式应返回 analytical 结果."""
    np.random.seed(1)
    torch.manual_seed(1)
    df = pd.DataFrame({"f1": np.linspace(-1, 1, 30)})
    y = 3.0 * df["f1"].to_numpy() + 5.0

    r2_list, coef_list, loss_list, _t_list = fit(
        df, y, torch.device("cpu"), method="both",
        neural_num_epochs=50, neural_batch_size=16, neural_lr=0.05,
        neural_generator_seed=42,
    )
    assert len(r2_list) == 1
    assert r2_list[0] > 0.999, f"R²={r2_list[0]:.4f}"
    print(f"  [PASS] fit dispatcher both R²={r2_list[0]:.4f}")


if __name__ == "__main__":
    test_analytical_solving_perfect()
    test_analytical_solving_noise()
    test_net_solving_convergence()
    test_net_solving_reproducible()
    test_fit_dispatcher_analytical()
    test_fit_dispatcher_neural()
    test_fit_dispatcher_both()
    print("\n所有测试通过!")
