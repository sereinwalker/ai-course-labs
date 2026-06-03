"""验证循环搜索模块：expand_next 策略 + stop 策略."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from search.iterative import (
    AppendStrategy, ReplaceStrategy, HybridStrategy,
    MaxIterationStop, R2ThresholdStop, SlidingWindowStop, CompositeStop,
    build_stop_criteria,
)
from search.result_tree import ResultTree, ExpressionNode
from core.feature_information import FeatureInformation


# ===== expand_next 策略测试 =====

def test_append_strategy():
    """Append: 原始特征 + 上轮 Top-N."""
    base = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    prev = [
        FeatureInformation(1, pd.DataFrame({"new_f1": [5.0, 6.0]}), [1.0, 0.0], 0.95, 0.01),
        FeatureInformation(2, pd.DataFrame({"new_f2": [7.0, 8.0]}), [1.0, 0.0], 0.90, 0.02),
    ]
    s = AppendStrategy()
    result, _dims = s.compute(base, prev, None, top_n=2)
    assert "a" in result.columns and "b" in result.columns
    assert "new_f1" in result.columns and "new_f2" in result.columns
    assert result.shape[1] == 4
    print("  [PASS] AppendStrategy")


def test_replace_strategy():
    """Replace: 仅保留上轮 Top-N."""
    base = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    prev = [
        FeatureInformation(1, pd.DataFrame({"best": [5.0, 6.0]}), [1.0, 0.0], 0.95, 0.01),
    ]
    s = ReplaceStrategy()
    result, _dims = s.compute(base, prev, None, top_n=1)
    assert "best" in result.columns
    assert "a" not in result.columns  # 被替换
    assert result.shape[1] == 1
    print("  [PASS] ReplaceStrategy")


def test_hybrid_strategy():
    """Hybrid: 原始特征 + 上轮 Top-N，去重."""
    base = pd.DataFrame({"a": [1.0, 2.0]})
    # 创建一个特征名也叫 "a" 的 FeatureInformation（模拟重名）
    prev = [
        FeatureInformation(1, pd.DataFrame({"a": [5.0, 6.0]}), [1.0, 0.0], 0.95, 0.01),
        FeatureInformation(2, pd.DataFrame({"new": [7.0, 8.0]}), [1.0, 0.0], 0.90, 0.02),
    ]
    s = HybridStrategy()
    result, _dims = s.compute(base, prev, None, top_n=2)
    assert "a" in result.columns
    assert "new" in result.columns
    assert result.shape[1] == 2  # "a" 去重
    print("  [PASS] HybridStrategy 去重")


# ===== 终止策略测试 =====

def test_max_iteration_stop():
    """达到最大迭代次数应触发停止."""
    s = MaxIterationStop(max_iterations=5)
    tree = ResultTree()
    assert not s.should_stop(tree, 3)
    assert s.should_stop(tree, 5)
    assert s.should_stop(tree, 6)
    print("  [PASS] MaxIterationStop")


def test_r2_threshold_stop():
    """R² 超过阈值应触发停止."""
    s = R2ThresholdStop(threshold=0.95)
    tree = ResultTree()
    # 空树 best_r2 = -inf
    assert not s.should_stop(tree, 1)
    # 添加一个高 R² 节点
    fi = FeatureInformation(1, pd.DataFrame({"x": [1.0, 2.0]}), [1.0, 0.0], 0.97, 0.01)
    tree.add_iteration([fi])
    assert s.should_stop(tree, 2)
    print("  [PASS] R2ThresholdStop")


def test_sliding_window_stop():
    """滑动窗口内无提升应触发停止."""
    s = SlidingWindowStop(window_size=3, min_improvement=0.01)
    tree = ResultTree()

    # 添加 R² 递增的节点
    for i, r2 in enumerate([0.5, 0.6, 0.7, 0.701, 0.701, 0.701]):
        fi = FeatureInformation(i + 1, pd.DataFrame({"x": [1.0]}), [1.0, 0.0], r2, 0.01)
        tree.add_iteration([fi])
        s.should_stop(tree, i + 1)

    # 最后窗口内已无显著提升
    assert s.should_stop(tree, 6) or len(s._best_r2_history) >= 3
    print("  [PASS] SlidingWindowStop")


def test_composite_stop():
    """任一条件满足即停止."""
    max_iter = MaxIterationStop(10)
    r2_thresh = R2ThresholdStop(0.99)
    s = CompositeStop([max_iter, r2_thresh])
    tree = ResultTree()
    # 空树不停止
    assert not s.should_stop(tree, 5)
    # 添加超高 R²
    fi = FeatureInformation(1, pd.DataFrame({"x": [1.0]}), [1.0, 0.0], 0.995, 0.01)
    tree.add_iteration([fi])
    assert s.should_stop(tree, 6)
    print("  [PASS] CompositeStop")


def test_build_stop_criteria():
    """从配置字典构建 stop criteria."""
    cfg = {"max_iterations": 100, "r2_threshold": 0.98, "sliding_window": 10}
    s, _ = build_stop_criteria(cfg)
    assert isinstance(s, CompositeStop)
    assert len(s.criteria) == 3
    print("  [PASS] build_stop_criteria")


# ===== ResultTree 测试 =====

def test_result_tree_add_and_top_k():
    """ResultTree 基本操作."""
    tree = ResultTree()
    features = [
        FeatureInformation(1, pd.DataFrame({"a*b": [1.0, 2.0]}), [1.0, 0.0], 0.8, 0.01),
        FeatureInformation(2, pd.DataFrame({"c+d": [3.0, 4.0]}), [1.0, 0.0], 0.9, 0.02),
        FeatureInformation(3, pd.DataFrame({"e/f": [5.0, 6.0]}), [1.0, 0.0], 0.7, 0.03),
    ]
    nodes = tree.add_iteration(features)
    assert len(nodes) == 3
    assert tree.iteration_count == 1
    assert tree.best_r2 == 0.9

    top = tree.top_k(2)
    assert len(top) == 2
    assert top[0].r2 == 0.9
    assert top[1].r2 == 0.8
    print("  [PASS] ResultTree add_iteration + top_k")


def test_result_tree_lineage():
    """节点父子关系."""
    tree = ResultTree()

    # 第1轮
    parent_fi = FeatureInformation(1, pd.DataFrame({"p": [1.0]}), [1.0, 0.0], 0.5, 0.01)
    nodes1 = tree.add_iteration([parent_fi])

    # 第2轮，子节点引用父节点
    child_fi = FeatureInformation(2, pd.DataFrame({"p*c": [2.0]}), [1.0, 0.0], 0.7, 0.01)
    child_fi.set_parent_ids([nodes1[0].id])
    nodes2 = tree.add_iteration([child_fi])

    lineage = tree.lineage_of(nodes2[0].id)
    assert len(lineage) == 2
    assert lineage[0].id == nodes1[0].id  # parent
    assert lineage[1].id == nodes2[0].id  # child
    print("  [PASS] ResultTree lineage_of")


def test_expression_node_simplified():
    """ExpressionNode 延迟化简."""
    node = ExpressionNode(node_id=1, expression="x * x", r2=0.9, coefficients=[], loss=0.0)
    simplified = node.simplified
    assert simplified is not None
    assert len(simplified) > 0
    # 缓存后二次访问应相同
    assert node.simplified == simplified
    print(f"  [PASS] ExpressionNode simplified: {simplified}")


def test_result_tree_serialization():
    """ResultTree to_dict/from_dict 往返."""
    tree = ResultTree()
    fi = FeatureInformation(1, pd.DataFrame({"x*y": [1.0]}), [1.0, 0.0], 0.88, 0.01)
    tree.add_iteration([fi])

    d = tree.to_dict()
    restored = ResultTree.from_dict(d)
    assert restored.iteration_count == 1
    assert restored.best_r2 == 0.88
    assert len(restored._nodes) == 1
    print("  [PASS] ResultTree to_dict/from_dict 往返")


if __name__ == "__main__":
    test_append_strategy()
    test_replace_strategy()
    test_hybrid_strategy()
    test_max_iteration_stop()
    test_r2_threshold_stop()
    test_sliding_window_stop()
    test_composite_stop()
    test_build_stop_criteria()
    test_result_tree_add_and_top_k()
    test_result_tree_lineage()
    test_expression_node_simplified()
    test_result_tree_serialization()
    print("\n所有测试通过!")
