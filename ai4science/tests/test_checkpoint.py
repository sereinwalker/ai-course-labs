"""验证断点续跑：save + detect + load 完整轮回."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import tempfile
import pandas as pd

from core.checkpoint import CheckpointManager
from search.result_tree import ResultTree
from core.feature_information import FeatureInformation


def test_save_and_detect():
    """保存 checkpoint 后 detect 应能找到最新 iteration."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckm = CheckpointManager(tmpdir)

        # 初始无 checkpoint
        assert ckm.detect() is None

        # 保存 iter 3
        tree = ResultTree()
        fi = FeatureInformation(1, pd.DataFrame({"x": [1.0, 2.0]}), [1.0, 0.0], 0.85, 0.01)
        tree.add_iteration([fi])
        ckm.save(tree, 3, {"seed": 42})

        # 保存 iter 5
        tree2 = ResultTree()
        fi2 = FeatureInformation(1, pd.DataFrame({"y": [3.0, 4.0]}), [1.0, 0.0], 0.92, 0.01)
        tree2.add_iteration([fi2])
        ckm.save(tree2, 5, {"seed": 42})

        # detect 应返回 5
        assert ckm.detect() == 5
        print("  [PASS] Checkpoint save + detect")


def test_load_restores_tree():
    """从 checkpoint 恢复后应能重建 ResultTree."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckm = CheckpointManager(tmpdir)

        # 构建含父子关系的树
        tree = ResultTree()
        parent_fi = FeatureInformation(1, pd.DataFrame({"a*b": [1.0, 2.0]}), [1.0, 0.0], 0.7, 0.01)
        nodes1 = tree.add_iteration([parent_fi])

        child_fi = FeatureInformation(2, pd.DataFrame({"a*b*c": [3.0, 4.0]}), [1.0, 0.0], 0.8, 0.02)
        child_fi.set_parent_ids([nodes1[0].id])
        tree.add_iteration([child_fi])

        ckm.save(tree, 1, {"seed": 42})

        loaded = ckm.load(1)

        assert loaded["iteration"] == 1
        restored = loaded["tree"]
        assert restored.iteration_count == 2  # 两轮 add_iteration
        assert restored.best_r2 == 0.8

        print("  [PASS] Checkpoint load 恢复 ResultTree")


def test_checkpoint_json_structure():
    """验证 checkpoint JSON 仅含表达式，不含矩阵."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckm = CheckpointManager(tmpdir)
        tree = ResultTree()
        fi = FeatureInformation(1, pd.DataFrame({"sqrt(x)": [1.0, 2.0]}), [1.0, 0.0], 0.9, 0.01)
        tree.add_iteration([fi])
        ckm.save(tree, 1, {"seed": 42})

        filepath = os.path.join(tmpdir, "iter_0001.json")
        with open(filepath, "r") as f:
            state = json.load(f)

        assert "iteration" in state
        assert "tree" in state
        assert "config" in state
        # 不应含原始矩阵
        assert "data" not in state
        assert "matrix" not in state
        print("  [PASS] Checkpoint JSON 结构正确（仅表达式）")


if __name__ == "__main__":
    test_save_and_detect()
    test_load_restores_tree()
    test_checkpoint_json_structure()
    print("\n所有测试通过!")
