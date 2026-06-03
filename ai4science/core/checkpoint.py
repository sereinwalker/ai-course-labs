"""断点续跑管理器：仅存表达式字符串 + DataFrame 快照，恢复时从原始数据重算."""

import hashlib
import json
import logging
import os
from pathlib import Path

import pandas as pd
from search.result_tree import ResultTree

logger = logging.getLogger("sisso")

_DIMENSION_ORDER = ["M", "L", "T", "I", "Θ", "N", "J"]


class CheckpointManager:
    def __init__(self, checkpoint_dir: str):
        self.dir = Path(checkpoint_dir)

    def save(
        self, tree, iteration: int, config: dict, extra: dict | None = None
    ) -> str:
        """保存 checkpoint（仅表达式 + 配置，不存矩阵）.

        使用 atomic write（tmp → rename）防止 PBS walltime 耗尽时写半截文件；
        写入完整 JSON 后计算 SHA256 嵌入 checksum 字段.
        """
        self.dir.mkdir(parents=True, exist_ok=True)

        # 先序列化不含 checksum 的状态，再计算校验和
        state = {
            "iteration": iteration,
            "tree": tree.to_dict(),
            "config": config,
        }
        if extra:
            state["extra"] = extra

        serialized = json.dumps(
            state, sort_keys=True, indent=2, ensure_ascii=False
        ).encode("utf-8")
        state["checksum"] = hashlib.sha256(serialized).hexdigest()

        # atomic write: 先写 .tmp，再 rename
        filepath = self.dir / f"iter_{iteration:04d}.json"
        tmp_path = self.dir / f"iter_{iteration:04d}.json.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        os.replace(str(tmp_path), str(filepath))
        logger.info(f"Checkpoint saved: {filepath}")
        return str(filepath)

    def save_iteration(
        self,
        tree,
        iteration: int,
        config: dict,
        data_sis: pd.DataFrame | None = None,
        base_features: pd.DataFrame | None = None,
        current_dims: dict | None = None,
        extra: dict | None = None,
    ) -> str:
        """保存本轮迭代完整状态（JSON + DataFrame CSV + 量纲 JSON）."""
        filepath = self.save(tree, iteration, config, extra)

        # 保存 data_sis DataFrame（用于恢复时重建 prev_results）
        if data_sis is not None:
            data_sis_path = self.dir / f"iter_{iteration:04d}_data_sis.csv"
            data_sis.to_csv(data_sis_path, index=False)

        # 保存 base_features DataFrame（后续 expand_strategy.compute 需要）
        if base_features is not None:
            base_path = self.dir / f"iter_{iteration:04d}_base_features.csv"
            base_features.to_csv(base_path, index=False)

        # 保存 current_dims 量纲映射
        if current_dims is not None:
            dims_path = self.dir / f"iter_{iteration:04d}_dims.json"
            dims_serializable = {str(k): list(v) for k, v in current_dims.items()}
            with open(dims_path, "w", encoding="utf-8") as f:
                json.dump(dims_serializable, f, indent=2, ensure_ascii=False)

        return filepath

    def load_iteration(self, iteration: int) -> dict:
        """加载 checkpoint + DataFrame + 量纲快照.

        返回 {'iteration': int, 'tree': ResultTree, 'config': dict,
               'data_sis': DataFrame | None, 'base_features': DataFrame | None,
               'current_dims': dict | None, 'extra': dict}
        """
        state = self.load(iteration)
        base_path = self.dir / f"iter_{iteration:04d}_base_features.csv"
        data_sis_path = self.dir / f"iter_{iteration:04d}_data_sis.csv"
        dims_path = self.dir / f"iter_{iteration:04d}_dims.json"

        data_sis = None
        if data_sis_path.exists():
            data_sis = pd.read_csv(data_sis_path)

        base_features = None
        if base_path.exists():
            base_features = pd.read_csv(base_path)

        current_dims = None
        if dims_path.exists():
            with open(dims_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            current_dims = {}
            for k, v in raw.items():
                if isinstance(v, list):
                    current_dims[k] = [float(x) for x in v]

        state["data_sis"] = data_sis
        state["base_features"] = base_features
        state["current_dims"] = current_dims
        return state

    def detect(self) -> int | None:
        """检测已有 checkpoint，返回最新迭代号."""
        if not self.dir.exists():
            return None
        checkpoints = sorted(self.dir.glob("iter_*.json"))  # 不匹配 .tmp 文件
        if not checkpoints:
            return None
        latest = checkpoints[-1]
        iteration = int(latest.stem.split("_")[1])
        logger.info(f"检测到 checkpoint: iter {iteration}")
        return iteration

    def load(self, iteration: int) -> dict:
        """加载 checkpoint，验证 checksum.

        返回 {'iteration': int, 'tree': ResultTree, 'config': dict, 'extra': dict}
        """
        filepath = self.dir / f"iter_{iteration:04d}.json"
        with open(filepath, "r", encoding="utf-8") as f:
            state = json.load(f)

        # 验证 checksum
        stored_checksum = state.pop("checksum", None)
        if stored_checksum:
            serialized_now = json.dumps(
                state, sort_keys=True, indent=2, ensure_ascii=False
            ).encode("utf-8")
            computed = hashlib.sha256(serialized_now).hexdigest()
            if computed != stored_checksum:
                logger.warning(
                    f"Checkpoint {filepath} checksum 不匹配（可能损坏），"
                    f"尝试 fallback 到前一个 checkpoint"
                )
                older = self._find_previous(iteration)
                if older is not None:
                    return self.load(older)
                raise ValueError(f"Checkpoint {filepath} 损坏且无前序可用")

        tree = ResultTree.from_dict(state["tree"])

        logger.info(
            f"Checkpoint loaded: iter {state['iteration']}, "
            f"{len(state['tree'].get('nodes', {}))} 个表达式"
        )
        return {
            "iteration": state["iteration"],
            "tree": tree,
            "config": state.get("config", {}),
            "extra": state.get("extra", {}),
        }

    def _find_previous(self, iteration: int) -> int | None:
        """寻找前一个可用的 checkpoint 迭代号."""
        for i in range(iteration - 1, 0, -1):
            fp = self.dir / f"iter_{i:04d}.json"
            if fp.exists():
                return i
        return None
