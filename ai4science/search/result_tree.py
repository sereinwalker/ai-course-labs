"""树状结果存储：ExpressionNode + ResultTree — 唯一 ID 父子追踪.

SymPy 延迟化简——仅在首次访问 .simplified 属性时计算（仅用于终表显示）.
"""

from __future__ import annotations

import json
import math

from core.feature_information import FeatureInformation
from core.simplify_str import expression_complexity, simplify


class ExpressionNode:
    """表达式节点，记录一次迭代中的一条特征."""

    def __init__(
        self,
        node_id: int,
        expression: str,
        r2: float,
        coefficients: list[float],
        loss: float,
        dimension: tuple | None = None,
        parent_ids: list[int] | None = None,
    ):
        self.id = node_id
        self.expression = expression
        self._simplified: str | None = None
        self.r2 = r2
        self.coefficients = coefficients
        self.loss = loss
        self.dimension = dimension
        # 显式父节点 ID 列表（替代字符串包含推导）
        self.parent_ids: list[int] = parent_ids or []
        self.children: list[ExpressionNode] = []

    @property
    def simplified(self) -> str:
        """延迟化简——仅在首次访问时调用 SymPy."""
        if self._simplified is None:
            self._simplified = simplify(self.expression)
        return self._simplified

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "expression": self.expression,
            "r2": self.r2,
            "coefficients": self.coefficients,
            "loss": self.loss,
            "dimension": self.dimension,
            "parent_ids": self.parent_ids,
        }


class ResultTree:
    """树状结构，追踪表达式的迭代演化."""

    def __init__(self):
        self._nodes: dict[int, ExpressionNode] = {}
        self._iterations: list[list[ExpressionNode]] = []
        self._next_id = 1

    def add_iteration(
        self,
        features: list[FeatureInformation],
        dimensions: list[tuple | None] | None = None,
    ) -> list[ExpressionNode]:
        """将一轮迭代的结果存入树，返回创建的节点列表.

        FeatureInformation 中的 parent_ids 用于建立正确的父子关系.
        """
        nodes: list[ExpressionNode] = []

        for i, fi in enumerate(features):
            parent_ids = fi.get_parent_ids()
            dim_val = None
            if dimensions and i < len(dimensions):
                dim_val = dimensions[i]

            node = ExpressionNode(
                node_id=self._next_id,
                expression=fi.get_name(),
                r2=fi.get_r2(),
                coefficients=fi.get_coef(),
                loss=fi.get_loss(),
                dimension=dim_val,
                parent_ids=parent_ids,
            )
            self._nodes[self._next_id] = node
            nodes.append(node)

            # 建立子节点引用
            for pid in parent_ids:
                if pid in self._nodes:
                    self._nodes[pid].children.append(node)

            self._next_id += 1

        self._iterations.append(nodes)
        return nodes

    def top_k(
        self,
        k: int,
        dimensionless_only: bool = False,
        complexity_penalty: float = 0.0,
        n_samples: int = 1,
    ) -> list[ExpressionNode]:
        """全局 Top-K（按 R² 降序；complexity_penalty > 0 时按调整 R² 排序）."""
        from core.dimension import dim_is_zero

        candidates = list(self._nodes.values())
        if dimensionless_only:
            candidates = [
                n
                for n in candidates
                if n.dimension is not None and dim_is_zero(list(n.dimension))
            ]

        if complexity_penalty > 0 and n_samples > 1:
            ln_n = math.log(n_samples)

            def _bic_score(n):
                r2_c = min(n.r2, 1.0 - 1e-12)
                return (
                    -n_samples * math.log(max(1.0 - r2_c, 1e-300))
                    - complexity_penalty * expression_complexity(n.expression) * ln_n
                )

            candidates.sort(key=_bic_score, reverse=True)
        else:
            candidates.sort(key=lambda n: n.r2, reverse=True)
        return candidates[:k]

    def lineage_of(self, node_id: int) -> list[ExpressionNode]:
        """返回指定节点的完整演化链（从根到该节点）."""
        lineage = []
        visited = set()

        def _trace(nid: int):
            if nid in visited:
                return
            visited.add(nid)
            node = self._nodes.get(nid)
            if not node:
                return
            for pid in node.parent_ids:
                _trace(pid)
            lineage.append(node)

        _trace(node_id)
        return lineage

    def to_dict(self) -> dict:
        return {
            "nodes": {str(nid): n.to_dict() for nid, n in self._nodes.items()},
            "iterations": [[n.id for n in nodes] for nodes in self._iterations],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> ResultTree:
        tree = cls()
        id_map: dict[int, ExpressionNode] = {}

        for nid_str, nd in d.get("nodes", {}).items():
            nid = int(nid_str)
            node = ExpressionNode(
                node_id=nid,
                expression=nd["expression"],
                r2=nd["r2"],
                coefficients=nd.get("coefficients", []),
                loss=nd.get("loss", 0.0),
                dimension=tuple(nd["dimension"]) if nd.get("dimension") else None,
                parent_ids=nd.get("parent_ids", []),
            )
            id_map[nid] = node
            tree._nodes[nid] = node
            tree._next_id = max(tree._next_id, nid + 1)

        # 重建子节点引用
        for nid, node in id_map.items():
            for pid in node.parent_ids:
                if pid in id_map:
                    id_map[pid].children.append(node)

        # 重建迭代顺序
        for iter_node_ids in d.get("iterations", []):
            nodes = []
            for nid in iter_node_ids:
                if nid in id_map:
                    nodes.append(id_map[nid])
            if nodes:
                tree._iterations.append(nodes)

        return tree

    @property
    def iteration_count(self) -> int:
        return len(self._iterations)

    @property
    def best_r2(self) -> float:
        if not self._nodes:
            return -float("inf")
        return max(n.r2 for n in self._nodes.values())
