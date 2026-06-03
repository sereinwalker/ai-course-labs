"""结果展示：文本日志 + JSON 输出.

将排序后的 top-N 特征以表格形式写入 result.log，
同时输出结构化 JSON 供后续分析.
"""

import json
import os

from pipeline.result_sorting import FeatureInfo


def display_result(results: list[FeatureInfo], output_dir: str):
    """将排序结果输出到文本日志和 JSON 文件.

    文本格式: Rank | R² | Loss | Formula
    JSON 格式包含所有字段。

    Args:
        results: 排序后的 FeatureInfo 列表.
        output_dir: 输出目录（文件写入该目录）.
    """
    # ── 文本日志 ──────────────────────────────────────────────────────────
    log_lines = []
    sep = "─" * 120

    header = (
        f"{'Rank':<6} {'R²':<10} "
        f"{'Loss':<10} {'Formula'}"
    )
    log_lines.append(header)
    log_lines.append(sep)

    for display_rank, r in enumerate(results, start=1):
        c1, *rest = r.coefficients
        b = rest[0] if rest else 0.0
        formula = f"{c1:.6f}*({r.simplified}) + {b:.6f}"

        log_lines.append(
            f"{display_rank:<6} {r.r2:<10.6f} "
            f"{r.loss:<10.4f} {formula}"
        )

    log_lines.append(sep)
    if results:
        best = results[0]
        log_lines.append(
            f"最佳: R²={best.r2:.6f}  "
            f"公式: {best.get_formula()}"
        )

    log_path = os.path.join(output_dir, "result.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    print(f"结果已写入: {log_path}")

    # ── JSON 输出 ─────────────────────────────────────────────────────────
    json_data = []
    for display_rank, r in enumerate(results, start=1):
        json_data.append(
            {
                "rank": display_rank,
                "source_rank": r.rank,
                "expression_raw": r.expression,
                "expression_simplified": r.simplified,
                "r2": r.r2,
                "coefficients": r.coefficients,
                "loss": r.loss,
                "dim_distance": r.dim_distance,
            }
        )

    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    print(f"JSON 已写入: {json_path}")
