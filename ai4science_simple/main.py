"""SISSO 符号回归 — 主入口.

三种运行模式:
1. 组合展开 (max_order > 0): 一步生成幂变体 × K元笛卡尔积.
2. 算子扩展 (max_order = 0, iterative = false): 逐算子依次扩展.
3. 迭代搜索 (iterative.enabled = true): 多轮 expand→SIS→fit→sort 循环.

输出: 每次运行自动创建时间戳目录 runs/YYYYMMDD_HHMMSS/,
     包含 sisso.log（运行日志）、result.log（top-50 结果表）、
     results.json（结构化结果）、fit.png（拟合散点图）、
     configs.yaml（配置快照）。
"""

import argparse
import logging
import os
import shutil
import sys
from datetime import datetime

import pandas as pd
import torch
from configs import load_config
from core.operators import OperatorRegistry
from core.timer import Timer
from operators import register_all
from pipeline.coefficients_fitting import fit
from pipeline.expansion import expand, expand_combinatorial, ExpansionAnalyzer
from pipeline.iterative_search import iterative_search
from pipeline.result_displaying import display_result
from pipeline.result_plotting import plot_result
from pipeline.result_sorting import sort_result
from pipeline.sis_ana import sis
from pipeline.sparsifying import find_sparse_model

logger = logging.getLogger("sisso_simple")

_RUNS_ROOT = "runs"


def _make_run_dir(base_dir: str) -> str:
    """创建带时间戳的运行目录，形如 runs/20260527_220000."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_dir, ts)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def _save_config_snapshot(src: str, dst_dir: str):
    """将当前配置文件复制到运行目录以确保可复现."""
    try:
        shutil.copy2(src, os.path.join(dst_dir, os.path.basename(src)))
    except Exception as e:
        logger.warning(f"配置文件备份失败: {e}")


def setup_logging(output_dir: str, level: str = "INFO"):
    """配置日志：同时输出到文件和终端.

    文件日志包含时间戳（用于调试），终端只显示消息.
    """
    os.makedirs(output_dir, exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    file_handler = logging.FileHandler(
        os.path.join(output_dir, "sisso.log"), encoding="utf-8"
    )
    file_handler.setFormatter(logging.Formatter(fmt))
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(message)s"))
    root = logging.getLogger("sisso_simple")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()
    root.addHandler(file_handler)
    root.addHandler(console)


def main():
    main_timer = Timer()

    parser = argparse.ArgumentParser(description="SISSO 符号回归 — 简化版")
    parser.add_argument("--config", default="configs.yaml", help="配置文件路径")
    parser.add_argument("--output", default=None, help="输出根目录（默认 runs/）")
    parser.add_argument(
        "--preset",
        default=None,
        choices=[
            "analytical",
            "neural",
            "analytical-no-sis",
            "neural-no-sis",
            "expansion",
            "iterative",
        ],
        help="""实验预设:
  analytical      — 解析求解(含SIS)
  neural          — 神经网络求解(含SIS)
  analytical-no-sis — 解析求解(无SIS)
  neural-no-sis   — 神经网络求解(无SIS)
  expansion       — 算子扩展+空间膨胀日志
  iterative       — 迭代搜索""",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    # ── 实验预设覆盖配置 ──────────────────────────────────────────────────────
    PRESETS = {
        "analytical": {
            "fitting.method": "analytical",
            "expansion.max_order": 5,
            "sis.top_n": 500,
            "iterative.enabled": False,
        },
        "neural": {
            "fitting.method": "neural",
            "expansion.max_order": 5,
            "sis.top_n": 500,
            "iterative.enabled": False,
        },
        "analytical-no-sis": {
            "fitting.method": "analytical",
            "expansion.max_order": 5,
            "sis.enabled": False,
            "iterative.enabled": False,
        },
        "neural-no-sis": {
            "fitting.method": "neural",
            "expansion.max_order": 5,
            "sis.enabled": False,
            "iterative.enabled": False,
        },
        "expansion": {
            "expansion.max_order": 5,
            "expansion.dim_tolerance": 1.0,
            "expansion.operators": ["power", "binary", "ternary", "log", "exp", "sin", "cos"],
            "fitting.method": "analytical",
            "sparsifying.max_n_terms": 6,
            "sparsifying.min_r2_improvement": 1e-8,
            "iterative.enabled": False,
        },
        "iterative": {
            "iterative.enabled": True,
            "expansion.max_order": 0,
            "fitting.method": "analytical",
        },
    }
    if args.preset:
        for key, val in PRESETS[args.preset].items():
            parts = key.split(".")
            target = cfg
            for p in parts[:-1]:
                target = getattr(target, p)
            setattr(target, parts[-1], val)
        logger.info(f"实验预设: {args.preset}")

    # ── 创建运行目录 ──────────────────────────────────────────────────────────
    runs_root = args.output or _RUNS_ROOT
    if args.preset:
        runs_root = os.path.join(runs_root, args.preset)
    output_dir = _make_run_dir(runs_root)
    os.makedirs(output_dir, exist_ok=True)
    setup_logging(output_dir)
    _save_config_snapshot(args.config, output_dir)

    logger.info("=" * 55)
    logger.info(f"  运行ID: {os.path.basename(output_dir)}")
    logger.info(f"  配置:   {os.path.abspath(args.config)}")
    logger.info(f"  输出:   {os.path.abspath(output_dir)}")
    logger.info("=" * 55)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    logger.info(
        f"设备: {device} | 算子: {cfg.expansion.operators} | 拟合: {cfg.fitting.method}"
    )

    data = pd.read_csv(cfg.data.data_path)
    focus = pd.read_csv(cfg.data.focus_path)
    logger.info(f"数据: {data.shape[0]} 行 × {data.shape[1]} 列")

    registry = OperatorRegistry()
    register_all(registry)

    # ── 特征扩展 → SIS → 拟合 → 排序 ─────────────────────────────────────────
    sis_output = pd.DataFrame()

    if cfg.iterative.enabled:
        # ── 模式 1: 迭代搜索 ──────────────────────────────────────────────
        results, data_full, combined_sis, result_tree = iterative_search(
            data, focus, cfg, registry, device, output_dir
        )
        sis_output = combined_sis

    else:
        # ── 模式 2/3: 组合展开 / 算子扩展 ────────────────────────────────
        y = focus.to_numpy()
        expand_timer = Timer()
        if cfg.expansion.max_order > 0:
            logger.info("  组合展开模式")
            data_expanded = expand_combinatorial(
                data, cfg.expansion.max_order, cfg.expansion.max_features,
                dim_tolerance=cfg.expansion.dim_tolerance,
                operator_names=cfg.expansion.operators,
            )
        else:
            logger.info("  算子扩展模式")
            data_expanded = expand(
                data, registry, cfg.expansion.operators, cfg.expansion.max_features, device=device,
                dim_tolerance=cfg.expansion.dim_tolerance,
            )
        expand_elapsed = expand_timer.stop()
        logger.info(f"  特征扩展完成 ({expand_elapsed:.3f}s)")

        step_timer = Timer()
        if cfg.sis.enabled:
            if cfg.sis.top_n < data_expanded.shape[1]:
                sis_output = sis(
                    data_expanded, y, cfg.sis.top_n,
                    collinearity_threshold=cfg.sis.collinearity_threshold,
                )
            else:
                logger.info(f"  SIS: top_n({cfg.sis.top_n}) ≥ 总特征数({data_expanded.shape[1]})，跳过筛选")
                sis_output = data_expanded
        else:
            logger.info("  SIS 已跳过（sis.enabled=False）")
            sis_output = data_expanded
        logger.info(f"  SIS 完成 ({step_timer.stop():.3f}s)")

        r2_list, coef_list, loss_list, _ = fit(
            sis_output, y, device, cfg.fitting.lambda_reg,
            method=cfg.fitting.method,
            neural_epochs=cfg.fitting.neural_epochs,
            neural_batch=cfg.fitting.neural_batch,
            neural_lr=cfg.fitting.neural_lr,
        )
        logger.info(f"  拟合完成 ({step_timer.stop():.3f}s)")

        results = sort_result(
            sis_output.columns.to_numpy(),
            r2_list, coef_list, loss_list, 50,
        )
        data_full = data_expanded
        best = results[0]
        c1, *rest = best.coefficients
        b = rest[0] if rest else 0.0
        logger.info(
            f"  最佳: R²={best.r2:.6f}  "
            f"q = {c1:.6f}*({best.simplified}) + {b:.6f}"
        )

    if not results:
        logger.warning("无有效结果")
        return

    # ── SO 稀疏优化 ──────────────────────────────────────────────────────────
    if cfg.sparsifying.enabled and data_full is not None:
        so_timer = Timer()
        logger.info("\n" + "=" * 55)
        logger.info("SO 稀疏优化")
        y = focus.to_numpy()
        # 直接使用主流程已 SIS 筛选的数据
        so_data = sis_output
        so_result = find_sparse_model(
            so_data,
            y,
            device,
            max_n_terms=cfg.sparsifying.max_n_terms,
            min_r2_improvement=cfg.sparsifying.min_r2_improvement,
        )

        # 若 SO 结果更好则输出公式
        so_r2 = so_result.get("r2", -float("inf"))
        main_r2 = results[0].r2
        if so_r2 > main_r2:
            n_params = so_result.get("n_params", 0)
            logger.info(
                f"  SO 结果: {n_params}-term  R²={so_r2:.6f}  "
                f"(主流程最佳 R²={main_r2:.6f})"
            )
            sel = so_result.get("selected", [])
            coef = so_result.get("coef", {})

            if isinstance(coef, dict) and "a" in coef:
                a_list = coef["a"]
                b_val = coef.get("b", 0)
                terms = [f"{a:.6f}*({feat})" for a, feat in zip(a_list, sel)]
                formula = " + ".join(terms) + f" + {b_val:.6f}"
            else:
                formula = str(coef)

            logger.info(f"  SO 公式: {formula}")
        else:
            logger.info(
                f"  SO 未改善 (R²={so_r2:.4f} ≤ 主流程 {main_r2:.4f})"
            )
        so_elapsed = so_timer.stop()
        logger.info(f"  SO 耗时: {so_elapsed:.3f}s")

    # ── 膨胀定量分析（expansion preset 专属） ────────────────────────────────
    if args.preset == "expansion":
        logger.info("\n" + "=" * 55)
        logger.info("特征空间膨胀定量分析")
        logger.info("=" * 55)
        analyzer = ExpansionAnalyzer(
            data, registry, device,
            max_features=cfg.expansion.max_features,
            dim_tolerance=cfg.expansion.dim_tolerance,
        )
        analyzer.run_all(output_dir)

    # ── 输出结果 ─────────────────────────────────────────────────────────────
    display_result(results, output_dir)
    plot_result(results, focus, sis_output, output_dir)

    elapsed = main_timer.stop()
    logger.info(f"总耗时: {elapsed:.3f}s")
    logger.info("完成!")


if __name__ == "__main__":
    main()
