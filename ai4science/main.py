"""SISSO 符号回归 —— 配置驱动入口.

Usage:
  python main.py --profile local
  python main.py --profile cluster
  python main.py --profile local --override sis.enabled=false
  python main.py --profile local --override data.sample_rows=50 --override fitting.method=both
  python main.py --profile local --overrides-file full_local.json
运行时参数：
  --profile: 配置文件中的 profile 名称
  --overrides-file: JSON 格式的覆盖参数文件
  --override: 覆盖参数，格式为 key=value
  --rerun: 强制重跑（忽略断点，新开输出目录）
"""

import os

# 抑制 matplotlib + PyTorch 的 libiomp5md.dll 冲突（实验手册 §9.4.2）
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import logging
import random
from datetime import datetime

import numpy as np
import pandas as pd
import torch

# 项目内部模块
from configs import deep_merge, load_config
from core.checkpoint import CheckpointManager
from core.data_split import train_val_test_split
from core.dimension import compute_dim_from_expr
from core.feature_information import FeatureInformation
from core.operators import OperatorRegistry
from core.simplify_str import expression_complexity as _expr_complexity
from core.simplify_str import simplify as _simplify_expr
from operators import register_all
from pipeline.display import display_result
from pipeline.expansion import expand, expand_levels
from pipeline.fitting import fit
from pipeline.plotting import plot_result
from pipeline.sis_ana import sis
from pipeline.sorting import sort_result
from pipeline.sparsifying import SparsifyingOperator
from search.iterative import iterative_search

OUTPUT_DIR = "output"
RESULT_TREE_FILE = "result_tree.json"


# ---------------------------------------------------------------------------
# 全局随机种子（必须在所有随机操作之前调用）
# ---------------------------------------------------------------------------
def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(level: str):
    logger = logging.getLogger("sisso")
    logger.setLevel(getattr(logging, level.upper()))
    logger.handlers.clear()

    ch = logging.StreamHandler()
    ch.setLevel(getattr(logging, level.upper()))
    ch.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(ch)

    return logger


def _parse_override_kv(kv: str) -> tuple[list[str], object]:
    """解析 'sis.enabled=false' → (['sis', 'enabled'], False)."""
    if "=" not in kv:
        raise ValueError(f"覆盖参数必须采用 key=value 格式，收到: {kv}")
    key, val = kv.split("=", 1)
    key = key.strip()
    val = val.strip()
    # 类型推断
    if val.lower() in ("true", "false"):
        val = val.lower() == "true"
    else:
        try:
            val = int(val)
        except ValueError:
            try:
                val = float(val)
            except ValueError:
                pass
    return key.split("."), val


def _dot_key_to_nested(keys: list[str], val: object) -> dict:
    """['sis', 'enabled'], False → {'sis': {'enabled': False}}."""
    d = {}
    cur = d
    for k in keys[:-1]:
        cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = val
    return d


# ===================================================================
# CLI
# ===================================================================
parser = argparse.ArgumentParser(description="SISSO Symbolic Regression")
parser.add_argument("--profile", default="cluster", choices=["local", "cluster"])
parser.add_argument(
    "--overrides-file",
    type=str,
    default=None,
    help="JSON file path, e.g. --overrides-file custom.json",
)
parser.add_argument(
    "--override",
    action="append",
    default=None,
    help="Dot-notation key=value, e.g. --override sis.enabled=false --override data.sample_rows=50",
)
parser.add_argument(
    "--rerun",
    action="store_true",
    help="强制重跑：忽略断点，新开输出目录",
)
args = parser.parse_args()

# ===================================================================
# 加载配置
# ===================================================================
# 收集所有 override 源：--override > --overrides-file
overrides = {}

if args.overrides_file:
    try:
        with open(args.overrides_file, "r", encoding="utf-8") as f:
            file_overrides = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        parser.error(f"覆盖文件 '{args.overrides_file}' 无法加载: {e}")
    overrides = deep_merge(overrides, file_overrides)

if args.override:
    for kv in args.override:
        keys, val = _parse_override_kv(kv)
        patch = _dot_key_to_nested(keys, val)
        overrides = deep_merge(overrides, patch)

cfg = load_config("configs.yaml", args.profile, overrides or None)

# ===================================================================
# 初始化
# ===================================================================
set_global_seed(cfg["seed"])
logger = setup_logging(cfg["logging"]["level"])

# GPU 调优
if not cfg.get("deterministic", True):
    torch.backends.cudnn.deterministic = False
if cfg.get("cudnn_benchmark", False):
    torch.backends.cudnn.benchmark = True
num_threads = cfg.get("num_threads", 0)
if num_threads > 0:
    torch.set_num_threads(num_threads)
    logger.info(f"torch 线程数: {num_threads}")

# 设备
device_str = cfg["device"]
if device_str == "auto":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    device = torch.device(device_str)

CODE_DIR = os.getcwd()
output_base = os.path.join(CODE_DIR, OUTPUT_DIR)

# ===================================================================
# 输出目录 + 断点续跑检测
# ===================================================================
ckpt_subdir = "checkpoints"
run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
ckm = None
resume_mode = False
ckpt_extra = None

if cfg["iterative_search"]["enabled"]:
    if args.rerun:
        logger.info("--rerun 指定：忽略断点，强制重跑")
    else:
        # 扫描已有 output/run_*/checkpoints/，取最新的有 checkpoint 的续跑
        if os.path.isdir(output_base):
            run_dirs = sorted(
                [d for d in os.listdir(output_base) if d.startswith("run_")],
                reverse=True,
            )
            for rd in run_dirs:
                ckpt_path = os.path.join(output_base, rd, ckpt_subdir)
                if not os.path.isdir(ckpt_path):
                    continue
                temp_ckm = CheckpointManager(ckpt_path)
                if temp_ckm.detect() is not None:
                    resume_mode = True
                    ckm = temp_ckm
                    tag_from_dir = rd.replace("run_", "")
                    try:
                        detected_iter = temp_ckm.detect()
                        assert detected_iter is not None
                        ckpt_state = temp_ckm.load(detected_iter)
                        stored_tag = ckpt_state.get("extra", {}).get("run_tag")
                        run_tag = stored_tag or tag_from_dir
                    except Exception:
                        run_tag = tag_from_dir
                    logger.info(f"续跑模式：复用输出目录 {rd}")
                    break

# 创建输出目录（续跑复用已有目录，重跑/新跑创建新目录）
OUT_DIR = os.path.join(output_base, f"run_{run_tag}")
os.makedirs(OUT_DIR, exist_ok=True)

# 日志文件写入输出目录
log_file = os.path.join(OUT_DIR, "sisso.log")
fh = logging.FileHandler(log_file, encoding="utf-8")
fh.setLevel(getattr(logging, cfg["logging"]["level"].upper()))
fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
logger.addHandler(fh)
logger.info(f"输出目录: {OUT_DIR} (resume={resume_mode})")

# 初始化 CheckpointManager（指向 OUT_DIR/checkpoints/）
if ckm is None:
    ckpt_dir = os.path.join(OUT_DIR, ckpt_subdir)
    ckm = CheckpointManager(ckpt_dir)
ckpt_extra = {"run_tag": run_tag}

# ===================================================================
# 主流程
# ===================================================================
logger.info(
    f"Profile={args.profile} | device={device} | "
    f"sample_rows={cfg['data']['sample_rows']} | "
    f"sis_enabled={cfg['sis']['enabled']}"
)

# 1. 读取数据
data = pd.read_csv(os.path.join(CODE_DIR, cfg["data"]["data_path"]))
focus = pd.read_csv(os.path.join(CODE_DIR, cfg["data"]["focus_path"]))
if cfg["data"]["sample_rows"] > 0:
    data = data.head(cfg["data"]["sample_rows"])
    focus = focus.head(cfg["data"]["sample_rows"])
logger.info(f"数据: {data.shape[0]} 行 × {data.shape[1]} 列")

# 2. 数据集划分
data_split_cfg = cfg.get("data_split", {})
train_ratio = data_split_cfg.get("train_ratio", 0.7)
val_ratio = data_split_cfg.get("val_ratio", 0.15)

X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
    data,
    focus,
    train_ratio=train_ratio,
    val_ratio=val_ratio,
    seed=cfg["seed"],
)
logger.info(f"数据划分: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

# 2. 构建算子注册表
registry = OperatorRegistry()
register_all(registry)
op_names = cfg["expansion"]["operators"]
logger.info(f"算子: {op_names}")

# ===================================================================
# 3. 执行模式：单次搜索 vs 迭代搜索
# ===================================================================
fit_method = cfg["fitting"]["method"]
lambda_reg = cfg["fitting"]["analytical"]["lambda_reg"]

if cfg["iterative_search"]["enabled"]:
    # ---- 迭代搜索模式（§9.6.4）----
    max_feature_freq = cfg["expansion"].get("max_feature_freq", -1)
    complexity_penalty = cfg["fitting"].get("complexity_penalty", 1.0)
    max_complexity = cfg["expansion"].get("max_complexity", -1)
    target_dims_iter = cfg.get("target_dimensions")
    n_train = X_train.shape[0]

    # ---- Checkpoint 续跑决策（已在上面检测过）----
    resume = resume_mode and ckm is not None
    if resume:
        logger.info("断点续跑模式")
    elif cfg.get("checkpoint", {}).get("enabled", True):
        logger.info("未检测到断点，从头开始搜索")

    tree, data_sis, iter_dims, data_expanded = iterative_search(
        X_train,
        y_train,
        registry,
        op_names,
        device,
        iterative_config=cfg["iterative_search"],
        sis_config=cfg["sis"],
        fitting_config=cfg["fitting"],
        dims=cfg["dimensions"],
        max_features=cfg["expansion"]["max_features"],
        target_dimensions=target_dims_iter,
        max_feature_freq=max_feature_freq,
        max_complexity=max_complexity,
        X_val=X_val,
        y_val=y_val,
        complexity_penalty=complexity_penalty,
        ckpt_manager=ckm,
        resume=resume,
        ckpt_extra=ckpt_extra,
    )

    # 终末 checkpoint：覆盖保存最终完整状态（含 config）
    if ckm is not None:
        ckm.save(tree, tree.iteration_count, cfg)

    # 最终量纲过滤：有目标量纲时仅保留量纲匹配结果
    dimless_only = bool(cfg.get("target_dimensions") and iter_dims)
    top_nodes = tree.top_k(
        cfg["sis"]["top_n"],
        dimensionless_only=dimless_only,
        complexity_penalty=complexity_penalty,
        n_samples=n_train,
    )
    if dimless_only:
        # 同时获取未过滤的 top 1 用于对比日志
        all_top = tree.top_k(1, dimensionless_only=False)
        logger.info(
            f"量纲守卫已启用：仅保留无量纲特征。"
            f"全量最佳 R²={all_top[0].r2:.4f}（可能非无量纲）"
        )
    logger.info(f"\n=== 迭代搜索结束，共 {tree.iteration_count} 轮 ===")
    if not top_nodes and dimless_only:
        logger.warning(
            "量纲守卫: 无量纲特征数为 0！请启用 ternary 算子或增加迭代轮次，"
            "或设置 dim_mode=lenient 以查看非无量纲候选"
        )

    # ===================================================================
    # 量纲传播交叉验证：从简化表达式重算量纲 vs 算子追踪值
    # ===================================================================
    if top_nodes and iter_dims:
        # 基础特征量纲足矣：SymPy 表达式树遍历会将复合符号分解为基础符号。
        # 不需要对 iter_dims 全部调用 _simplify_expr（数万次 SymPy
        # 会因 lru_cache 驱逐导致卡死）。
        dim_lookup = dict(cfg["dimensions"])
        _n_warn = 0
        for node in top_nodes[:20]:
            if node.dimension is None:
                continue
            computed = compute_dim_from_expr(node.expression, dim_lookup)
            if computed is None:
                continue
            stored = list(node.dimension)
            diff = sum(abs(computed[i] - stored[i]) for i in range(7))
            if diff > 1e-6:
                _n_warn += 1
                if _n_warn <= 3:
                    logger.warning(
                        f"量纲不匹配: {node.simplified}  追踪={stored}  重算={computed}"
                    )
        if _n_warn > 3:
            logger.warning(
                f"量纲交叉验证: 共 {_n_warn}/{min(20, len(top_nodes))} 个不匹配"
            )
        else:
            logger.info(f"量纲交叉验证: Top {min(20, len(top_nodes))} 个特征全部通过")

    for i, node in enumerate(top_nodes[:5]):
        complexity = _expr_complexity(node.expression)
        logger.info(
            f"  Top{i + 1}: {node.simplified}  R²={node.r2:.4f}  (ops={complexity})"
        )

    # 导出 ResultTree JSON 用于实验报告
    tree_json_path = os.path.join(OUT_DIR, RESULT_TREE_FILE)
    with open(tree_json_path, "w", encoding="utf-8") as f:
        f.write(tree.to_json())
    logger.info(f"ResultTree 已写入: {tree_json_path}")

    # SO 后处理：对迭代搜索最终候选特征做多 term 组合
    so_config = cfg.get("sparsifying", {})
    so_expr = ""
    so_result = None
    if so_config.get("enabled", True) and data_sis is not None and not data_sis.empty:
        logger.info("=== 迭代搜索后 SO 步骤 ===")
        so = SparsifyingOperator(
            max_n_terms=so_config.get("max_n_terms", 3),
            min_r2_improvement=so_config.get("min_r2_improvement", 1e-6),
            device=device,
            dim_mode=so_config.get("dim_mode", "strict"),
            n_select=so_config.get("n_select", 15),
        )
        focus_np = y_train.to_numpy()
        so_kwargs = {"lambda_reg": lambda_reg}
        if cfg.get("target_dimensions") and iter_dims:
            so_kwargs["feature_dims"] = iter_dims
            so_kwargs["target_dim"] = cfg["target_dimensions"]
        if data_expanded is not None and not data_expanded.empty:
            so_kwargs["full_features"] = data_expanded
        so_result = so.find_sparse_model(data_sis, focus_np, **so_kwargs)

        best_single = top_nodes[0].r2 if top_nodes else 0
        logger.info(
            f"SO 多 term R²={so_result['r2']:.6f} vs "
            f"单特征最佳 R²={best_single:.4f} "
            f"(Δ={so_result['r2'] - best_single:+.4f})"
        )
        # 写入 SO 结果
        so_log_path = os.path.join(OUT_DIR, "so_result.json")
        with open(so_log_path, "w", encoding="utf-8") as f:
            json.dump(so_result, f, indent=2, ensure_ascii=False)
        logger.info(f"迭代搜索 SO 结果已写入: {so_log_path}")

        # 构建完整表达式用于终末输出
        if so_result.get("n_params", 0) > 0:
            so_coef = so_result["coef"]
            so_selected = so_result["selected"]
            so_terms = []
            for i in range(len(so_selected)):
                simplified_feat = _simplify_expr(so_selected[i])
                so_terms.append(f"{so_coef[i]:.6f}*({simplified_feat})")
            bias = so_coef[-1]
            so_terms.append(f"{bias:.6f}" if bias >= 0 else f"- {abs(bias):.6f}")
            so_expr = " + ".join(so_terms)
        else:
            so_expr = "（无有效组合）"

    # 显示结果表格 + 绘图
    if not top_nodes:
        logger.warning("无可展示的无量纲结果，跳过 display/plot")
    else:
        display_features = []
        for i, n in enumerate(top_nodes):
            fi = FeatureInformation(
                i + 1,
                pd.DataFrame({n.simplified: [0.0]}),
                n.coefficients,
                n.r2,
                n.loss,
            )
            display_features.append(fi)
        display_result(
            display_features, min(cfg["sis"]["top_n"], len(top_nodes)), OUT_DIR
        )

    if top_nodes:
        try:
            # 从 data_sis 中找到 best 表达式对应的列（原始列名未简化，需匹配）
            best_node = top_nodes[0]
            best_data = None
            if data_sis is None:
                raise RuntimeError("data_sis 为 None，无法获取最佳特征列")
            for col in data_sis.columns if not data_sis.empty else []:
                if _simplify_expr(col) == best_node.expression:
                    best_data = data_sis[col].values
                    break
            if best_data is not None:
                coefs = (
                    best_node.coefficients
                    if len(best_node.coefficients) > 1
                    else [*best_node.coefficients, 0.0]
                )
                # coefs = [slope, intercept], 传给 FeatureInformation 用于显示
                fi = FeatureInformation(
                    1,
                    pd.DataFrame({best_node.simplified: best_data}),
                    coefs[:2],
                    best_node.r2,
                    best_node.loss,
                )
                plot_result(fi, y_train.to_frame(), OUT_DIR)
            else:
                logger.warning("迭代搜索绘图跳过：无法在 data_sis 中定位 best 表达式列")
        except Exception as e:
            logger.warning(f"迭代搜索绘图失败: {e}")

    # 最终结论
    logger.info("=" * 60)
    if top_nodes:
        best_node = top_nodes[0]
        logger.info(f"迭代搜索最佳: {best_node.simplified}  R²={best_node.r2:.4f}")
    if so_result:
        logger.info(f"SO 多 term 最佳: q = {so_expr}  R²={so_result['r2']:.6f}")
    logger.info("=" * 60)

else:
    # ---- 单次搜索模式（§9.6.3）----
    target_dims = cfg.get("target_dimensions")
    max_feature_freq = cfg["expansion"].get("max_feature_freq", -1)
    max_complexity = cfg["expansion"].get("max_complexity", -1)
    max_levels = cfg["expansion"].get("max_levels", 1)

    if max_levels > 1:
        data_expanded, dims = expand_levels(
            X_train,
            registry,
            op_names,
            max_levels=max_levels,
            max_features=cfg["expansion"]["max_features"],
            dims=cfg["dimensions"],
            max_feature_freq=max_feature_freq,
            target_dimensions=target_dims,
            max_complexity=max_complexity,
        )
    else:
        data_expanded, dims = expand(
            X_train,
            registry,
            op_names,
            max_features=cfg["expansion"]["max_features"],
            dims=cfg["dimensions"],
            max_feature_freq=max_feature_freq,
            target_dimensions=target_dims,
            max_complexity=max_complexity,
        )
    logger.info(f"扩展后: {data_expanded.shape[1]} 个特征")

    if cfg["sis"]["enabled"]:
        sis_kwargs = {}
        if cfg.get("target_dimensions"):
            sis_kwargs["dims"] = dims
            sis_kwargs["target_dim"] = cfg["target_dimensions"]
        coll_threshold = cfg["sis"].get("collinearity_threshold", 0.0)
        if coll_threshold > 0:
            sis_kwargs["collinearity_threshold"] = coll_threshold
        data_sis = sis(
            data_expanded,
            y_train.to_numpy(),
            cfg["sis"]["top_n"],
            cfg["sis"]["epsilon"],
            **sis_kwargs,
        )
        logger.info(f"SIS 筛选后: {data_sis.shape[1]} 个特征")
    else:
        data_sis = data_expanded
        logger.info(f"SIS 已禁用，使用全部 {data_sis.shape[1]} 个特征")

    if not isinstance(data_sis, pd.DataFrame):
        raise TypeError("单次搜索路径始终返回 DataFrame")

    r2, coef, loss, _elapsed = fit(
        data_sis,
        y_train.to_numpy(),
        device,
        method=fit_method,
        lambda_reg=lambda_reg,
        reg_type=cfg["fitting"].get("reg_type", "ridge"),
        neural_num_epochs=cfg["fitting"]["neural"]["num_epochs"],
        neural_batch_size=cfg["fitting"]["neural"]["batch_size"],
        neural_lr=cfg["fitting"]["neural"]["lr"],
        neural_generator_seed=cfg["fitting"]["neural"]["generator_seed"],
    )
    logger.info(f"拟合完成 ({fit_method}): {len(r2)} 个特征")

    top_n = cfg["sis"]["top_n"]
    results = sort_result(
        data_sis.to_numpy(),
        data_sis.columns.to_numpy(),
        r2,
        coef,
        loss,
        top_n,
    )
    for i, r in enumerate(results[:5]):
        logger.info(f"  Top{i + 1}: {r.get_full_name()}  R²={r.get_r2():.4f}")

    # ---- SO 步骤：残差驱动多 term 组合搜索（§9.6.3 扩展）----
    so_config = cfg.get("sparsifying", {})
    so_expr = ""
    so_result = None
    if so_config.get("enabled", True):
        logger.info("=== 稀疏算子 (SO) 步骤 ===")
        so = SparsifyingOperator(
            max_n_terms=so_config.get("max_n_terms", 3),
            min_r2_improvement=so_config.get("min_r2_improvement", 1e-6),
            device=device,
            dim_mode=so_config.get("dim_mode", "strict"),
            n_select=so_config.get("n_select", 15),
        )
        focus_np = y_train.to_numpy()
        so_kwargs = {"lambda_reg": lambda_reg}
        if cfg.get("target_dimensions") and dims:
            so_kwargs["feature_dims"] = dims
            so_kwargs["target_dim"] = cfg["target_dimensions"]
        so_kwargs["full_features"] = data_expanded
        so_result = so.find_sparse_model(data_sis, focus_np, **so_kwargs)

        # 记录 SO 结果
        logger.info(
            f"SO 多 term 模型: R²={so_result['r2']:.6f}, "
            f"Loss={so_result['loss']:.6f}, "
            f"项数={so_result['n_params']}, "
            f"特征={so_result['selected']}"
        )

        # 与单特征最佳对比
        best_single = results[0].get_r2() if results else 0
        logger.info(
            f"SO 提升: R² {best_single:.4f} → {so_result['r2']:.4f} "
            f"(Δ={so_result['r2'] - best_single:+.4f})"
        )

        # 构建完整表达式字符串
        if so_result.get("n_params", 0) > 0:
            so_coef = so_result["coef"]
            so_selected = so_result["selected"]
            so_terms = []
            for i in range(len(so_selected)):
                simplified_feat = _simplify_expr(so_selected[i])
                so_terms.append(f"{so_coef[i]:.6f}*({simplified_feat})")
            bias = so_coef[-1]
            so_terms.append(f"{bias:.6f}" if bias >= 0 else f"- {abs(bias):.6f}")
            so_expr = " + ".join(so_terms)
            logger.info(f"SO 表达式: q = {so_expr}")
        else:
            so_expr = "（无有效组合）"

        # 写入结果文件
        so_log_path = os.path.join(OUT_DIR, "so_result.log")
        with open(so_log_path, "w", encoding="utf-8") as f:
            f.write("SO Multi-term Model\n")
            f.write(f"Expression: q = {so_expr}\n")
            f.write(f"R²: {so_result['r2']:.6f}\n")
            f.write(f"Loss: {so_result['loss']:.6f}\n")
            f.write(f"Terms: {so_result['n_params']}\n")
            f.write(f"Selected features: {so_result['selected']}\n")
            f.write("History:\n")
            for h in so_result["history"]:
                f.write(
                    f"  {h['n_params']}-term: R²={h['r2']:.6f} "
                    f"features={h['selected']}\n"
                )
        logger.info(f"SO 结果已写入: {so_log_path}")

    display_result(results, top_n, OUT_DIR)
    try:
        plot_result(results[0], y_train.to_frame(), OUT_DIR)
    except Exception as e:
        logger.warning(f"绘图失败: {e}")

    # 最终结论
    logger.info("=" * 60)
    logger.info(
        f"单特征最佳: {results[0].get_full_name()}  R²={results[0].get_r2():.4f}"
    )
    if so_result and so_result.get("n_params", 0) > 0:
        logger.info(f"SO 多 term 最佳: {so_expr}  R²={so_result['r2']:.6f}")
    logger.info("=" * 60)

logger.info("完成")
