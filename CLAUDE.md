# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Repo Is

University AI course labs covering: Python fundamentals (list operations, Collatz, Caesar cipher, quicksort), rational number arithmetic + numerical integration (CLI + OOP), logistic regression (loan default prediction via full ML pipeline), backpropagation (manual NumPy NN with ReLU vs linear activation), and AI for Science symbolic regression (SISSO algorithm for nanoparticle growth kinetics). The most substantial work is the logistic regression lab (`第三次上机实验/`), which is a complete ML pipeline.

## Project Structure

```
ai4science/               # AI for Science: SISSO symbolic regression for nanoparticle growth kinetics
├── main.py               # CLI entry: argparse + config-driven pipeline orchestration
├── configs.yaml           # Dual-profile config (local/cluster) with Pydantic validation
├── configs.py             # Pydantic models for all config sections
├── full_local.json        # Example overrides file
├── core/                  # Infrastructure
│   ├── sisso_solver.py    # SISSOSolver: top-level coordinator (expand→SIS→SO→fit)
│   ├── feature_information.py # Feature metadata data class
│   ├── operators.py       # BaseOperator ABC + OperatorRegistry
│   ├── dimension.py       # 7-dim SI dimension vector [M,L,T,I,Θ,N,J]
│   ├── simplify_str.py    # SymPy expression simplification (lru_cache 65536)
│   ├── timer.py           # Runtime measurement utility
│   └── checkpoint.py      # PBS-safe checkpoint (atomic write + SHA256)
├── operators/             # Pluggable feature space operators
│   ├── __init__.py        # register_all() registry builder
│   ├── power.py           # x², x³, √x, ∛x, 1/x
│   ├── binary.py          # Pairwise multiplication (a*b, self-product)
│   ├── ternary.py         # 3-way combinations C(n,3)
│   └── math_ops.py        # log, exp, sin, cos (dimension-guarded)
├── pipeline/              # SISSO pipeline stages
│   ├── expansion.py       # Feature construction: expand() + expand_levels()
│   ├── sis_ana.py         # Deterministic independence screening (Pearson)
│   ├── sparsifying.py     # SO step: residual-driven multi-term search
│   ├── fitting.py         # Coefficient fitting: analytical + neural + multi-variable
│   ├── sorting.py         # R² ranking + SymPy simplification
│   ├── display.py         # Log file output
│   └── plotting.py        # q_pred vs q_real scatter
├── search/                # Iterative search
│   ├── iterative.py       # Main loop + expand_next strategies + stop criteria
│   └── result_tree.py     # ExpressionNode + ResultTree (JSON-serializable)
├── tests/                 # Unit tests
└── legacy/                # Pre-refactoring flat modules

第三次上机实验/          # Main ML lab: logistic regression on loan default data
├── configs.yaml         # Hyperparameters and pipeline config
├── configs.py           # Pydantic-validated config loader (load_experiment_config_from_yaml)
├── utils.py             # DataUtils preprocessing class (date, subGrade, employment length)
├── Logic.ipynb          # Full experiment notebook (training→eval→inference→analysis)
├── data/                # train_sub.csv, val_sub.csv, test_sub.csv, test_sub_infer.csv
├── artifacts/           # Model weights, evaluation reports, CSVs
└── result/              # Alternative copy of experiment files

第四次上机实验/          # Backpropagation lab: linear vs ReLU NN comparison
└── experiment_bp.py     # Manual NumPy backprop, 2-hidden-layer networks

第二次上机实验/实验三/   # Rational numbers & numerical integration
├── rational.py          # Procedural CLI: add/sub/mul/div with (n/d) format
├── rational2.py         # OOP Rational class: immutable, operator overloading, 6 comparison ops
├── integrator1.py       # Numerical integration: Trapezoidal, Simpson, Gauss-Legendre (with test)
└── integrator2.py       # Numerical integration: same 3 methods, fixed n=200 test

第一次上机实验/          # Python basics
├── 实验一/
│   ├── task1.py         # Mortgage repayment calculator (等额本息)
│   ├── task2.py         # Triangle angle via law of cosines
│   └── task3.py         # List operations (slice, append, pop, sort)
└── 实验二/
    ├── task1.py         # Collatz conjecture (3n+1) sequence
    ├── task2.py         # Caesar cipher with user offset
    ├── task3.py         # Set/dict comprehension exercises
    └── task4.py         # Quicksort + binary search implementations
```

## Key Architecture (ai4science / SISSO Symbolic Regression Lab)

- **Two execution modes** (orchestrated by `main.py`):
  - **Single search**: `expand()` → `sis()` → `fit()` → `sort_result()` + `SO` → `display()` → `plot()`
  - **Iterative search** (`search/iterative.py`): loop of expand→SIS→fit→sort with expand_next strategies (append/replace/hybrid) and stop criteria (max_iter/r2_threshold/sliding_window). Results stored in `ResultTree` (JSON-serializable, tracks expression lineage).
- **SISSOSolver** (`core/sisso_solver.py`): OOP wrapper encapsulating full SISSO flow in a single `fit()` call. Chain-configurable: `solver.set_sis().set_sparsifying().set_expansion()`.
- **Feature expansion** (`pipeline/expansion.py`):
  - `expand()`: Single-pass, all operators applied to original features.
  - `expand_levels()`: Rung-level build (FeatureEngineer style), each level's operators independently applied to previous level output.
  - **Algebraic dedup**: SymPy simplification catches trivial identities (A×B/A → B).
  - **Frequency penalty**: limits base feature recurrence in composite expressions.
  - **Dimension guard**: only keeps features matching target dimension.
  - **Memory guard**: `max_features` limit per profile.
- **Dimension system** (`core/dimension.py`): 7-vector SI dimensions [M, L, T, I, Θ, N, J]. Operators auto-propagate dimensions (add for multiply, subtract for divide, scale for power). log/exp/trig are dimension-guarded (dimensionless input only).
- **SIS** (`pipeline/sis_ana.py`): Standardized Pearson `X_std^T @ y_std` + top-N. Optional dimension guard + collinearity filter (greedy redundancy removal).
- **SO — Sparse Operator** (`pipeline/sparsifying.py`): Residual-driven greedy multi-term search. Iteratively correlates candidates with residual, adds best feature, refits via multi-variable least squares. Configurable `max_n_terms` and `min_r2_improvement`.
- **Coefficient fitting** (`pipeline/fitting.py`):
  - `analytical_solving()`: 2×2 closed-form normal equation for single-feature fits.
  - `analytical_solving_multi()`: Multi-variable `torch.linalg.solve` for N features + bias.
  - `net_solving()`: SGD on `nn.Linear(1, 1)` with MSELoss.
- **Feature diversity** (§9.6.5): Algebraic dedup + frequency penalty + collinearity filter + dimension guard.
- **Checkpoint** (`core/checkpoint.py`): PBS-safe atomic write + SHA256 inline checksum. Saves expressions + config only (not matrices).
- **Data**: `data.csv` (5 features: Ω, γ, R, α, kT), `focus.csv` (target growth exponent q).

## Key Architecture (Logistic Regression Lab)

- **Config system**: `configs.yaml` → `load_experiment_config_from_yaml()` returns a validated dict via Pydantic (`ExperimentConfig`). Override any nested key by passing `{"section": {"key": val}}` as the `overrides` parameter.
- **Preprocessing**: `DataUtils` class in `utils.py` — date parsing, credit history feature engineering, subGrade→int mapping, employment length mapping. A single `pipeline()` call returns `(processed_df, issue_date_min)`. **All splits share training-set statistics.**
- **Training**: `LogisticRegression` (1-layer `nn.Linear` with L1/L2 penalty). Trains baseline + weighted (`pos_weight=imbalance`) models with early stopping. Best model saved with SHA256 + optional HMAC integrity files.
- **Threshold tuning**: Grid search over thresholds, picks highest recall within FPR constraint (`max_acceptable_fpr`).
- **Evaluation**: ROC/PR curves, calibration plot, stratified metrics per feature group, bootstrap 95% CI, confusion matrix.
- **Artifact signing**: `write_integrity_files()` / `verify_integrity_files()` — creates `.sha256` and `.sig` (HMAC-SHA256) companions for every saved `.pth` file. Key read from `MODEL_SIGNING_KEY_HEX` env var.
- **Inference**: Cell 18+ of `Logic.ipynb` — loads saved artifact (model + scaler + threshold + feature schema), verifies SHA256 + HMAC integrity, restores preprocessing state, and runs forward pass on `test_sub_infer.csv`. Outputs `inference_result.csv` with `pred_prob` and `pred_label` columns, independent of ground-truth labels.

## Key Architecture (Backpropagation Lab)

- **Two network classes**: `ReluNeuralNetwork` vs `LinearNeuralNetwork` — identical 3-layer structure (input → hidden1=16 → hidden2=16 → output=4), same Xavier initialization, same softmax output. The only difference is the activation: `relu()` vs identity (linear pass-through).
- **Manual forward/backward**: Entirely NumPy-based. `forward()` computes activations layer by layer. `backward()` implements the chain rule manually, computing gradients for all weights and biases, then updates via SGD.
- **Data generation** (`experiment_bp.py`):
  - `generate_linear_data()`: 4 classes, each centered on a distinct feature dimension. Linearly separable.
  - `generate_nonlinear_data()`: 4 classes with distinct geometries — concentric rings (inner/outer), crescent, and spiral — plus noise dimensions.
- **Educational insight**: The linear NN cannot exceed ~0.5–0.6 accuracy on nonlinear data because stacked linear transforms remain linear. ReLU NN reaches 0.95+ by fitting complex manifold structures.

## Common Commands

```bash
# AI for Science: SISSO symbolic regression
cd ai4science && python main.py
cd ai4science && python main.py --profile local --override sparsifying.enabled=false
cd ai4science && python main.py --override expansion.max_levels=2

# Using the SISSOSolver API
cd ai4science && python -c "
from core.sisso_solver import SISSOSolver
import pandas as pd
solver = SISSOSolver(pd.read_csv('data/data.csv'), pd.read_csv('data/focus.csv'))
solver.set_sparsifying(max_n_terms=3).fit()
"

# Logistic regression (via Jupyter)
cd 第三次上机实验 && jupyter nbconvert --execute Logic.ipynb
# Or open Logic.ipynb in VS Code/Jupyter and run all cells

# Backpropagation experiment
cd 第四次上机实验 && python experiment_bp.py linear
cd 第四次上机实验 && python experiment_bp.py nonlinear

# Rational number arithmetic (CLI)
cd 第二次上机实验/实验三 && python rational.py --op add --x "(2/3)" --y "(-70/40)"

# Run rational tests
cd 第二次上机实验/实验三 && python rational.py test

# Rational OOP (self-tests on import)
cd 第二次上机实验/实验三 && python rational2.py

# Numerical integration
cd 第二次上机实验/实验三 && python integrator1.py
cd 第二次上机实验/实验三 && python integrator2.py

# Python basics
cd 第一次上机实验/实验一 && python task1.py
cd 第一次上机实验/实验二 && python task1.py
```

## Dependencies

PyTorch, pandas, numpy, scikit-learn, matplotlib, seaborn, pydantic, PyYAML, tqdm, python-dotenv.

## Important Patterns

- **Data leakage prevention**: date baseline, fill-value medians, and scaler statistics are all computed **from training set only**, then applied to val/test.
- **Reproducibility**: Set `runtime.seed` and `runtime.deterministic` in configs.yaml. `train_loader` uses its own `torch.Generator` seeded independently.
- **Configuration-driven**: All tunable parameters live in `configs.yaml`, not in code. Use the `overrides` dict pattern to override at call time.
- **Artifact integrity**: Every saved `.pth` has companion `.sha256` and `.sig` files. Verification happens on reload. Set `MODEL_SIGNING_KEY_HEX` to enable HMAC (hardened against tampering); without it, only SHA256 checksums are used.

## Testing Patterns

- **No test framework**: Tests are inline `test()` functions defined at module level, invoked via `if __name__ == "__main__": test()`:
  - `rational.py` — `test_all_functions()` with hardcoded assertions for add/sub/mul/div.
  - `rational2.py` — `test()` with 11 eval/assert pairs covering all 4 operations + 6 comparison operators.
  - `integrator1.py` / `integrator2.py` — `test()` comparing numerical integration against analytical antiderivative (tolerance 1e-3).
- **Interactive-first**: Some first-lab tasks (`task1.py`, `task2.py`) use `input()` for user interaction rather than automated tests.
