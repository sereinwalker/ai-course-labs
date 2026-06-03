# AI Course Labs

中国科学技术大学人工智能课程实验代码合集。覆盖 Python 基础、数值计算、机器学习、神经网络、AI for Science 符号回归、语音识别、Transformer 情感分析。

## 项目结构

```
ai-course-labs/
├── ai4science/                    # SISSO 符号回归框架（完整 OOP 版本）
│   ├── core/                      # 基类 + 工具（量纲系统、算子基类、计时器）
│   ├── operators/                 # 6 种特征算子（幂、二元、三元、数学函数）
│   ├── pipeline/                  # 流水线（扩展、SIS、拟合、排序、显示、绘图）
│   ├── search/                    # 迭代搜索 + 结果树
│   └── tests/                     # 30+ 单元测试
├── ai4science_simple/             # SISSO 简化版（实验报告用）
├── 第一次上机实验/                  # Python 基础
│   ├── 实验一/                     # 按揭计算器、三角形角度、列表操作
│   └── 实验二/                     # Collatz 猜想、凯撒密码、快排
├── 第二次上机实验/实验三/            # 有理数运算 + 数值积分
├── 第三次上机实验/                  # 逻辑回归（贷款违约预测）
├── 第四次上机实验/                  # 反向传播（线性 vs ReLU 对比）
├── RNN/                           # 语音识别（THCHS-30 + Speech Commands）
└── transformer情感分类/             # BERT 情感分析
```

## 实验概览

| 实验 | 内容 | 技术栈 |
|------|------|--------|
| Python 基础 | 按揭计算器、Collatz、凯撒密码、快排 | Python |
| 有理数 & 数值积分 | 有理数四则运算（CLI+OOP）、三种数值积分方法 | Python, NumPy |
| 逻辑回归 | 完整 ML pipeline：预处理→训练→阈值调优→评估→推理 | PyTorch, sklearn |
| 反向传播 | 手动 NumPy NN，ReLU vs 线性激活对比 | NumPy |
| SISSO 符号回归 | 特征扩展→SIS 筛选→系数拟合→迭代搜索→量纲守卫 | PyTorch, SymPy |
| RNN 语音识别 | THCHS-30 语音识别 + Speech Commands 命令识别 | PyTorch, torchaudio |
| Transformer 情感分析 | BERT 微调，IMDB 情感分类 | PyTorch, Transformers |

## 核心亮点

### SISSO 符号回归（AI for Science）
- **量纲守卫系统**：7 维 SI 量纲向量 `[M, L, T, I, Θ, N, J]`，算子自动传播量纲，自动剪除无物理意义的表达式
- **SymPy 延迟化简策略**：仅在最终 top-N 简化，避免 10 万级特征 × SymPy 的耗时
- **迭代搜索**：多轮扩展→筛选→拟合循环，带 min_rounds 保护机制
- **解析解 + 神经网络双拟合器**，支持批处理加速

### 逻辑回归
- **配置驱动**：Pydantic 校验的 YAML 配置，支持运行时覆盖
- **防数据泄露**：所有统计量从训练集计算
- **制品签名**：SHA256 + HMAC 完整性校验

### 反向传播
- 纯 NumPy 手动实现链式法则
- 直观对比 ReLU vs 线性激活的表示能力差异

## 快速开始

```bash
# SISSO 符号回归
cd ai4science
pip install -r requirements.txt
python main.py --profile local

# 逻辑回归（Jupyter Notebook）
cd 第三次上机实验
jupyter nbconvert --execute Logic.ipynb

# 反向传播对比
cd 第四次上机实验
python experiment_bp.py linear
python experiment_bp.py nonlinear
```

## 环境要求

- Python 3.9+
- PyTorch, NumPy, pandas, scikit-learn, matplotlib, seaborn
- SymPy, pydantic, PyYAML, psutil, transformers, torchaudio
