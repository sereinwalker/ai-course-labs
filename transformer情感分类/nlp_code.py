"""
基于 Transformer 的情感分析实验
=============================
第 8 章 综合实验：使用 Transformer 编码器对 IMDB 影评进行情感二分类。
对比不同句子向量维度 (100 vs 200) 对分类准确率的影响。

工作流程：
  准备数据 (prepare_data) -> 定义模型 (TransformerSentenceEncoder)
  -> 训练 (train_model) -> 评估 (eval_model)

CLI 用法：
  python nlp_code.py           # 默认：续练模式，产物累积至 outputs/1/
  python nlp_code.py --retrain # 从零重练，产物分离至 outputs/2/

  目录结构：
    outputs/
    ├── 1/                          # 首次运行 / 续练累积
    │   ├── comparison/              # 对比图像、CSV
    │   ├── logs/                    # 实验日志
    │   └── checkpoints/             # 断点、Optuna DB、缓存
    │       ├── model_100dim.safetensors
    │       ├── optuna_study.db
    │       └── comparison_cache.json
    └── 2/                          # --retrain 产物分离
        ├── comparison/
        ├── logs/
        └── checkpoints/
"""

import csv
import hashlib
import json
import logging
import random
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

matplotlib.use("Agg")  # 非交互后端，兼容无 GUI 环境
import matplotlib.pyplot as plt
import optuna
from safetensors.torch import load_file as st_load
from safetensors.torch import save_file as st_save

# ---------------------------------------------------------------------------
# 日志配置
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 超参数
# ---------------------------------------------------------------------------
BATCH_SIZE = 64  # 基线批次大小（Optuna 将搜索 32/64/128）
GRADIENT_ACCUMULATION_STEPS = 1
EPOCHS = 20  # 手册建议 10~100，需配合早停（见 EarlyStopping）
LEARNING_RATE = 1e-4  # 基线学习率（Optuna 将搜索 1e-5~1e-3）
N_HEAD = 4  # 注意力头数（参与调优）
NUM_LAYERS = 2  # Transformer 编码器层数（参与调优）
EMBED_DIM = 128  # 词嵌入维度（= d_model，参与调优）
DIM_FEEDFORWARD = 512  # FFN 中间层维度（固定，不参与调优）
DROPOUT = 0.1  # Dropout 比率（基线值，Optuna 将搜索 0.1~0.5）
MAX_LEN = 256  # 最大序列长度（参与调优）
WEIGHT_DECAY = 0.01  # 权重衰减（AdamW 默认值，参与调优）
SCHEDULER_TYPE = "linear"  # 学习率调度器: "linear" | "cosine"
MAX_POSITION = 512  # PE 表最大位置数（固定，必须 ≥ 所有 max_len）

# COMPARISON_CONFIGS: 固定基线参考，用于与 Optuna 调优结果对照
COMPARISON_CONFIGS = [
    {
        "name": "100d_default",
        "vector_dim": 100,
        "BATCH_SIZE": BATCH_SIZE,
        "EPOCHS": EPOCHS,
        "EMBED_DIM": EMBED_DIM,
        "N_HEAD": N_HEAD,
        "NUM_LAYERS": NUM_LAYERS,
        "DROPOUT": DROPOUT,
        "LEARNING_RATE": LEARNING_RATE,
        "DIM_FEEDFORWARD": DIM_FEEDFORWARD,
        "MAX_LEN": MAX_LEN,
        "WEIGHT_DECAY": WEIGHT_DECAY,
        "SCHEDULER_TYPE": SCHEDULER_TYPE,
    },
    {
        "name": "200d_default",
        "vector_dim": 200,
        "BATCH_SIZE": BATCH_SIZE,
        "EPOCHS": EPOCHS,
        "EMBED_DIM": EMBED_DIM,
        "N_HEAD": N_HEAD,
        "NUM_LAYERS": NUM_LAYERS,
        "DROPOUT": DROPOUT,
        "LEARNING_RATE": LEARNING_RATE,
        "DIM_FEEDFORWARD": DIM_FEEDFORWARD,
        "MAX_LEN": MAX_LEN,
        "WEIGHT_DECAY": WEIGHT_DECAY,
        "SCHEDULER_TYPE": SCHEDULER_TYPE,
    },
]

# ---------------------------------------------------------------------------
# 运行环境
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
NUM_WORKERS = 4 if torch.cuda.is_available() else 0
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "IMDB_datasets" / "hf_imdb"
TOKENIZER_DIR = ROOT / "tokenizer-bert-base-uncased"
if not TOKENIZER_DIR.exists():
    logger.warning(f"Tokenizer not found at {TOKENIZER_DIR}, will attempt download")
CHECKPOINT_DIR: Path | None = None  # __main__ 中设为 outputs/N/checkpoints/
CACHE_FILE: Path | None = (
    None  # __main__ 中设为 CHECKPOINT_DIR / "comparison_cache.json"
)
CUDA_AVAILABLE = torch.cuda.is_available()


# 预 tokenize 后的张量（供对比实验中不同 batch_size 重建 DataLoader）
_tokenized_data: dict = {}


def set_seed(seed: int = 42) -> None:
    """固定随机种子以保证结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


set_seed()


# ---------------------------------------------------------------------------
# 文本清洗
# ---------------------------------------------------------------------------
def clean_text(texts: list[str]) -> list[str]:
    """
    对 IMDB 影评执行基础文本清洗：
      - 去除 HTML 标签（如 <br />）
      - 将连续空白符（含换行、制表符）归一化为单个空格
      - 去除首尾空格
    """
    cleaned = []
    for text in texts:
        text = re.sub(r"<[^>]+>", " ", text)  # 去除 HTML 标签
        text = re.sub(r"\s+", " ", text)  # 连续空白 → 单空格
        text = text.strip()
        cleaned.append(text)
    return cleaned


# ---------------------------------------------------------------------------
# 数据加载与预处理
# ---------------------------------------------------------------------------
def prepare_data():
    """加载 IMDB parquet 数据集 -> tokenize -> 构建 DataLoader。"""
    try:
        logger.info("Loading IMDB dataset...")
        train_data = pd.read_parquet(DATA_DIR / "train-00000-of-00001.parquet")
        test_data = pd.read_parquet(DATA_DIR / "test-00000-of-00001.parquet")
    except FileNotFoundError as e:
        logger.error(f"Dataset not found: {e}")
        raise

    # 提取文本列表
    train_list = train_data["text"].to_list()
    test_list = test_data["text"].to_list()

    # 文本清洗（去除 HTML 标签、冗余空白等）
    logger.info("Cleaning text...")
    train_list = clean_text(train_list)
    test_list = clean_text(test_list)

    # Tokenize
    logger.info("Tokenizing with BERT tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))

    train_encodings = tokenizer(
        train_list,
        padding=True,
        max_length=MAX_LEN,
        truncation=True,
        return_tensors="pt",
    )
    test_encodings = tokenizer(
        test_list,
        padding=True,
        max_length=MAX_LEN,
        truncation=True,
        return_tensors="pt",
    )

    # 标签（IMDB: 0=neg, 1=pos）
    train_labels = torch.tensor(train_data["label"].tolist(), dtype=torch.long)
    test_labels = torch.tensor(test_data["label"].tolist(), dtype=torch.long)

    # 保存 tokenized 结果供后续不同 batch_size 重建 DataLoader
    _tokenized_data.update(
        {
            "train": (
                train_encodings["input_ids"],
                train_encodings["attention_mask"],
                train_labels,
            ),
            "test": (
                test_encodings["input_ids"],
                test_encodings["attention_mask"],
                test_labels,
            ),
        }
    )

    # 构建 DataLoader
    train_loader, test_loader = _build_loaders(BATCH_SIZE)

    vocab_size = tokenizer.vocab_size

    logger.info(f"Train size: {len(train_data)}, Test size: {len(test_data)}")
    logger.info(f"Vocab size: {vocab_size}")

    return train_loader, test_loader, vocab_size


def _build_loaders(batch_size: int):
    """用全局 _tokenized_data 以指定 batch_size 重建 DataLoader。"""
    (train_ids, train_mask, train_lbls), (test_ids, test_mask, test_lbls) = (
        _tokenized_data["train"],
        _tokenized_data["test"],
    )
    train_loader = DataLoader(
        TensorDataset(train_ids, train_mask, train_lbls),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=CUDA_AVAILABLE,
        num_workers=NUM_WORKERS,
    )
    test_loader = DataLoader(
        TensorDataset(test_ids, test_mask, test_lbls),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=CUDA_AVAILABLE,
        num_workers=NUM_WORKERS,
    )
    return train_loader, test_loader


def _create_train_val_loaders(batch_size: int, val_ratio: float = 0.2):
    """从 _tokenized_data 的 train 分割出训练/验证 DataLoader（默认 80/20）。"""
    train_ids, train_mask, train_lbls = _tokenized_data["train"]
    n_total = len(train_lbls)
    n_val = int(n_total * val_ratio)
    indices = torch.randperm(n_total, generator=torch.Generator().manual_seed(42))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]
    _train_loader = DataLoader(
        TensorDataset(
            train_ids[train_idx], train_mask[train_idx], train_lbls[train_idx]
        ),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=CUDA_AVAILABLE,
        num_workers=NUM_WORKERS,
    )
    _val_loader = DataLoader(
        TensorDataset(train_ids[val_idx], train_mask[val_idx], train_lbls[val_idx]),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=CUDA_AVAILABLE,
        num_workers=NUM_WORKERS,
    )
    return _train_loader, _val_loader


# ---------------------------------------------------------------------------
# 位置编码（Sinusoidal Positional Encoding）
# ---------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    """
    Sinusoidal 位置编码（Attention Is All You Need, Sec 3.5）。
    使用固定频率的正弦/余弦函数，无需学习参数。
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)  # 不参与梯度计算，随设备自动迁移

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model)"""
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


# ---------------------------------------------------------------------------
# Transformer 句子编码器
# ---------------------------------------------------------------------------
class TransformerSentenceEncoder(nn.Module):
    """
    用 Transformer Encoder 将输入句子编码为固定维度向量。
    取第一个 token ([CLS]) 的输出作为句子向量。
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        output_dim: int = 100,
        dropout: float = 0.1,
        max_len: int = 256,
    ):
        super().__init__()

        self.max_len = max_len
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_encoder = PositionalEncoding(embed_dim, MAX_POSITION, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.projection = nn.Linear(embed_dim, output_dim)
        self.layer_norm = nn.LayerNorm(output_dim)
        self.classifier = nn.Linear(output_dim, 2)

        self._init_weights()

    def _init_weights(self):
        """BERT 风格初始化：权重 normal_(0, 0.02)，LayerNorm 默认保留 weight=1, bias=0"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """
        Args:
            input_ids:      (batch, seq_len)
            attention_mask: (batch, seq_len), 1=有效, 0=填充
        Returns:
            sentence_vector: (batch, output_dim)
            logits:          (batch, 2)
        """
        # 截断到 self.max_len（使 Optuna 的 max_len 参数实际控制序列长度）
        input_ids = input_ids[:, : self.max_len]
        attention_mask = attention_mask[:, : self.max_len]

        # 嵌入层，缩放 sqrt(d_model) 使 embedding 和 PE 量级一致
        x = self.embedding(input_ids) * (self.embedding.embedding_dim**0.5)
        x = self.pos_encoder(x)

        # Transformer 编码器（src_key_padding_mask: True=填充位置）
        attn_mask = attention_mask == 0
        x = self.transformer(x, src_key_padding_mask=attn_mask)

        # 取 [CLS] token 输出作为句子向量
        sentence_vector = x[:, 0, :]

        projected = self.projection(sentence_vector)
        sentence_vector = torch.tanh(self.layer_norm(projected))

        logits = self.classifier(sentence_vector)
        return sentence_vector, logits


# ---------------------------------------------------------------------------
# 前向传播验证
# ---------------------------------------------------------------------------
def verify_forward_pass():
    """训练前检验模型能否正常前向传播。"""
    model = TransformerSentenceEncoder(vocab_size=vocab_size, output_dim=100).to(device)
    logger.info("Testing model forward pass...")
    for batch in train_loader:
        input_ids, attention_mask, labels = [
            x.to(device, non_blocking=True) for x in batch
        ]
        sentence_vector, logits = model(input_ids, attention_mask)
        logger.info(f"Sentence vector shape: {sentence_vector.shape}")
        logger.info(f"Logits shape: {logits.shape}")
        break
    del model


# ---------------------------------------------------------------------------
# 早停法（手册 8.2.6：epoch 需配合早停法动态调整）
# ---------------------------------------------------------------------------
class EarlyStopping:
    """监控 loss，连续 `patience` 个 epoch 无改善则提前停止训练。"""

    def __init__(self, patience: int = 3, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def __call__(self, current_loss: float) -> None:
        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


# ---------------------------------------------------------------------------
# 断点续练
# ---------------------------------------------------------------------------
def _checkpoint_path_base(vector_dim: int, config_sig: str = "") -> Path:
    """获取断点文件前缀路径（不含扩展名），按 vector_dim + 配置签名区分。"""
    if CHECKPOINT_DIR is None:
        raise RuntimeError("CHECKPOINT_DIR 未初始化，请通过 nlp_code.py 主入口运行")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{config_sig}" if config_sig else ""
    return CHECKPOINT_DIR / f"model_{vector_dim}dim{suffix}"


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    loss_history,
    epoch,
    vector_dim,
    early_stopper,
    config_sig="",
    scaler=None,
    embed_dim=EMBED_DIM,
    nhead=N_HEAD,
    num_layers=NUM_LAYERS,
):
    """
    保存训练断点及早停状态。
    权重存 .safetensors（零拷贝），其余元数据存 .pt。
    embed_dim/nhead/num_layers 用于断点恢复时校验模型结构一致性。
    """
    base = _checkpoint_path_base(vector_dim, config_sig)
    safe_path = base.with_suffix(".safetensors")
    meta_path = base.with_suffix(".pt")

    # 权重 → safetensors
    st_save(model.state_dict(), str(safe_path))

    # 元数据 → torch（含优化器状态、模型结构参数）
    ckpt = {
        "epoch": epoch,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "loss_history": loss_history,
        "vector_dim": vector_dim,
        "embed_dim": embed_dim,
        "nhead": nhead,
        "num_layers": num_layers,
        "early_stop_counter": early_stopper.counter if early_stopper else 0,
        "early_stop_best_loss": early_stopper.best_loss
        if early_stopper
        else float("inf"),
    }
    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()
    torch.save(ckpt, meta_path)
    logger.info(f"Checkpoint saved (epoch {epoch}) -> {base}.*")


def load_checkpoint(
    model,
    optimizer,
    scheduler,
    vector_dim,
    config_sig="",
    embed_dim=EMBED_DIM,
    nhead=N_HEAD,
    num_layers=NUM_LAYERS,
):
    """
    从 .safetensors + .pt 加载断点，返回 (起始 epoch, loss_history, early_stop_state, scaler_state)。

    校验 checkpoint 中保存的模型结构超参是否与传入值一致，
    不一致则跳过加载以防止模型结构不匹配导致的崩溃。
    """
    base = _checkpoint_path_base(vector_dim, config_sig)
    safe_path = base.with_suffix(".safetensors")
    meta_path = base.with_suffix(".pt")

    if not safe_path.exists() or not meta_path.exists():
        return 0, [], None, None

    meta_ckpt = torch.load(meta_path, map_location=device, weights_only=True)

    # 先检查结构超参是否匹配，再加载权重
    for key, attr in [
        ("embed_dim", embed_dim),
        ("nhead", nhead),
        ("num_layers", num_layers),
        ("vector_dim", vector_dim),
    ]:
        if meta_ckpt.get(key) != attr:
            logger.warning(
                f"Checkpoint {key} mismatch: saved={meta_ckpt.get(key)}, "
                f"current={attr} — skipping load"
            )
            return 0, [], None, None

    model.load_state_dict(st_load(str(safe_path)))
    logger.info(f"Checkpoint loaded <- {base}.*")

    optimizer.load_state_dict(meta_ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(meta_ckpt["scheduler_state_dict"])

    early_stop_state = {
        "counter": meta_ckpt.get("early_stop_counter", 0),
        "best_loss": meta_ckpt.get("early_stop_best_loss", float("inf")),
    }
    scaler_state = meta_ckpt.get("scaler_state_dict")
    return meta_ckpt["epoch"], meta_ckpt["loss_history"], early_stop_state, scaler_state


# ---------------------------------------------------------------------------
# 结果缓存（相同配置自动跳过重跑）
# ---------------------------------------------------------------------------
def _config_signature(cfg: dict) -> str:
    """生成配置的 MD5 签名（排除 name 字段，仅超参变化时缓存才失效）。"""
    items = sorted((k, v) for k, v in cfg.items() if k != "name")
    return hashlib.md5(str(items).encode()).hexdigest()


def _load_cache() -> dict:
    """加载 JSON 结果缓存；文件不存在时返回空字典。"""
    if CACHE_FILE is not None and CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    return {}


def _save_cache(cache: dict) -> None:
    """将结果缓存写回 JSON 文件，供下次对比实验跳过已完成的配置。"""
    if CACHE_FILE is None:
        raise RuntimeError("CACHE_FILE 未初始化，请通过 nlp_code.py 主入口运行")
    CACHE_FILE.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# 模型训练
# ---------------------------------------------------------------------------
def train_model(
    vector_dim: int = 100,
    use_early_stopping: bool = True,
    resume: bool = True,
    force_retrain: bool = False,
    train_loader: DataLoader | None = None,
    val_loader: DataLoader | None = None,
    config_sig: str = "",
    hyperparams: dict | None = None,
):
    """
    训练 TransformerSentenceEncoder，支持断点续练和主动重练。

    Args:
        vector_dim: 句子向量输出维度（100 或 200）
        use_early_stopping: 是否启用早停
        resume: 若 True 且存在断点文件，自动续练
        force_retrain: 若 True，忽略已有断点从头训练（仍会保存新断点）
        train_loader: 外部传入的训练 DataLoader
        val_loader: 验证集 DataLoader
        config_sig: 配置签名，用于区分不同超参组合的断点
        hyperparams: 覆盖模块级超参的字典
    Returns:
        model, loss_history, val_loss_history
    """
    hp = hyperparams or {}
    _embed_dim = hp.get("EMBED_DIM", EMBED_DIM)
    _nhead = hp.get("N_HEAD", N_HEAD)
    _num_layers = hp.get("NUM_LAYERS", NUM_LAYERS)
    _dim_feedforward = hp.get("DIM_FEEDFORWARD", DIM_FEEDFORWARD)
    _dropout = hp.get("DROPOUT", DROPOUT)
    _max_len = hp.get("MAX_LEN", MAX_LEN)
    _learning_rate = hp.get("LEARNING_RATE", LEARNING_RATE)
    _epochs = hp.get("EPOCHS", EPOCHS)
    _scheduler_type = hp.get("SCHEDULER_TYPE", SCHEDULER_TYPE)
    _batch_size = hp.get("BATCH_SIZE", BATCH_SIZE)
    _grad_accum_steps = hp.get(
        "GRADIENT_ACCUMULATION_STEPS", GRADIENT_ACCUMULATION_STEPS
    )
    _weight_decay = hp.get("WEIGHT_DECAY", WEIGHT_DECAY)

    _train_loader = (
        train_loader if train_loader is not None else _build_loaders(_batch_size)[0]
    )

    model = TransformerSentenceEncoder(
        vocab_size=vocab_size,
        embed_dim=_embed_dim,
        nhead=_nhead,
        num_layers=_num_layers,
        dim_feedforward=_dim_feedforward,
        output_dim=vector_dim,
        dropout=_dropout,
        max_len=_max_len,
    ).to(device)

    amp_enabled = CUDA_AVAILABLE
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=_learning_rate, weight_decay=_weight_decay)

    optimizer_steps_per_epoch = max(len(_train_loader) // _grad_accum_steps, 1)
    total_steps = optimizer_steps_per_epoch * _epochs
    scheduler_fn = {
        "linear": get_linear_schedule_with_warmup,
        "cosine": get_cosine_schedule_with_warmup,
    }[_scheduler_type]
    scheduler = scheduler_fn(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    # 断点续练
    start_epoch = 0
    loss_history = []
    val_loss_history = []
    early_stop_state = None
    scaler_state = None
    if resume and not force_retrain:
        start_epoch, loss_history, early_stop_state, scaler_state = load_checkpoint(
            model,
            optimizer,
            scheduler,
            vector_dim,
            config_sig,
            embed_dim=_embed_dim,
            nhead=_nhead,
            num_layers=_num_layers,
        )
        if scaler is not None and scaler_state is not None:
            scaler.load_state_dict(scaler_state)
    if force_retrain:
        logger.info("force_retrain=True — starting from scratch")

    if start_epoch >= _epochs:
        logger.info(
            f"Checkpoint already trained {start_epoch} epochs "
            f"(current EPOCHS={_epochs}) — nothing to do"
        )
        return model, loss_history, val_loss_history

    logger.info(
        f"Training vector_dim={vector_dim} (resume from epoch {start_epoch})..."
    )
    early_stopper = (
        EarlyStopping(patience=max(2, _epochs // 5)) if use_early_stopping else None
    )
    # 恢复早停状态，使续练后已积累的 patience 计数器不丢失
    if early_stopper is not None and early_stop_state is not None:
        early_stopper.counter = early_stop_state["counter"]
        early_stopper.best_loss = early_stop_state["best_loss"]

    for epoch in range(start_epoch, _epochs):
        try:
            model.train()
            total_loss = 0.0
            optimizer.zero_grad()

            pbar = tqdm(_train_loader, desc=f"Epoch {epoch + 1}/{_epochs}", leave=False)
            for step, batch in enumerate(pbar):
                input_ids, attention_mask, labels = [
                    x.to(device, non_blocking=True) for x in batch
                ]

                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    _, logits = model(input_ids, attention_mask)
                    loss = criterion(logits, labels)
                    loss = loss / _grad_accum_steps

                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                if (step + 1) % _grad_accum_steps == 0:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                total_loss += loss.item() * _grad_accum_steps
                pbar.set_postfix(loss=loss.item() * _grad_accum_steps)

            avg_loss = total_loss / len(_train_loader)
            loss_history.append(avg_loss)

            # 验证损失
            if val_loader is not None:
                model.eval()
                val_total = 0.0
                with torch.no_grad():
                    for batch in val_loader:
                        input_ids, attention_mask, labels = [
                            x.to(device, non_blocking=True) for x in batch
                        ]
                        _, logits = model(input_ids, attention_mask)
                        val_total += criterion(logits, labels).item()
                val_avg = val_total / len(val_loader)
                val_loss_history.append(val_avg)
                model.train()
            else:
                val_avg = float("nan")

            logger.info(
                f"Epoch {epoch + 1}/{_epochs} - Train Loss: {avg_loss:.4f}"
                f"{f', Val Loss: {val_avg:.4f}' if val_loader is not None else ''}"
            )

        except KeyboardInterrupt:
            logger.warning("Ctrl+C caught, saving partial checkpoint...")
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                loss_history,
                epoch,
                vector_dim,
                early_stopper=early_stopper,
                config_sig=config_sig,
                scaler=scaler,
                embed_dim=_embed_dim,
                nhead=_nhead,
                num_layers=_num_layers,
            )
            logger.info(
                "Partial checkpoint saved. Resume by re-running with resume=True."
            )
            return model, loss_history, val_loss_history

        # 每个 epoch 保存一次断点
        save_checkpoint(
            model,
            optimizer,
            scheduler,
            loss_history,
            epoch + 1,
            vector_dim,
            early_stopper=early_stopper,
            config_sig=config_sig,
            scaler=scaler,
            embed_dim=_embed_dim,
            nhead=_nhead,
            num_layers=_num_layers,
        )

        # 早停检查
        if early_stopper is not None:
            early_stopper(val_avg if val_loader is not None else avg_loss)
            if early_stopper.early_stop:
                logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                save_checkpoint(
                    model,
                    optimizer,
                    scheduler,
                    loss_history,
                    epoch + 1,
                    vector_dim,
                    early_stopper=early_stopper,
                    config_sig=config_sig,
                    scaler=scaler,
                    embed_dim=_embed_dim,
                    nhead=_nhead,
                    num_layers=_num_layers,
                )
                break

    return model, loss_history, val_loss_history


# ---------------------------------------------------------------------------
# 模型评估
# ---------------------------------------------------------------------------
def eval_model(
    vector_dim: int = 100,
    config_sig: str = "",
    force_retrain: bool = False,
    hyperparams: dict | None = None,
):
    """
    训练模型 -> 提取句子向量 -> LogisticRegression 分类。

    Args:
        vector_dim: 句子向量输出维度（100 或 200）
        config_sig: 配置签名，用于断点隔离
        force_retrain: 是否忽略断点强制重练
        hyperparams: 超参字典（覆盖模块级默认值）
    Returns:
        train_accuracy: 训练集准确率
        test_accuracy:  测试集准确率
        test_f1: 测试集 F1 分数
        train_loss_history: 每个 epoch 的平均训练 loss
        val_loss_history:   每个 epoch 的平均验证 loss
        confusion_matrix: 测试集混淆矩阵
    """
    # 从训练集切分验证集（80/20），使用配置中指定的 batch_size（如有）
    _bs = hyperparams.get("BATCH_SIZE", BATCH_SIZE) if hyperparams else BATCH_SIZE
    _train_loader, _val_loader = _create_train_val_loaders(_bs)
    _test_loader = _build_loaders(_bs)[1]

    train_features, test_features = [], []
    train_labels_list, test_labels_list = [], []

    model, train_losses, val_losses = train_model(
        vector_dim,
        train_loader=_train_loader,
        val_loader=_val_loader,
        config_sig=config_sig,
        force_retrain=force_retrain,
        hyperparams=hyperparams,
    )
    logger.info(f"Extracting features with vector_dim={vector_dim}...")

    model.eval()
    with torch.no_grad():
        for batch in tqdm(_train_loader, desc="Extracting train features", leave=False):
            input_ids, attention_mask, labels = [
                x.to(device, non_blocking=True) for x in batch
            ]
            vectors, _ = model(input_ids, attention_mask)
            train_features.append(vectors)
            train_labels_list.append(labels)

        for batch in tqdm(_test_loader, desc="Extracting test features", leave=False):
            input_ids, attention_mask, labels = [
                x.to(device, non_blocking=True) for x in batch
            ]
            vectors, _ = model(input_ids, attention_mask)
            test_features.append(vectors)
            test_labels_list.append(labels)

    train_features = torch.cat(train_features, dim=0).cpu().numpy()
    train_labels = torch.cat(train_labels_list, dim=0).cpu().numpy()
    test_features = torch.cat(test_features, dim=0).cpu().numpy()
    test_labels = torch.cat(test_labels_list, dim=0).cpu().numpy()

    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)

    logreg = LogisticRegression(max_iter=1000)
    logreg.fit(train_features, train_labels)

    train_preds = logreg.predict(train_features)
    test_preds = logreg.predict(test_features)

    train_accuracy = accuracy_score(train_labels, train_preds)
    test_accuracy = accuracy_score(test_labels, test_preds)
    test_f1 = f1_score(test_labels, test_preds)
    cm = confusion_matrix(test_labels, test_preds).tolist()

    return (
        float(train_accuracy),
        float(test_accuracy),
        float(test_f1),
        train_losses,
        val_losses,
        cm,
    )


# ---------------------------------------------------------------------------
# Optuna 超参数搜索（手册 8.2.6：使用优化库减少手动调参成本）
# ---------------------------------------------------------------------------
def run_optuna(n_trials: int = 30, vector_dim: int = 100):
    """
    Optuna 自动调优搜索。
    搜索空间: lr, batch_size, dropout, weight_decay, embed_dim, nhead, num_layers, max_len
    固定: dim_feedforward=512
    每个 trial 训练 8 epoch，用提取向量 + LogisticRegression 评估。
    """
    logger.info("=" * 50)
    logger.info(f"Starting Optuna optimization ({n_trials} trials, {vector_dim}dim)...")
    logger.info("=" * 50)

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
        nhead = trial.suggest_categorical("nhead", [2, 4])
        # 只建议能被 nhead 整除的 embed_dim
        embed_dim = trial.suggest_categorical(
            "embed_dim", [d for d in [64, 128, 256] if d % nhead == 0]
        )
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        num_layers = trial.suggest_int("num_layers", 1, 4)
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True)
        max_len = trial.suggest_categorical("max_len", [128, 256, 512])

        model = TransformerSentenceEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=512,
            output_dim=vector_dim,
            dropout=dropout,
            max_len=max_len,
        ).to(device)

        amp_enabled = CUDA_AVAILABLE
        scaler = torch.amp.GradScaler("cuda") if amp_enabled else None
        criterion = nn.CrossEntropyLoss()
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        # 从训练集划分验证集（禁止用测试集做调参）
        _train_loader, _val_loader = _create_train_val_loaders(batch_size)
        _grad_accum_steps = GRADIENT_ACCUMULATION_STEPS
        optuna_epochs = 8  # 搜索阶段固定 8 epoch，足以排序超参优劣
        opt_steps_per_epoch = max(len(_train_loader) // _grad_accum_steps, 1)
        steps = opt_steps_per_epoch * optuna_epochs
        sched = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * steps),
            num_training_steps=steps,
        )

        model.train()
        epoch_pbar = tqdm(
            range(optuna_epochs),
            desc=f"Trial {trial.number + 1}/{n_trials}",
            leave=True,
            position=1,
        )
        for epoch in epoch_pbar:
            optimizer.zero_grad()
            batch_pbar = tqdm(
                _train_loader,
                desc=f"Epoch {epoch + 1}/{optuna_epochs}",
                leave=True,
                position=2,
            )
            for step, batch in enumerate(batch_pbar):
                input_ids, attention_mask, labels = [
                    x.to(device, non_blocking=True) for x in batch
                ]
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    _, logits = model(input_ids, attention_mask)
                    loss = criterion(logits, labels)
                    loss = loss / _grad_accum_steps
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                if (step + 1) % _grad_accum_steps == 0:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                    sched.step()
                    optimizer.zero_grad()
                batch_pbar.set_postfix(loss=f"{loss.item() * _grad_accum_steps:.4f}")
            epoch_pbar.set_postfix(
                loss=f"{loss.item() * GRADIENT_ACCUMULATION_STEPS:.4f}"
            )

            # 快速验证准确率（用模型自身分类头），供 MedianPruner 剪枝
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for batch in _val_loader:
                    input_ids, attention_mask, labels = [
                        x.to(device, non_blocking=True) for x in batch
                    ]
                    _, logits = model(input_ids, attention_mask)
                    preds = logits.argmax(dim=1)
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
            val_acc = correct / total
            trial.report(val_acc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
            model.train()

        # 提取特征 + LogisticRegression（与 eval_model 一致）
        model.eval()
        train_vecs, val_vecs = [], []
        train_lbls, val_lbls = [], []
        with torch.no_grad():
            for batch in _train_loader:
                input_ids, attention_mask, labels = [
                    x.to(device, non_blocking=True) for x in batch
                ]
                vectors, _ = model(input_ids, attention_mask)
                train_vecs.append(vectors)
                train_lbls.append(labels)
            for batch in _val_loader:
                input_ids, attention_mask, labels = [
                    x.to(device, non_blocking=True) for x in batch
                ]
                vectors, _ = model(input_ids, attention_mask)
                val_vecs.append(vectors)
                val_lbls.append(labels)

        X_train = torch.cat(train_vecs).cpu().numpy()
        y_train = torch.cat(train_lbls).cpu().numpy()
        X_val = torch.cat(val_vecs).cpu().numpy()
        y_val = torch.cat(val_lbls).cpu().numpy()
        scaler = StandardScaler().fit(X_train)
        X_train_s = scaler.transform(X_train)
        X_val_s = scaler.transform(X_val)
        clf = LogisticRegression(max_iter=1000).fit(X_train_s, y_train)
        return float(accuracy_score(y_val, clf.predict(X_val_s)))

    if CHECKPOINT_DIR is None:
        raise RuntimeError("CHECKPOINT_DIR 未初始化，请通过 nlp_code.py 主入口运行")
    optuna_db = CHECKPOINT_DIR / "optuna_study.db"
    study = optuna.create_study(
        storage=f"sqlite:///{optuna_db}",
        study_name=f"transformer_sentiment_{vector_dim}d",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
    )
    # 续练时只跑未完成的 trial，避免重复
    n_completed = len(
        [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    )
    remaining = max(0, n_trials - n_completed)
    if remaining == 0:
        logger.info(f"Optuna: {n_completed}/{n_trials} trials already complete, skip")
    else:
        logger.info(f"Optuna: {n_completed}/{n_trials} done, running {remaining} more")
        try:
            study.optimize(objective, n_trials=remaining, show_progress_bar=True)
        except KeyboardInterrupt:
            logger.warning(
                f"Optuna search interrupted ({len(study.trials)} trials done)"
            )

    if len(study.trials) == 0:
        logger.warning("No trials completed — returning default params")
        return {}

    logger.info(
        f"Best trial #{study.best_trial.number}, accuracy: {study.best_value:.4f}"
    )
    for k, v in study.best_trial.params.items():
        logger.info(f"  {k}: {v}")

    # 导出所有 trial 的参数和精度到 CSV
    trials_csv = CHECKPOINT_DIR / f"optuna_trials_{vector_dim}d.csv"
    with open(trials_csv, "w", encoding="utf-8", newline="") as f:
        fieldnames = ["trial", "value"] + list(study.best_trial.params.keys())
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for t in study.trials:
            if t.state == optuna.trial.TrialState.COMPLETE:
                row = {"trial": t.number, "value": t.value}
                row.update(t.params)
                w.writerow(row)
    logger.info(f"All trial results -> {trials_csv}")

    # plotly 交互式可视化 → HTML
    _plot_dir = CHECKPOINT_DIR / "optuna_plots"
    _plot_dir.mkdir(parents=True, exist_ok=True)
    optuna.visualization.plot_param_importances(study).write_html(
        str(_plot_dir / f"param_importances_{vector_dim}d.html")
    )
    optuna.visualization.plot_parallel_coordinate(study).write_html(
        str(_plot_dir / f"parallel_coordinate_{vector_dim}d.html")
    )
    optuna.visualization.plot_optimization_history(study).write_html(
        str(_plot_dir / f"optimization_history_{vector_dim}d.html")
    )
    logger.info(f"Optuna interactive plots -> {_plot_dir}")

    best = study.best_trial.params
    params = {
        "lr": best["lr"],
        "nhead": best["nhead"],
        "embed_dim": best["embed_dim"],
        "dropout": best["dropout"],
        "num_layers": best["num_layers"],
        "batch_size": best["batch_size"],
        "weight_decay": best["weight_decay"],
        "max_len": best["max_len"],
    }
    cache_path = CHECKPOINT_DIR / f"optuna_best_params_{vector_dim}dim.json"
    cache_path.write_text(json.dumps(params, indent=2), encoding="utf-8")
    logger.info(f"Optuna best params ({vector_dim}dim) saved to {cache_path}")
    return params


# ---------------------------------------------------------------------------
# 超参数敏感性分析（基于 Optuna 最佳结果派生对比配置）
# ---------------------------------------------------------------------------
def _generate_sensitivity_configs(
    best_params: dict, vector_dim: int = 200
) -> list[dict]:
    """
    在 Optuna 最佳超参基础上，每个超参生成若干对照点。
    控制变量法：每次只改一个超参，其余与最优配置相同。
    """
    if not best_params:
        logger.warning("No best params available — skipping sensitivity configs")
        return []
    base = {
        "vector_dim": vector_dim,
        "BATCH_SIZE": best_params["batch_size"],
        "EPOCHS": 20,
        "EMBED_DIM": best_params["embed_dim"],
        "N_HEAD": best_params["nhead"],
        "NUM_LAYERS": best_params["num_layers"],
        "DROPOUT": best_params["dropout"],
        "LEARNING_RATE": best_params["lr"],
        "DIM_FEEDFORWARD": 512,
        "WEIGHT_DECAY": best_params["weight_decay"],
        "MAX_LEN": best_params["max_len"],
        "SCHEDULER_TYPE": SCHEDULER_TYPE,
    }
    prefix = f"{vector_dim}d_"
    configs = [{"name": f"{prefix}best", **base}]

    # 学习率
    for mult in [0.1, 0.3, 0.5, 0.7, 2, 5]:
        configs.append(
            {
                "name": f"{prefix}lr_x{mult}",
                **base,
                "LEARNING_RATE": best_params["lr"] * mult,
            }
        )

    # 词嵌入维度
    for dim in [64, 128, 256]:
        if dim == best_params["embed_dim"]:
            continue
        h = best_params["nhead"]
        adj_dim = (dim // h) * h
        if adj_dim < h:
            adj_dim = h
        if adj_dim != best_params["embed_dim"]:
            configs.append({"name": f"{prefix}emb_{dim}", **base, "EMBED_DIM": adj_dim})

    # 注意力头数
    for h in [2, 4, 8]:
        if h != best_params["nhead"] and best_params["embed_dim"] % h == 0:
            configs.append({"name": f"{prefix}head_{h}", **base, "N_HEAD": h})

    # Batch Size
    for bs in [32, 64, 128, 256]:
        if bs != base["BATCH_SIZE"]:
            configs.append({"name": f"{prefix}bs_{bs}", **base, "BATCH_SIZE": bs})

    # Dropout
    for d in [0.05, 0.2, 0.35, 0.5]:
        if abs(d - best_params["dropout"]) > 1e-6:
            configs.append({"name": f"{prefix}drop_{d:.2f}", **base, "DROPOUT": d})

    # 编码器层数
    for n_layers in [
        max(best_params["num_layers"] - 2, 1),
        min(best_params["num_layers"] + 2, 6),
    ]:
        if n_layers != best_params["num_layers"]:
            configs.append(
                {"name": f"{prefix}layers_{n_layers}", **base, "NUM_LAYERS": n_layers}
            )

    # 权重衰减
    for wd in [1e-4, 1e-3, 0.01, 0.1]:
        if abs(wd - best_params["weight_decay"]) > 1e-9:
            configs.append({"name": f"{prefix}wd_{wd:.0e}", **base, "WEIGHT_DECAY": wd})

    # 最大序列长度
    for max_len in [128, 256, 512]:
        if max_len != base["MAX_LEN"]:
            configs.append(
                {"name": f"{prefix}maxlen_{max_len}", **base, "MAX_LEN": max_len}
            )

    # 训练轮次
    for epochs in [10, 50, 100]:
        if epochs != base["EPOCHS"]:
            configs.append(
                {"name": f"{prefix}epoch_{epochs}", **base, "EPOCHS": epochs}
            )

    # 学习率调度器
    for sched in ["linear", "cosine"]:
        if sched != base["SCHEDULER_TYPE"]:
            configs.append(
                {"name": f"{prefix}sched_{sched}", **base, "SCHEDULER_TYPE": sched}
            )

    return configs


# ---------------------------------------------------------------------------
# 超参数对比实验
# ---------------------------------------------------------------------------
def run_hyperparameter_comparison(
    output_dir: Path,
    sensitivity_configs: list | None = None,
    force_retrain: bool = False,
):
    """
    遍历所有超参数配置依次训练并评估，生成对比 CSV 和分组柱状图。
    COMPARISON_CONFIGS 作为默认基线自动归入每组图的对照点。
    相同签名已缓存的结果会自动跳过重跑。
    """
    configs = list(COMPARISON_CONFIGS)
    if sensitivity_configs:
        configs.extend(sensitivity_configs)

    cache = _load_cache()
    results = []
    logger.info("=" * 60)
    logger.info(f"Starting hyperparameter comparison ({len(configs)} configs)")
    logger.info("=" * 60)

    pbar = tqdm(configs, desc="Hyperparameter comparison")
    for cfg in pbar:
        sig = _config_signature(cfg)
        if sig in cache:
            pbar.set_postfix_str(f"{cfg['name']} — cached, skip")
            results.append(cache[sig])
            continue

        pbar.set_postfix_str(cfg["name"])

        train_acc, test_acc, f1, train_losses, val_losses, cm = eval_model(
            cfg["vector_dim"],
            config_sig=sig,
            force_retrain=force_retrain,
            hyperparams=cfg,
        )

        entry = {
            "name": cfg["name"],
            "vector_dim": cfg["vector_dim"],
            "train_acc": train_acc,
            "test_acc": test_acc,
            "f1": f1,
            "losses": train_losses,
            "val_losses": val_losses,
            "confusion_matrix": cm,
            **{k: v for k, v in cfg.items() if k not in ("name", "vector_dim")},
        }
        cache[sig] = entry
        _save_cache(cache)
        results.append(entry)

    COMPARISON_DIR = output_dir / "comparison"
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results)
    csv_path = COMPARISON_DIR / "results.csv"
    df.to_csv(csv_path, index=False, float_format="%.4f")
    logger.info(f"Comparison CSV -> {csv_path}")

    # ---- 可视化 ----
    names = [r["name"] for r in results]
    n = len(names)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(max(14, n * 0.4), 16))
    bar_width = 0.3

    # 左: 准确率
    x = np.arange(n)
    ax1.bar(
        x - bar_width / 2,
        [r["train_acc"] for r in results],
        bar_width,
        label="Train Acc",
        color="steelblue",
    )
    ax1.bar(
        x + bar_width / 2,
        [r["test_acc"] for r in results],
        bar_width,
        label="Test Acc",
        color="coral",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Accuracy Comparison")
    ax1.legend(fontsize=8)
    ax1.set_ylim(0, 1)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.6)

    # 中: F1
    ax2.bar(x, [r["f1"] for r in results], 0.5, color="mediumseagreen")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
    ax2.set_ylabel("F1 Score")
    ax2.set_title("F1 Score Comparison")
    ax2.set_ylim(0, 1)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.6)

    # 右: Loss 曲线下降对比（实线=训练集，虚线=验证集）
    cmap = plt.colormaps["Set1" if n <= 9 else "tab10"]
    colors = [cmap(i) for i in range(n)]
    max_epochs = max(
        max(len(r.get("val_losses", r["losses"])) for r in results),
        1,
    )
    for r, color in zip(results, colors):
        epochs = range(1, len(r["losses"]) + 1)
        ax3.plot(
            epochs,
            r["losses"],
            "o-",
            color=color,
            label=f"{r['name']} (train)",
            linewidth=2,
            markersize=4,
        )
        val_l = r.get("val_losses", [])
        if val_l:
            ax3.plot(
                range(1, len(val_l) + 1),
                val_l,
                "s--",
                color=color,
                label=f"{r['name']} (val)",
                linewidth=1.5,
                markersize=3,
                alpha=0.7,
            )
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Loss")
    ax3.set_title("Train/Val Loss Curves")
    ax3.legend(fontsize=7, ncol=2)
    ax3.set_xticks(range(1, max_epochs + 1))
    ax3.grid(True, linestyle="--", alpha=0.6)

    for ax in (ax1, ax2):
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=7)

    plt.tight_layout()
    fig_path = COMPARISON_DIR / "comprehensive.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Comparison plot -> {fig_path}")

    # ---- 混淆矩阵网格图 ----
    cf_results = [r for r in results if "confusion_matrix" in r]
    if cf_results:
        n_cf = len(cf_results)
        cols = min(n_cf, 5)
        rows = (n_cf + cols - 1) // cols
        fig_cm, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
        axes_flat = axes.flatten() if n_cf > 1 else [axes]
        for i, (r, ax) in enumerate(zip(cf_results, axes_flat)):
            cm = np.array(r["confusion_matrix"])
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Neg", "Pos"])
            ax.set_yticklabels(["Neg", "Pos"])
            total = cm.sum()
            for r2 in range(2):
                for c2 in range(2):
                    v = cm[r2, c2]
                    ax.text(
                        c2,
                        r2,
                        f"{v}\n({v / total * 100:.1f}%)",
                        ha="center",
                        va="center",
                        color="white" if v > cm.max() / 2 else "black",
                        fontsize=10,
                    )
            ax.set_title(
                f"{r['name']}\nAcc={r['test_acc']:.3f}, F1={r['f1']:.3f}", fontsize=9
            )
            ax.set_ylabel("True")
            ax.set_xlabel("Pred")
        for j in range(i + 1, len(axes_flat)):
            axes_flat[j].axis("off")
        plt.tight_layout()
        cm_path = COMPARISON_DIR / "confusion_matrix.png"
        fig_cm.savefig(cm_path, dpi=150, bbox_inches="tight")
        plt.close(fig_cm)
        logger.info(f"Confusion matrix grid -> {cm_path}")

    # ---- 按超参横向分组对比 ----
    param_pattern = re.compile(r"^(\d+d)_([a-z]+)_(.+)$")
    best_pattern = re.compile(r"^(\d+d)_best$")
    default_pattern = re.compile(r"^(\d+d)_default$")
    prefix_data: dict = {}
    ungrouped: list = []

    for r in results:
        name = r["name"]
        m = best_pattern.match(name)
        if m:
            pre = m.group(1)
            prefix_data.setdefault(pre, {})["best"] = r
            continue
        m = default_pattern.match(name)
        if m:
            pre = m.group(1)
            prefix_data.setdefault(pre, {})["default"] = r
            continue
        m = param_pattern.match(name)
        if m:
            pre, param_cat, val = m.groups()
            group = prefix_data.setdefault(pre, {}).setdefault(param_cat, [])
            group.append(r)
            continue
        ungrouped.append(r)

    param_labels = {
        "lr": "LR",
        "emb": "Embed Dim",
        "head": "N Head",
        "bs": "Batch Size",
        "drop": "Dropout",
        "layers": "Layers",
        "wd": "Weight Decay",
        "maxlen": "Max Len",
        "epoch": "Epochs",
        "sched": "Scheduler",
    }

    def _plot_group(
        names, train_accs, test_accs, f1s, losses, val_losses, title, save_path
    ):
        """生成 3 面板对比图（准确率柱状图 / F1 柱状图 / Loss 曲线），保存到 save_path。"""
        m = len(names)
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(max(12, m * 2.2), 4.5))
        bar_width = 0.3
        x = np.arange(m)
        ax1.bar(
            x - bar_width / 2,
            train_accs,
            bar_width,
            label="Train Acc",
            color="steelblue",
        )
        ax1.bar(
            x + bar_width / 2, test_accs, bar_width, label="Test Acc", color="coral"
        )
        ax1.set_xticks(x)
        ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
        ax1.set_ylabel("Accuracy")
        ax1.set_title(f"{title} — Accuracy")
        ax1.legend(fontsize=8)
        ax1.set_ylim(0, 1)
        ax1.grid(True, axis="y", linestyle="--", alpha=0.6)
        ax2.bar(x, f1s, 0.5, color="mediumseagreen")
        ax2.set_xticks(x)
        ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
        ax2.set_ylabel("F1 Score")
        ax2.set_title(f"{title} — F1")
        ax2.set_ylim(0, 1)
        ax2.grid(True, axis="y", linestyle="--", alpha=0.6)
        cmap = plt.colormaps["Set1" if m <= 9 else "tab10"]
        colors = [cmap(i) for i in range(m)]
        max_epochs = max(
            (max(len(lh), len(vl)) for lh, vl in zip(losses, val_losses)),
            default=1,
        )
        for i in range(m):
            epochs = range(1, len(losses[i]) + 1)
            ax3.plot(
                epochs,
                losses[i],
                "o-",
                color=colors[i],
                label=f"{names[i]} (train)",
                linewidth=2,
                markersize=4,
            )
            if val_losses[i]:
                ax3.plot(
                    range(1, len(val_losses[i]) + 1),
                    val_losses[i],
                    "s--",
                    color=colors[i],
                    label=f"{names[i]} (val)",
                    linewidth=1.5,
                    markersize=3,
                    alpha=0.7,
                )
        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("Loss")
        ax3.set_title(f"{title} — Loss Curves")
        ax3.legend(fontsize=7, ncol=2)
        ax3.set_xticks(range(1, max_epochs + 1))
        ax3.grid(True, linestyle="--", alpha=0.6)
        for ax in (ax1, ax2):
            for container in ax.containers:
                ax.bar_label(container, fmt="%.3f", fontsize=7)
        plt.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"  -> {save_path}")

    for prefix, groups in sorted(prefix_data.items()):
        default = groups.get("default")
        best = groups.get("best")
        for param_cat, items in sorted(groups.items()):
            if param_cat in ("best", "default") or param_cat not in param_labels:
                continue
            plot_items = []
            if default:
                plot_items.append(default)
            if best:
                plot_items.append(best)
            plot_items.extend(items)
            _plot_group(
                [r["name"] for r in plot_items],
                [r["train_acc"] for r in plot_items],
                [r["test_acc"] for r in plot_items],
                [r["f1"] for r in plot_items],
                [r["losses"] for r in plot_items],
                [r.get("val_losses", []) for r in plot_items],
                title=f"{prefix} — {param_labels[param_cat]}",
                save_path=COMPARISON_DIR / f"{prefix}_{param_cat}.png",
            )
            # 每组敏感性结果存独立 CSV
            group_csv = COMPARISON_DIR / f"{prefix}_{param_cat}.csv"
            pd.DataFrame(
                [
                    {
                        "name": r["name"],
                        "train_acc": r["train_acc"],
                        "test_acc": r["test_acc"],
                        "f1": r["f1"],
                    }
                    for r in plot_items
                ]
            ).to_csv(group_csv, index=False, float_format="%.4f")
            logger.info(f"  -> {group_csv}")

    if ungrouped:
        _plot_group(
            [r["name"] for r in ungrouped],
            [r["train_acc"] for r in ungrouped],
            [r["test_acc"] for r in ungrouped],
            [r["f1"] for r in ungrouped],
            [r["losses"] for r in ungrouped],
            [r.get("val_losses", []) for r in ungrouped],
            title="Base Configs",
            save_path=COMPARISON_DIR / "base.png",
        )

    # ---- 按维度输出排序表 ----
    for dim in sorted(set(r["vector_dim"] for r in results), reverse=True):
        dim_results = [r for r in results if r["vector_dim"] == dim]
        dim_results.sort(key=lambda r: r["test_acc"], reverse=True)
        logger.info("=" * 60)
        logger.info(f"[{dim}d] Results sorted by test_acc")
        logger.info(
            f"{'Rank':>4s}  {'Name':>20s}  {'Train':>6s}  {'Test':>6s}  {'F1':>6s}"
        )
        logger.info("-" * 50)
        for rank, r in enumerate(dim_results, 1):
            logger.info(
                f"{rank:4d}  {r['name']:>20s}  {r['train_acc']:.4f}  "
                f"{r['test_acc']:.4f}  {r['f1']:.4f}"
            )
        logger.info("=" * 60)

    return df


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Transformer 情感分析实验")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="忽略已有断点，从头重新训练所有模型",
    )
    args = parser.parse_args()

    # 数字顺序目录: outputs/1/, outputs/2/, ...
    #   --retrain: 新建下一个编号目录（产物分离）
    #   默认续练:  复用最新的已有目录（产物累积）
    outputs_parent = ROOT / "outputs"
    outputs_parent.mkdir(parents=True, exist_ok=True)
    existing_dirs = sorted(
        (d for d in outputs_parent.iterdir() if d.is_dir() and d.name.isdigit()),
        key=lambda d: int(d.name),
    )
    if args.retrain:
        run_number = (int(existing_dirs[-1].name) + 1) if existing_dirs else 1
        OUTPUT_DIR = outputs_parent / str(run_number)
        logger.info("--retrain 已启用，产物分离至 outputs/%s", run_number)
    else:
        if existing_dirs:
            OUTPUT_DIR = existing_dirs[-1]
            run_number = int(OUTPUT_DIR.name)
        else:
            OUTPUT_DIR = outputs_parent / "1"
            run_number = 1
        logger.info("续练模式，产物累积至 outputs/%s", run_number)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 日志文件（追加模式，续练时同一目录的日志会追加到同一文件）
    LOG_DIR = OUTPUT_DIR / "logs"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _file_handler = logging.FileHandler(LOG_DIR / "experiment.log", encoding="utf-8")
    _file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"
        )
    )
    logger.addHandler(_file_handler)
    logger.info("日志文件: %s", LOG_DIR / "experiment.log")

    # 覆盖 CHECKPOINT_DIR 为 outputs/N/checkpoints/：
    #   续练（默认）→ outputs/1/checkpoints/（不分离，累计旧断点）
    #   重练（--retrain）→ outputs/2/checkpoints/（分离，全新开始）
    CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
    CACHE_FILE = CHECKPOINT_DIR / "comparison_cache.json"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("断点目录: %s", CHECKPOINT_DIR)

    logger.info(f"Device: {device}")
    train_loader, test_loader, vocab_size = prepare_data()
    logger.info(f"Vocab size: {vocab_size}")
    sample_batch = next(iter(train_loader))
    logger.info(
        f"Sample batch shapes - input_ids: {sample_batch[0].shape}, "
        f"attention_mask: {sample_batch[1].shape}, labels: {sample_batch[2].shape}"
    )

    verify_forward_pass()

    best_100 = run_optuna(vector_dim=100)
    best_200 = run_optuna(vector_dim=200)
    extra = _generate_sensitivity_configs(
        best_100, vector_dim=100
    ) + _generate_sensitivity_configs(best_200, vector_dim=200)

    run_hyperparameter_comparison(
        sensitivity_configs=extra, force_retrain=args.retrain, output_dir=OUTPUT_DIR
    )
