import datetime
import glob
import os
import signal
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from torch.utils.data import DataLoader, Dataset, Sampler
from torchaudio.transforms import MFCC, Resample
from tqdm import tqdm

# ====== 路径与设备配置 ======
# 数据目录: train/*.wav+*.trn, dev/*, test/*, data/
DATA_ROOT = "./data_thchs30"
# 辅助文件目录: cha2id.pth, id2char.pth, g_0612_0.601
AUX_ROOT = "./pretrained"

# ====== 输出目录与日志 ======
EXPERIMENT = "data_thchs30"
OUTPUT_DIR = os.path.join("outputs", EXPERIMENT)
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
BEST_DIR = os.path.join(OUTPUT_DIR, "best")
FINAL_DIR = os.path.join(OUTPUT_DIR, "final")
CKPT_DIR = os.path.join(OUTPUT_DIR, "checkpoint")
for d in (LOG_DIR, BEST_DIR, FINAL_DIR, CKPT_DIR):
    os.makedirs(d, exist_ok=True)

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = open(os.path.join(LOG_DIR, f"{timestamp}_train.log"), "w", encoding="utf-8")


def log(msg: str):
    print(msg)
    log_file.write(msg + "\n")
    log_file.flush()


# ====== 优雅中断 ======
interrupted = False


def handle_interrupt(signum, frame):
    global interrupted
    if not interrupted:
        log("\n⏳ 正在完成当前 batch 后保存检查点... 再按一次 Ctrl+C 强制退出")
        interrupted = True
    else:
        log("\n强制退出")
        sys.exit(1)


signal.signal(signal.SIGINT, handle_interrupt)


# ====== 设备选择：CUDA → CPU ======
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log(f"Using {device.type.upper()}")


# ====== 评价指标 ======
def levenshtein_distance(ref, hyp):
    m, n = len(ref), len(hyp)
    dp = np.zeros((m + 1, n + 1))
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]


def cer_single(reference, hypothesis):
    return (
        levenshtein_distance(reference, hypothesis) / len(reference)
        if len(reference) > 0
        else 0.0
    )


def cer_multiple(refs, hyps):
    total_chars = 0
    weighted_sum = 0.0
    for ref, hyp in zip(refs, hyps):
        ref_str = "".join(ref)  # ref 是一个字符列表
        hyp_str = "".join(hyp)
        cer = cer_single(ref_str, hyp_str)
        weighted_sum += cer * len(ref_str)
        total_chars += len(ref_str)
    return weighted_sum / total_chars if total_chars > 0 else 0.0


# ====== MFCC 预处理 ======
def ensure_mfcc_features(data_root, sample_rate=16000, n_mfcc=13):
    """扫描 train/dev/test 下的 .wav, 若 mfcc/ 下没有对应 .npy 则计算并保存。"""
    mfcc_transform = MFCC(
        sample_rate=sample_rate,
        n_mfcc=n_mfcc,
        melkwargs={"n_fft": 400, "n_mels": 64},
    )
    count = 0
    all_wavs = []
    for split in ("train", "dev", "test"):
        all_wavs.extend(sorted(glob.glob(os.path.join(data_root, split, "*.wav"))))
    for wav_path in tqdm(all_wavs, desc="MFCC preprocessing"):
        stem = os.path.splitext(os.path.basename(wav_path))[0]
        dst_dir = os.path.join(data_root, "mfcc")
        npy_path = os.path.join(dst_dir, f"{stem}.npy")
        if os.path.exists(npy_path):
            continue
        os.makedirs(dst_dir, exist_ok=True)
        waveform, sr = torchaudio.load(wav_path)
        if sr != sample_rate:
            resampler = Resample(sr, sample_rate)
            waveform = resampler(waveform)
        mfcc = mfcc_transform(waveform)  # (n_mfcc, time)
        np.save(npy_path, mfcc.transpose(0, 1).numpy())  # 存为 (time, n_mfcc)
        count += 1
    log(f"MFCC preprocessing complete. Processed {count} new files.")


# ====== 数据集 ======
class ThchsData(Dataset):
    def __init__(self, wav_dir, char2id, id2char, blank_index=0, sample_rate=16000):
        self.wav_dir = wav_dir
        self.sample_rate = sample_rate
        self.char2id = char2id
        self.id2char = id2char
        self.blank_index = blank_index
        self.texts = []
        self.paths = []
        text_paths = sorted(glob.glob(wav_dir))
        for path in tqdm(
            text_paths, desc=f"Loading {os.path.basename(os.path.dirname(wav_dir))}"
        ):
            with open(path, "r", encoding="utf-8") as fr:
                lines = fr.readlines()
                # 第一行是转录文件路径
                line = (
                    lines[0]
                    .strip()
                    .replace(" ", "")
                    .replace("../data", f"{DATA_ROOT}/data")
                )
                with open(line, "r", encoding="utf-8") as fr2:
                    trans_line = fr2.readlines()[0].strip().replace(" ", "")
                    self.texts.append(trans_line)
                    self.paths.append(path.removesuffix(".trn"))

        # 字符映射由外部传入，不再重复加载

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        wav_path = self.paths[idx]
        waveform, sr = torchaudio.load(wav_path)
        # 读取缓存的 MFCC 特征（扁平结构：mfcc/{stem}.npy）
        stem = os.path.splitext(os.path.basename(wav_path))[0]
        feat_path = os.path.join(DATA_ROOT, "mfcc", f"{stem}.npy")
        fea = torch.FloatTensor(np.load(feat_path))  # (time, 13)

        # 构建 CTC 标签序列：连续相同字符间插入 blank(0)
        label_seq = []
        text = self.texts[idx]
        for i, ch in enumerate(text):
            ch_id = self.char2id.get(ch)
            if ch_id is None:
                continue  # 跳过未知字符
            label_seq.append(ch_id)
            if i < len(text) - 1 and text[i] == text[i + 1]:
                label_seq.append(self.blank_index)  # 插入 blank 避免合并
        phone = torch.LongTensor(label_seq)
        return fea, phone, waveform, text


def collate_fn(batch):
    feas, phones, waveforms, transcriptions = zip(*batch)

    # 记录输入长度（时间步数）
    input_lengths = [f.size(0) for f in feas]

    # 特征填充：先将 (time, feat_dim) 转置为 (feat_dim, time) 适应 Conv1d
    max_time = max(input_lengths)
    padded_feas = []
    for f in feas:
        f = f.transpose(0, 1)  # (13, time)
        pad_len = max_time - f.size(1)
        padded_feas.append(torch.nn.functional.pad(f, (0, pad_len)))
    padded_feas = torch.stack(padded_feas, dim=0)  # (batch, 13, max_time)

    # 标签：不填充，直接拼接为一维张量（CTC 标准输入）
    targets = torch.cat(phones, dim=0)  # 1D 拼接
    target_lengths = [len(p) for p in phones]  # 每个标签的真实长度

    return (
        padded_feas,
        targets,
        torch.tensor(input_lengths, dtype=torch.long),
        torch.tensor(target_lengths, dtype=torch.long),
    )


# ====== 模型组件 ======
class ResBlock(nn.Module):
    def __init__(self, filters, kernel_size, dilation_rate):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv1d(
            filters, filters, kernel_size, padding="same", dilation=dilation_rate
        )
        self.bn1 = nn.BatchNorm1d(filters)
        self.conv2 = nn.Conv1d(filters, filters, 1, padding="same")
        self.bn2 = nn.BatchNorm1d(filters)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x):
        hf = self.leaky_relu(self.bn1(self.conv1(x)))
        hg = self.leaky_relu(self.bn1(self.conv1(x)))
        h0 = hf * hg
        ha = self.leaky_relu(self.bn2(self.conv2(h0)))
        hs = self.leaky_relu(self.bn2(self.conv2(h0)))
        return ha + x, hs  # 残差连接 + 跳跃连接


class ASRModel(nn.Module):
    def __init__(
        self, mfcc_dim, num_blocks, filters, num_classes, hidden_size=128, num_layers=2
    ):
        super(ASRModel, self).__init__()
        self.conv1 = nn.Conv1d(mfcc_dim, filters, 3, padding="same")
        self.bn1 = nn.BatchNorm1d(filters)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout1 = nn.Dropout(0.2)

        blocks = []
        for _ in range(num_blocks):
            for r in [1, 2, 4]:
                blocks.append(ResBlock(filters, 7, r))
        self.blocks = nn.ModuleList(blocks)

        self.conv2 = nn.Conv1d(filters, filters, 3, padding="same")
        self.bn2 = nn.BatchNorm1d(filters)
        self.dropout2 = nn.Dropout(0.2)

        self.gru = nn.GRU(
            filters, hidden_size, num_layers, batch_first=True, bidirectional=True
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # x: (batch, mfcc_dim, time)
        h = self.leaky_relu(self.bn1(self.conv1(x)))
        h = self.dropout1(h)
        shortcuts = []
        for block in self.blocks:
            h, s = block(h)
            shortcuts.append(s)
        h = self.leaky_relu(sum(shortcuts))
        h = self.leaky_relu(self.bn2(self.conv2(h)))
        h = self.dropout2(h)

        # 转为 (batch, time, filters) 喂给 GRU
        h = h.permute(0, 2, 1)
        out, _ = self.gru(h)
        y = self.fc(out)  # (batch, time, num_classes)
        y = y.permute(1, 0, 2)  # (time, batch, num_classes)  CTC 需要
        return y


# ====== 解码器 ======
def greedy_decode(ctc_output, id2char=None):
    """ctc_output: (time, batch, num_classes)  logits 或 log_softmax"""
    # 取 argmax
    best_path = torch.argmax(ctc_output, dim=2)  # (time, batch)
    best_path = best_path.permute(1, 0)  # (batch, time)

    decoded_ids = []
    for seq in best_path:
        # 去除连续重复并移除 blank(0)
        ids = torch.unique_consecutive(seq)
        ids = ids[ids != 0].tolist()
        decoded_ids.append(ids)
    if id2char:
        texts = ["".join(id2char[i] for i in ids) for ids in decoded_ids]
        return decoded_ids, texts
    return decoded_ids


# ====== 初始化模型与数据 ======
num_blocks = 3
filters = 128
hidden_size = 128
num_layers = 2
mfcc_dim = 13

# 加载字符映射
log("Loading character mapping...")
base_char2id = torch.load(f"{AUX_ROOT}/cha2id.pth", weights_only=True)
char2id = {char: idx + 1 for char, idx in base_char2id.items()}
char2id["<blank>"] = 0
char2id["<eos>"] = len(char2id)
id2char = {v: k for k, v in char2id.items()}
num_classes = len(char2id)
log(f"  {num_classes} classes (including <blank> and <eos>)")

model = ASRModel(
    mfcc_dim, num_blocks, filters, num_classes, hidden_size, num_layers
).to(device)

# 加载预训练权重
pretrained_dict = torch.load(
    f"{AUX_ROOT}/g_0612_0.601", map_location="cpu", weights_only=True
)["model"]
model.load_state_dict(pretrained_dict)

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CTCLoss(blank=0, reduction="mean")

# 确保 MFCC 特征已存在（如没有则自动计算并缓存）
ensure_mfcc_features(DATA_ROOT)


# ====== 可续期采样器 ======
class ResumableSampler(Sampler):
    """每个 epoch 用 seed+epoch 确定性打乱，支持 resume 跳过已完成的 batch。"""

    def __init__(self, data_source, seed=42):
        self.data_source = data_source
        self.seed = seed

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.randperm(len(self.data_source), generator=g).tolist()
        return iter(indices)

    def __len__(self):
        return len(self.data_source)

    def set_epoch(self, epoch):
        self.epoch = epoch


# ====== 检查点 ======
CKPT_PATH = os.path.join(CKPT_DIR, "latest.pth")


def save_checkpoint(epoch, batch_idx, model, optimizer, best_dev_cer, train_losses):
    torch.save(
        {
            "epoch": epoch,
            "batch": batch_idx,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_dev_cer": best_dev_cer,
            "train_losses": train_losses,
        },
        CKPT_PATH,
    )


def load_checkpoint(model, optimizer, best_path):
    if os.path.exists(CKPT_PATH):
        # 中断恢复：保留 optimizer 状态 + batch 位置
        ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        epoch = ckpt["epoch"]
        batch = ckpt["batch"]
        log(f"  ⏮ 从中断恢复: epoch {epoch + 1}, batch {batch + 1}")
        return epoch, batch, ckpt["best_dev_cer"], ckpt["train_losses"]

    if os.path.exists(best_path):
        # 训练完成后再次运行：从 best 加载权重，重置 optimizer
        log(f"  ⏮ 从最佳模型恢复: {best_path}")
        state = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        # -1 标记：调用方需 eval dev 获取真实 best_dev_cer
        return 0, -1, -1.0, []

    # 全新训练（预训练权重已在外部加载）
    return 0, -1, float("inf"), []


# 数据加载器
batch_size = 32
log("Loading training set...")
train_dataset = ThchsData(f"{DATA_ROOT}/train/*.trn", char2id, id2char)
train_sampler = ResumableSampler(train_dataset)
train_loader = DataLoader(
    train_dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=collate_fn
)
log("Loading dev set...")
dev_dataset = ThchsData(f"{DATA_ROOT}/dev/*.trn", char2id, id2char)
dev_loader = DataLoader(dev_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)
log("Loading test set...")
test_dataset = ThchsData(f"{DATA_ROOT}/test/*.trn", char2id, id2char)
test_loader = DataLoader(
    test_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn
)


# ====== 工具函数 ======
def evaluate_cer(model, loader, device, id2char):
    """在给定 DataLoader 上计算 CER，返回 (cer, 示例预测, 示例真实) 用于展示。"""
    model.eval()
    all_refs, all_hyps = [], []
    sample_pred, sample_ref = "", ""
    with torch.no_grad():
        for fea, targets, input_lengths, target_lengths in tqdm(
            loader, desc="Dev eval", leave=False
        ):
            fea = fea.to(device)
            logits = model(fea)
            decoded_ids, decoded_texts = greedy_decode(logits, id2char)
            start = 0
            for ln in target_lengths:
                ln = ln.item()
                ref_ids = targets[start : start + ln].tolist()
                ref_text = "".join(id2char[i] for i in ref_ids if i != 0)
                all_refs.append(ref_text)
                start += ln
            all_hyps.extend(decoded_texts)
            if not sample_ref:
                sample_ref = all_refs[-1]
                sample_pred = decoded_texts[-1] if decoded_texts else ""
    cer = cer_multiple(all_refs, all_hyps)
    return cer, sample_pred, sample_ref


# ====== 训练 ======
epochs = 10
CKPT_INTERVAL = 50

best_path = os.path.join(BEST_DIR, "model.pth")
final_path = os.path.join(FINAL_DIR, "model.pth")

# 尝试从检查点/最佳模型恢复
start_epoch, resume_batch, best_dev_cer, train_losses = load_checkpoint(
    model, optimizer, best_path
)
start_batch = resume_batch + 1

# 从最佳模型恢复时，先计算当前 dev CER 作为基线
if best_dev_cer < 0:
    log("  正在计算当前最佳模型在 Dev 集上的 CER（用作基线）...")
    dev_cer, _, _ = evaluate_cer(model, dev_loader, device, id2char)
    best_dev_cer = dev_cer
    log(f"  当前最佳模型 Dev CER: {dev_cer * 100:.2f}%")

for epoch in range(start_epoch, epochs):
    if interrupted:
        log(f"训练在第 {epoch} 个 epoch 前被中断")
        break

    train_sampler.set_epoch(epoch)
    model.train()
    train_loss = 0.0
    epoch_batches = len(train_loader)
    time_start = time.time()

    batch_iter = enumerate(
        tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}",
            leave=False,
            total=epoch_batches,
            file=sys.stdout,
            dynamic_ncols=True,
        )
    )
    for batch_idx, (fea, targets, input_lengths, target_lengths) in batch_iter:
        # 跳过已完成的 batch（断点续训）
        if epoch == start_epoch and batch_idx < start_batch:
            continue

        if interrupted:
            log(f"  ⏹ epoch {epoch + 1} batch {batch_idx + 1} 被中断，保存检查点...")
            save_checkpoint(
                epoch, batch_idx - 1, model, optimizer, best_dev_cer, train_losses
            )
            sys.exit(0)

        fea, targets = fea.to(device), targets.to(device)
        input_lengths, target_lengths = (
            input_lengths.to(device),
            target_lengths.to(device),
        )

        optimizer.zero_grad()
        logits = model(fea)  # (T, N, C)
        log_probs = logits.log_softmax(2)
        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        train_loss += loss.item()

        # 定期保存检查点（应对硬中断）
        if (batch_idx + 1) % CKPT_INTERVAL == 0:
            save_checkpoint(
                epoch, batch_idx, model, optimizer, best_dev_cer, train_losses
            )

    train_loss /= epoch_batches
    train_losses.append(train_loss)
    elapsed = time.time() - time_start
    log(f"Epoch {epoch + 1}/{epochs} ({elapsed:.1f}s) - Train Loss: {train_loss:.4f}")

    # 验证
    dev_cer, sample_pred, sample_ref = evaluate_cer(model, dev_loader, device, id2char)
    log(f"  Dev CER: {dev_cer * 100:.2f}%")
    log(f"  预测: {sample_pred}")
    log(f"  真实: {sample_ref}")
    if dev_cer < best_dev_cer:
        best_dev_cer = dev_cer
        torch.save(model.state_dict(), best_path)
        log(f"  ** Best model saved (CER={dev_cer * 100:.2f}%)")

    # epoch 完成 → 保存检查点 (-1 表示下一轮从 batch 0 开始)
    save_checkpoint(epoch + 1, -1, model, optimizer, best_dev_cer, train_losses)

# 训练结束后保存最终模型
if not interrupted:
    torch.save(model.state_dict(), final_path)
    log(f"训练完成，最终模型已保存到 {final_path}")
    if os.path.exists(CKPT_PATH):
        os.remove(CKPT_PATH)  # 训练完成，清理检查点
        log("  检查点已清理")
else:
    log("训练未完成，下次运行会自动续训")

# ====== 测试集评估 ======
log("\n" + "=" * 50)
log("测试集评估")
log("=" * 50)

model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
cer, pred, ref = evaluate_cer(model, test_loader, device, id2char)
log(f"最佳模型 (Best)  测试集 CER: {cer * 100:.2f}%")
log(f"  预测: {pred}")
log(f"  真实: {ref}")

model.load_state_dict(torch.load(final_path, map_location="cpu", weights_only=True))
cer, pred, ref = evaluate_cer(model, test_loader, device, id2char)
log(f"最终模型 (Final) 测试集 CER: {cer * 100:.2f}%")
log(f"  预测: {pred}")
log(f"  真实: {ref}")
