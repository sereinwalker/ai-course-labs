"""加载最佳模型在测试集上评估 CER"""

import datetime
import glob
import os

import numpy as np
import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import DataLoader, Dataset
from torchaudio.transforms import Resample
from tqdm import tqdm

DATA_ROOT = "./data_thchs30"
AUX_ROOT = "./pretrained"
BEST_DIR = "outputs/data_thchs30/best"

# ====== 输出目录与日志 ======
EXPERIMENT = "data_thchs30"
OUTPUT_DIR = os.path.join("outputs", EXPERIMENT)
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = open(os.path.join(LOG_DIR, f"{timestamp}_eval.log"), "w", encoding="utf-8")


def log(msg: str):
    print(msg)
    log_file.write(msg + "\n")
    log_file.flush()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log(f"Using {device.type.upper()}")

# ====== 字符映射 ======
base_char2id = torch.load(f"{AUX_ROOT}/cha2id.pth", weights_only=True)
char2id = {char: idx + 1 for char, idx in base_char2id.items()}
char2id["<blank>"] = 0
char2id["<eos>"] = len(char2id)
id2char = {v: k for k, v in char2id.items()}
num_classes = len(char2id)
log(f"  {num_classes} classes")


# ====== 模型定义 ======
class ResBlock(nn.Module):
    def __init__(self, filters, kernel_size, dilation_rate):
        super().__init__()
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
        return ha + x, hs


class ASRModel(nn.Module):
    def __init__(
        self, mfcc_dim, num_blocks, filters, num_classes, hidden_size=128, num_layers=2
    ):
        super().__init__()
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
        h = self.leaky_relu(self.bn1(self.conv1(x)))
        h = self.dropout1(h)
        shortcuts = []
        for block in self.blocks:
            h, s = block(h)
            shortcuts.append(s)
        h = self.leaky_relu(sum(shortcuts))
        h = self.leaky_relu(self.bn2(self.conv2(h)))
        h = self.dropout2(h)
        h = h.permute(0, 2, 1)
        out, _ = self.gru(h)
        y = self.fc(out)
        return y.permute(1, 0, 2)


# ====== 数据集 ======
class ThchsData(Dataset):
    def __init__(self, wav_dir, char2id, id2char, sample_rate=16000):
        self.sample_rate = sample_rate
        self.char2id = char2id
        self.id2char = id2char
        self.texts = []
        self.paths = []
        text_paths = sorted(glob.glob(wav_dir))
        for path in tqdm(
            text_paths, desc=f"Loading {os.path.basename(os.path.dirname(wav_dir))}"
        ):
            with open(path, "r", encoding="utf-8") as fr:
                lines = fr.readlines()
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

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        wav_path = self.paths[idx]
        waveform, sr = torchaudio.load(wav_path)
        if sr != self.sample_rate:
            waveform = Resample(sr, self.sample_rate)(waveform)
        stem = os.path.splitext(os.path.basename(wav_path))[0]
        feat_path = os.path.join(DATA_ROOT, "mfcc", f"{stem}.npy")
        fea = torch.FloatTensor(np.load(feat_path))
        label_seq = []
        text = self.texts[idx]
        for i, ch in enumerate(text):
            ch_id = self.char2id.get(ch)
            if ch_id is None:
                continue
            label_seq.append(ch_id)
            if i < len(text) - 1 and text[i] == text[i + 1]:
                label_seq.append(0)
        phone = torch.LongTensor(label_seq)
        return fea, phone, waveform, text


def collate_fn(batch):
    feas, phones, waveforms, transcriptions = zip(*batch)
    input_lengths = [f.size(0) for f in feas]
    max_time = max(input_lengths)
    padded_feas = []
    for f in feas:
        f = f.transpose(0, 1)
        pad_len = max_time - f.size(1)
        padded_feas.append(torch.nn.functional.pad(f, (0, pad_len)))
    padded_feas = torch.stack(padded_feas, dim=0)
    targets = torch.cat(phones, dim=0)
    target_lengths = [len(p) for p in phones]
    return (
        padded_feas,
        targets,
        torch.tensor(input_lengths, dtype=torch.long),
        torch.tensor(target_lengths, dtype=torch.long),
    )


def greedy_decode(ctc_output, id2char=None):
    best_path = torch.argmax(ctc_output, dim=2)
    best_path = best_path.permute(1, 0)
    decoded_ids = []
    for seq in best_path:
        ids = torch.unique_consecutive(seq)
        ids = ids[ids != 0].tolist()
        decoded_ids.append(ids)
    if id2char:
        texts = ["".join(id2char[i] for i in ids) for ids in decoded_ids]
        return decoded_ids, texts
    return decoded_ids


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


def cer_multiple(refs, hyps):
    total_chars = 0
    weighted_sum = 0.0
    for ref, hyp in zip(refs, hyps):
        cer = levenshtein_distance(ref, hyp) / len(ref) if len(ref) > 0 else 0.0
        weighted_sum += cer * len(ref)
        total_chars += len(ref)
    return weighted_sum / total_chars if total_chars > 0 else 0.0


def evaluate(model, loader, device, id2char):
    model.eval()
    all_refs, all_hyps = [], []
    with torch.no_grad():
        for fea, targets, input_lengths, target_lengths in tqdm(loader, desc="Test"):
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
    return cer_multiple(all_refs, all_hyps), all_refs, all_hyps


# ====== 主流程 ======
log("Loading model...")
model = ASRModel(mfcc_dim=13, num_blocks=3, filters=128, num_classes=num_classes).to(
    device
)
state = torch.load(
    os.path.join(BEST_DIR, "model.pth"), map_location="cpu", weights_only=True
)
model.load_state_dict(state)
log(f"Loaded best model ({sum(p.numel() for p in model.parameters()):,} params)")

log("Loading dev set...")
dev_dataset = ThchsData(f"{DATA_ROOT}/dev/*.trn", char2id, id2char)
dev_loader = DataLoader(dev_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

log("\nEvaluating on dev set...")
cer_dev, refs_dev, hyps_dev = evaluate(model, dev_loader, device, id2char)
log(f"Dev CER: {cer_dev * 100:.2f}%")
log(f"  预测: {hyps_dev[0]}")
log(f"  真实: {refs_dev[0]}")

log("\nLoading test set...")
test_dataset = ThchsData(f"{DATA_ROOT}/test/*.trn", char2id, id2char)
test_loader = DataLoader(
    test_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn
)

log("\nEvaluating on test set...")
cer, refs, hyps = evaluate(model, test_loader, device, id2char)

log(f"\n{'=' * 50}")
log(f"Dev  CER: {cer_dev * 100:.2f}%")
log(f"Test CER: {cer * 100:.2f}%")
log(f"{'=' * 50}")

log("\nSample predictions (first 10):")
for i in range(min(10, len(refs))):
    log(f"  预测: {hyps[i]}")
    log(f"  真实: {refs[i]}")
    log("")
