import datetime
import os
import subprocess
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from torch.utils.data import DataLoader
from torchaudio.datasets import SPEECHCOMMANDS

# ====== 实验配置 ======
EXPERIMENT = "speech_commands"
RNN_TYPE = "lstm"  # 可选: rnn / gru / lstm
OUTPUT_DIR = os.path.join("outputs", EXPERIMENT, RNN_TYPE)
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
BEST_DIR = os.path.join(OUTPUT_DIR, "best")
FINAL_DIR = os.path.join(OUTPUT_DIR, "final")
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(BEST_DIR, exist_ok=True)
os.makedirs(FINAL_DIR, exist_ok=True)

ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = open(os.path.join(LOG_DIR, f"{ts}_train.log"), "w", encoding="utf-8")


def log(msg: str):
    print(msg)
    log_file.write(msg + "\n")
    log_file.flush()


try:
    result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True)
    log(result.stdout)
except (subprocess.CalledProcessError, FileNotFoundError):
    log("nvidia-smi not available (no NVIDIA driver or headless environment)")
log(str(torch.cuda.is_available()))


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# 设置种子值
seed = 42
set_seed(seed)
# 数据集路径
DATA_ROOT = (
    "."  # SpeechCommands 所在目录（SPEECHCOMMANDS 内部追加 speech_commands_v0.02）
)
# 集群上设为 /ghome/gpub/SpeechCommands-sub


# 定义一个辅助类，用于筛选出指定子集的数据
class SubsetSC(SPEECHCOMMANDS):
    @staticmethod
    def _load_list(path, filename):
        filepath = os.path.join(path, filename)
        with open(filepath) as fileobj:
            return [os.path.join(path, line.strip()) for line in fileobj]

    def __init__(self, subset: str | None = None):
        super().__init__(DATA_ROOT, download=False, folder_in_archive="")

        if subset == "validation":
            self._walker = self._load_list(self._path, "validation_list.txt")
        elif subset == "testing":
            self._walker = self._load_list(self._path, "testing_list.txt")
        elif subset == "training":
            excludes = set(
                self._load_list(self._path, "validation_list.txt")
                + self._load_list(self._path, "testing_list.txt")
            )
            self._walker = [w for w in self._walker if w not in excludes]


# 加载训练集、验证集和测试集
train_set = SubsetSC("training")
val_set = SubsetSC("validation")
test_set = SubsetSC("testing")

# 获取所有的命令词标签
labels_all = sorted(
    set(os.path.basename(os.path.dirname(w)) for w in train_set._walker)
)


# log(labels)
# 将命令词标签转换为对应的索引
def label_to_index(word: str) -> torch.Tensor:
    return torch.tensor(labels_all.index(word))


def index_to_label(index: int, labels: list[str]) -> str:
    return labels[index]


# 定义梅尔频谱转换
mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000, n_fft=1024, hop_length=512, n_mels=64
)


# 对音频序列进行填充，使批量数据长度一致
def pad_sequence(batch):
    # 确保所有序列的特征维度相同
    feature_dim = batch[0].size(-1)
    for tensor in batch:
        assert tensor.size(-1) == feature_dim, (
            f"Feature dimension mismatch: expected {feature_dim}, got {tensor.size(-1)}"
        )
    # 填充序列
    batch = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=0.0)
    return batch


# 整理批量数据，包括音频填充和标签转换
def collate_fn(batch):
    tensors, targets = [], []
    for waveform, _, label, *_ in batch:
        # 转换为梅尔频谱
        mel_spec = mel_transform(waveform)
        # 确保梅尔频谱的维度正确
        # log(label)
        tensors.append(mel_spec.squeeze(0).transpose(0, 1))
        targets.append(label_to_index(label))
    # 收集每个样本的原始长度（pack_padded_sequence 需要）
    lengths = torch.tensor([t.size(0) for t in tensors])
    tensors = pad_sequence(tensors)
    targets = torch.stack(targets)

    return tensors, targets, lengths


# 设置批量大小
batch_size = 256
# 创建训练集、验证集和测试集的数据加载器
train_loader = DataLoader(
    train_set, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
)
val_loader = DataLoader(
    val_set, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
)
test_loader = DataLoader(
    test_set, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
)


# 定义RNN模型（支持 RNN / GRU / LSTM 三种模式）
class SimpleRNNModel(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        num_layers,
        num_classes,
        dropout_rate=0.2,
        rnn_type="rnn",
    ):
        """
        Args:
            rnn_type: 'rnn', 'gru', 或 'lstm'
        """
        super(SimpleRNNModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn_type = rnn_type.lower()

        # 根据 rnn_type 选择 RNN 模块
        rnn_args = dict(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        if self.rnn_type == "gru":
            self.rnn = nn.GRU(**rnn_args)
        elif self.rnn_type == "lstm":
            self.rnn = nn.LSTM(**rnn_args)
        else:  # 'rnn'
            self.rnn = nn.RNN(**rnn_args)

        # 添加 Batch Normalization 层
        self.bn = nn.BatchNorm1d(hidden_size)
        # 添加 Dropout 层
        self.dropout = nn.Dropout(dropout_rate)
        # 定义全连接层，用于输出分类结果
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x, lengths=None):
        batch_size = x.size(0)
        device = x.device

        # 初始化隐藏状态
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)

        # pack_padded_sequence：避免 RNN 在 padding 帧上做无效计算
        if lengths is not None:
            lengths_cpu = (
                lengths.cpu() if torch.is_tensor(lengths) else torch.tensor(lengths)
            )
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths_cpu, batch_first=True, enforce_sorted=False
            )

        # LSTM 还需要 cell state c0
        if self.rnn_type == "lstm":
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
            out, _ = self.rnn(x, (h0, c0))
        else:
            # RNN 和 GRU：隐藏状态是单个张量
            out, _ = self.rnn(x, h0)

        # 解包
        if lengths is not None:
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
            # 取每个样本最后一个有效时间步的输出
            out = out[torch.arange(batch_size, device=device), lengths.to(device) - 1]

        # 使用 Batch Normalization
        out = self.bn(out)

        # 使用 Dropout
        out = self.dropout(out)

        # 通过全连接层得到最终输出
        out = self.fc(out)
        return out


def compute_accuracy(model, dataloader, device):
    """评估模型在给定数据加载器上的分类准确率。"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels, lengths in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs, lengths)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total


# 初始化模型的参数
input_size = 64  # 根据梅尔频谱的特征维度修改
hidden_size = 256
num_layers = 4
num_classes = len(labels_all)
# 创建RNN模型实例
model = SimpleRNNModel(
    input_size, hidden_size, num_layers, num_classes, rnn_type=RNN_TYPE
)

# 定义交叉熵损失函数
criterion = nn.CrossEntropyLoss()
# 定义Adam优化器
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 检查是否有可用的GPU，若有则使用GPU进行训练
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device='cpu'
model.to(device)

# === 训练 ===
best_path = os.path.join(BEST_DIR, "model.pth")
final_path = os.path.join(FINAL_DIR, "model.pth")

if os.path.exists(best_path) and os.path.exists(final_path):
    log(f"最佳模型与最终模型均已存在 ({RNN_TYPE.upper()})，跳过训练，直接评估测试集。")
else:
    log(f"开始训练 {RNN_TYPE.upper()} 模型...")
    best_val_acc = 0.0
    num_epochs = 10
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        time_start = time.time()
        for i, (inputs, labels, lengths) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            # 梯度清零
            optimizer.zero_grad()

            # 前向传播（传入 lengths 避免在 padding 上浪费计算）
            outputs = model(inputs, lengths)
            # 计算损失
            loss = criterion(outputs, labels)

            # 反向传播
            loss.backward()
            # 更新模型参数
            optimizer.step()
            running_loss += loss.item()
        time_end = time.time()
        elapsed_time = time_end - time_start
        minutes = int(elapsed_time // 60)
        seconds = elapsed_time % 60
        log(f"第 {epoch + 1} 轮花费了 {minutes} 分 {seconds:.2f} 秒")
        log(f"Epoch {epoch + 1}/{num_epochs}, Loss: {running_loss / len(train_loader)}")

        val_acc = compute_accuracy(model, val_loader, device)
        log(f"Validation Accuracy: {val_acc:.2f}%")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_path)
            log(f"  ** Best model saved (val_acc={val_acc:.2f}%)")

    # 训练结束后保存最终模型
    torch.save(model.state_dict(), final_path)
    log(f"训练完成，最终模型已保存到 {final_path}")

# === 测试集评估 ===
log("\n" + "=" * 50)
log(f"测试集评估 ({RNN_TYPE.upper()})")
log("=" * 50)

model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
acc = compute_accuracy(model, test_loader, device)
log(f"最佳模型 (Best)  测试集准确率: {acc:.2f}%")

model.load_state_dict(torch.load(final_path, map_location=device, weights_only=True))
acc = compute_accuracy(model, test_loader, device)
log(f"最终模型 (Final) 测试集准确率: {acc:.2f}%")
