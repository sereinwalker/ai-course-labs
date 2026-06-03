import sys

import numpy as np

# 设置默认编码（部分环境需要）
if len(sys.argv) < 2:
    print("Usage: python experiment_bp.py [linear|nonlinear]")
    sys.exit(1)

exp_type = sys.argv[1]  # 'linear' or 'nonlinear'
if exp_type not in ["linear", "nonlinear"]:
    raise Exception("`exp_type` parameter should be 'linear' or 'nonlinear'.")

np.random.seed(0)


def generate_linear_data(n_samples_per_class=100, n_features=10):
    X = []
    y = []
    for class_idx in range(4):
        mean = np.zeros(n_features)
        mean[class_idx] = 5
        data = np.random.normal(
            loc=mean, scale=1, size=(n_samples_per_class, n_features)
        )
        labels = np.full(n_samples_per_class, class_idx, dtype=int)
        X.append(data)
        y.append(labels)

    X = np.vstack(X)
    y = np.concatenate(y)
    shuffle_idx = np.random.permutation(len(y))
    return X[shuffle_idx], y[shuffle_idx]


def generate_nonlinear_data(n_samples_per_class=100, n_features=10):
    noise = 0.3
    np.random.seed(42)
    assert n_features >= 4, "特征维度需至少为4"
    X, y = [], []
    for class_idx in range(4):
        base_dims = np.zeros((n_samples_per_class, 4))
        if class_idx == 0:  # 环形（内）
            theta = np.linspace(0, 2 * np.pi, n_samples_per_class)
            r = 2 + noise * np.random.randn(n_samples_per_class)
            base_dims[:, 0], base_dims[:, 1] = r * np.cos(theta), r * np.sin(theta)
        elif class_idx == 1:  # 环形（外）
            theta = np.linspace(0, 2 * np.pi, n_samples_per_class)
            r = 4 + noise * np.random.randn(n_samples_per_class)
            base_dims[:, 0], base_dims[:, 1] = r * np.cos(theta), r * np.sin(theta)
        elif class_idx == 2:  # 月牙
            theta = np.linspace(0, np.pi, n_samples_per_class)
            r = 3 + noise * np.random.randn(n_samples_per_class)
            base_dims[:, 2], base_dims[:, 3] = (
                r * np.cos(theta),
                r * np.sin(theta) + 2.5,
            )
        else:  # 螺旋
            theta = np.linspace(0, 4 * np.pi, n_samples_per_class)
            r = np.linspace(0.5, 3, n_samples_per_class)
            base_dims[:, 2], base_dims[:, 3] = r * np.cos(theta), r * np.sin(theta)
        noise_dims = noise * np.random.randn(n_samples_per_class, n_features - 4)
        X.append(np.hstack([base_dims, noise_dims]))
        y.extend([class_idx] * n_samples_per_class)
    return np.vstack(X), np.array(y)


def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


def softmax(x):
    # 减去最大值防止指数爆炸
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / (np.sum(e_x, axis=1, keepdims=True) + 1e-12)


class ReluNeuralNetwork:
    def __init__(self, input_size, hidden1_size, hidden2_size, output_size):
        # Xavier 初始化
        self.weights_1 = np.random.normal(
            0, np.sqrt(2 / (input_size + hidden1_size)), (input_size, hidden1_size)
        )
        self.bias_1 = np.zeros((1, hidden1_size))
        self.weights_2 = np.random.normal(
            0, np.sqrt(2 / (hidden1_size + hidden2_size)), (hidden1_size, hidden2_size)
        )
        self.bias_2 = np.zeros((1, hidden2_size))
        self.weights_3 = np.random.normal(
            0, np.sqrt(2 / (hidden2_size + output_size)), (hidden2_size, output_size)
        )
        self.bias_3 = np.zeros((1, output_size))

    def forward(self, X):
        # 第一层
        self.z_1 = X @ self.weights_1 + self.bias_1
        self.a_1 = relu(self.z_1)
        # 第二层
        self.z_2 = self.a_1 @ self.weights_2 + self.bias_2
        self.a_2 = relu(self.z_2)
        # 输出层
        self.z_3 = self.a_2 @ self.weights_3 + self.bias_3
        self.y_pred = softmax(self.z_3)
        return self.y_pred

    def backward(self, X, y, batch_size, y_pred, learning_rate):
        # 层 3 梯度 (Softmax + CrossEntropy)
        e_3 = y_pred - y
        grad_weights_3 = self.a_2.T @ e_3 / batch_size
        grad_bias_3 = np.sum(e_3, axis=0, keepdims=True) / batch_size

        # 层 2 梯度
        e_2 = (e_3 @ self.weights_3.T) * relu_derivative(self.z_2)
        grad_weights_2 = self.a_1.T @ e_2 / batch_size
        grad_bias_2 = np.sum(e_2, axis=0, keepdims=True) / batch_size

        # 层 1 梯度
        e_1 = (e_2 @ self.weights_2.T) * relu_derivative(self.z_1)
        grad_weights_1 = X.T @ e_1 / batch_size
        grad_bias_1 = np.sum(e_1, axis=0, keepdims=True) / batch_size

        # 更新参数
        self.weights_3 -= grad_weights_3 * learning_rate
        self.bias_3 -= grad_bias_3 * learning_rate
        self.weights_2 -= grad_weights_2 * learning_rate
        self.bias_2 -= grad_bias_2 * learning_rate
        self.weights_1 -= grad_weights_1 * learning_rate
        self.bias_1 -= grad_bias_1 * learning_rate

    def train(self, X, y, epochs, learning_rate):
        for epoch in range(epochs):
            y_pred = self.forward(X)
            self.backward(X, y, X.shape[0], y_pred, learning_rate)
            if epoch % 50 == 0:
                loss = -np.mean(np.sum(y * np.log(y_pred + 1e-8), axis=1))
                print(f"Non-linear NN - Epoch {epoch}, Loss: {loss:.4f}")


class LinearNeuralNetwork:
    def __init__(self, input_size, hidden1_size, hidden2_size, output_size):
        self.weights_1 = np.random.normal(
            0, np.sqrt(2 / (input_size + hidden1_size)), (input_size, hidden1_size)
        )
        self.bias_1 = np.zeros((1, hidden1_size))
        self.weights_2 = np.random.normal(
            0, np.sqrt(2 / (hidden1_size + hidden2_size)), (hidden1_size, hidden2_size)
        )
        self.bias_2 = np.zeros((1, hidden2_size))
        self.weights_3 = np.random.normal(
            0, np.sqrt(2 / (hidden2_size + output_size)), (hidden2_size, output_size)
        )
        self.bias_3 = np.zeros((1, output_size))

    def forward(self, X):
        self.z_1 = X @ self.weights_1 + self.bias_1
        self.a_1 = self.z_1  # 线性激活
        self.z_2 = self.a_1 @ self.weights_2 + self.bias_2
        self.a_2 = self.z_2  # 线性激活
        self.z_3 = self.a_2 @ self.weights_3 + self.bias_3
        self.y_pred = softmax(self.z_3)
        return self.y_pred

    def backward(self, X, y, batch_size, y_pred, learning_rate):
        e_3 = y_pred - y
        grad_weights_3 = self.a_2.T @ e_3 / batch_size
        grad_bias_3 = np.sum(e_3, axis=0, keepdims=True) / batch_size

        e_2 = e_3 @ self.weights_3.T  # 导数为1
        grad_weights_2 = self.a_1.T @ e_2 / batch_size
        grad_bias_2 = np.sum(e_2, axis=0, keepdims=True) / batch_size

        e_1 = e_2 @ self.weights_2.T  # 导数为1
        grad_weights_1 = X.T @ e_1 / batch_size
        grad_bias_1 = np.sum(e_1, axis=0, keepdims=True) / batch_size

        self.weights_3 -= grad_weights_3 * learning_rate
        self.bias_3 -= grad_bias_3 * learning_rate
        self.weights_2 -= grad_weights_2 * learning_rate
        self.bias_2 -= grad_bias_2 * learning_rate
        self.weights_1 -= grad_weights_1 * learning_rate
        self.bias_1 -= grad_bias_1 * learning_rate

    def train(self, X, y, epochs, learning_rate):
        for epoch in range(epochs):
            y_pred = self.forward(X)
            self.backward(X, y, X.shape[0], y_pred, learning_rate)
            if epoch % 50 == 0:
                loss = -np.mean(np.sum(y * np.log(y_pred + 1e-8), axis=1))
                print(f"Linear NN - Epoch {epoch}, Loss: {loss:.4f}")


# 数据准备
if exp_type == "nonlinear":
    X_train, y_train = generate_nonlinear_data(100, 10)
    X_test, y_test = generate_nonlinear_data(100, 10)
else:
    X_train, y_train = generate_linear_data(100, 10)
    X_test, y_test = generate_linear_data(100, 10)

y_train_onehot = np.eye(4)[y_train]
y_test_onehot = np.eye(4)[y_test]

# 训练与评估
input_size, hidden1_size, hidden2_size, output_size = X_train.shape[1], 16, 16, 4
nn_non_linear = ReluNeuralNetwork(input_size, hidden1_size, hidden2_size, output_size)
nn_linear = LinearNeuralNetwork(input_size, hidden1_size, hidden2_size, output_size)

learning_rate = 0.1
nn_non_linear.train(X_train, y_train_onehot, epochs=300, learning_rate=learning_rate)
nn_linear.train(X_train, y_train_onehot, epochs=300, learning_rate=learning_rate)


# 结果打印
def evaluate(model, X, y, name):
    preds = np.argmax(model.forward(X), axis=1)
    acc = np.mean(preds == y)
    print(f"{name} 测试准确率: {acc:.2f}")


evaluate(nn_non_linear, X_test, y_test, "非线性模型(ReLU)")
evaluate(nn_linear, X_test, y_test, "线性模型")

"""
实验总结：
1. 线性模型与非线性模型的差异：
   - 在 `linear` 实验中，线性模型和 ReLU 模型表现都很好，因为线性超平面足以分割数据。
   - 在 `nonlinear` 实验中，线性模型即使增加了层数，其测试准确率通常也只能达到约 0.5-0.6 左右，
     这是因为线性变换的叠加依然是线性变换。而 ReLU 模型能达到 0.95+ 的准确率，因为非线性
     激活函数赋予了网络拟合复杂流形结构的能力。
2. 反向传播的实现体会：
   - 链式法则是 BP 算法的核心，梯度的逐层回传需要精准维护各层激活值的转置和维度匹配。
   - 适当的初始化（如 Xavier）和学习率控制对避免梯度消失/爆炸至关重要。
"""
