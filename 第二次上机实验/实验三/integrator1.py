import math


class Integrator:
    def __init__(self, a, b, n):
        # 基础参数健壮性检查
        if n <= 0:
            raise ValueError(f"n must be a positive integer, but got {n}.")
        self.a, self.b, self.n = float(a), float(b), int(n)
        # 初始化时触发计算，如果奇偶性不符，这里会直接抛出子类定义的异常
        self.points, self.weights = self.compute_points()

    def compute_points(self):
        raise NotImplementedError(
            f"Subclass {self.__class__.__name__} must implement compute_points"
        )

    def integrate(self, f):
        """
        核心积分逻辑：加权求和
        """
        s = 0.0
        for x, w in zip(self.points, self.weights):
            s += w * f(x)
        return s


class Trapezoidal(Integrator):
    def compute_points(self):
        # 梯形公式对 n 无奇偶性要求
        h = (self.b - self.a) / self.n
        x = [self.a + i * h for i in range(self.n + 1)]
        w = [h] * (self.n + 1)
        w[0] = w[self.n] = h / 2.0
        return x, w


class Simpson(Integrator):
    def compute_points(self):
        # 严格校验：辛普森公式要求 n 为偶数
        if self.n % 2 != 0:
            raise ValueError(
                f"Simpson's rule requires an EVEN n, but {self.n} was given."
            )

        h = (self.b - self.a) / self.n
        x = [self.a + i * h for i in range(self.n + 1)]

        w = []
        for i in range(self.n + 1):
            if i == 0 or i == self.n:
                w.append(h / 3.0)
            elif i % 2 != 0:  # 奇数索引
                w.append(4 * h / 3.0)
            else:  # 偶数索引
                w.append(2 * h / 3.0)
        return x, w


class GaussLegendre(Integrator):
    def compute_points(self):
        # 严格校验：该复合 2 点高斯公式要求 n 为奇数（即区间总数为偶数，点数为偶数）
        if self.n % 2 == 0:
            raise ValueError(
                f"Gauss-Legendre (2-point) rule requires an ODD n, but {self.n} was given."
            )

        # 按照表格定义的公式进行字面翻译
        h = 2 * (self.b - self.a) / (self.n + 1)
        sqrt3_6 = math.sqrt(3) / 6.0

        x = [0.0] * (self.n + 1)
        w = [h / 2.0] * (self.n + 1)

        for i in range(self.n + 1):
            if i % 2 == 0:  # 对应表格：i = 0, 2, ..., n-1
                x[i] = self.a + (i + 1) / 2 * h - sqrt3_6 * h
            else:  # 对应表格：i = 1, 3, ..., n
                x[i] = self.a + i / 2 * h + sqrt3_6 * h

        return x, w


def test():
    def f(x):
        return (x * math.cos(x) + math.sin(x)) * math.exp(x * math.sin(x))

    def F(x):
        return math.exp(x * math.sin(x))

    a = 2
    b = 3
    I_exact = F(b) - F(a)
    tol = 1e-3

    print(f"{'Method':<15} | {'n':<5} | {'Relative Error':<15}")
    print("-" * 45)

    # 为了适应报错机制，我们为不同方法选择合适的 n
    # 梯形/辛普森使用 200 (偶数)，高斯使用 199 (奇数)
    test_params = [(Trapezoidal, 200), (Simpson, 200), (GaussLegendre, 199)]

    for method, n in test_params:
        try:
            integrator = method(a, b, n)
            I = integrator.integrate(f)
            rel_err = abs((I_exact - I) / I_exact)
            print(f"{method.__name__:<15} | {n:<5} | {rel_err:.2e}")

            if rel_err > tol:
                print(f"  [!] Accuracy error in {method.__name__}")
        except ValueError as e:
            print(f"{method.__name__:<15} | ERROR: {e}")


if __name__ == "__main__":
    test()
