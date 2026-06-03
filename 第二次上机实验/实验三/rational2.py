def gcd(a, b):
    """
    健壮的 GCD 实现（辗转相除法）。
    自动处理 0 和负数，防止减法法导致的死循环。
    """
    a, b = abs(a), abs(b)
    if a == 0:
        return b
    if b == 0:
        return a
    while b:
        a, b = b, a % b
    return a


class Rational:
    nu: int
    de: int

    def __init__(self, n=0, d=1):
        if d == 0:
            raise ZeroDivisionError("分母不能为 0")

        # 1. 规范化符号：确保分母 d 始终为正，负号统一由分子 n 携带
        if d < 0:
            n, d = -n, -d

        # 2. 约分处理
        if n == 0:
            n, d = 0, 1
        else:
            common = gcd(n, d)
            n //= common
            d //= common

        # 3. 绕过 __setattr__ 限制初始化不可变属性
        self.__dict__["nu"] = n
        self.__dict__["de"] = d

    def __setattr__(self, name, value):
        # 保证对象一旦创建就不可更改
        raise TypeError("Error: Rational objects are immutable")

    def __str__(self):
        return "%d/%d" % (self.nu, self.de)

    # --- 四则运算 ---
    # 由于构造函数 __init__ 已经包含了约分逻辑，
    # 所有的运算只需返回一个新对象，系统会自动完成结果的约分和符号规范。

    def __add__(self, other):
        return Rational(self.nu * other.de + other.nu * self.de, self.de * other.de)

    def __sub__(self, other):
        return Rational(self.nu * other.de - other.nu * self.de, self.de * other.de)

    def __mul__(self, other):
        return Rational(self.nu * other.nu, self.de * other.de)

    def __truediv__(self, other):
        # 除法逻辑中，如果除数的分子为0，构造函数会捕获到分母为0的异常
        return Rational(self.nu * other.de, self.de * other.nu)

    # --- 比较运算 ---
    # 基于交叉相乘原理：a/b > c/d  <=>  a*d > c*b (前提是 b, d 为正数)
    # 因为我们在 __init__ 中确保了 de 恒大于 0，所以此逻辑极其稳健且避开了浮点数精度问题。

    def __eq__(self, other):
        return self.nu == other.nu and self.de == other.de

    def __ne__(self, other):
        return not self == other

    def __gt__(self, other):
        return self.nu * other.de > other.nu * self.de

    def __lt__(self, other):
        return self.nu * other.de < other.nu * self.de

    def __ge__(self, other):
        return self.nu * other.de >= other.nu * self.de

    def __le__(self, other):
        return self.nu * other.de <= other.nu * self.de


def test():
    # 测试套件（题目要求验证的案例）
    testsuite = [
        ("Rational(2, 3) + Rational(-70, 40)", Rational(-13, 12)),
        ("Rational(-20, 3) - Rational(120, 470)", Rational(-976, 141)),
        ("Rational(-6, 19) * Rational(-114, 18)", Rational(2, 1)),
        ("Rational(-6, 19) / Rational(-114, -28)", Rational(-28, 361)),
        ("Rational(-6, 19) == Rational(-14, 41)", False),
        ("Rational(-6, 19) != Rational(-14, 41)", True),
        ("Rational(6, -19) > Rational(14, -41)", True),
        ("Rational(-6, 19) < Rational(-14, 41)", False),
        ("Rational(-6, 19) >= Rational(-14, 41)", True),
        ("Rational(6, -19) <= Rational(14, -41)", False),
        ("Rational(-15, 8) == Rational(120, -64)", True),
    ]

    print("开始验证所有功能...")
    success_count = 0
    for t in testsuite:
        try:
            result = eval(t[0])
            if result == t[1]:
                success_count += 1
            else:
                print(f"❌ 错误: {t[0]} 预期结果 {t[1]}, 实际得到 {result}")
        except Exception as e:
            print(f"💥 运行异常: {t[0]} 抛出错误 {e}")

    print(f"测试结束！通过率: {success_count}/{len(testsuite)}")


if __name__ == "__main__":
    test()
