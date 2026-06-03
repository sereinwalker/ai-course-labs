"""
Module for performing arithmetic operations for rational numbers.
"""

import argparse
import sys


def test_all_functions():
    try:
        # 测试 add
        assert add([2, 3], [-70, 40]) == [-13, 12]
        # 测试 sub
        assert sub([-20, 3], [120, 470]) == [-976, 141]
        # 测试 mul
        assert mul([-6, 19], [-114, 18]) == [2, 1]
        # 测试 div
        assert div([-6, 19], [-114, -28]) == [-28, 361]
        print("All tests passed!")
    except Exception as e:
        print(f"Test failed: {e}")


def gcd(a, b):
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


def reduce(n, d):
    # 健壮性检查：任何时候产生的中间结果如果分母为0，都是无效的
    if d == 0:
        raise ZeroDivisionError("Resulting denominator is zero.")

    if n == 0:
        return [0, 1]
    if d < 0:
        n, d = -n, -d
    common = gcd(n, d)
    return [n // common, d // common]


def add(x, y):
    n = x[0] * y[1] + y[0] * x[1]
    d = x[1] * y[1]
    return reduce(n, d)


def sub(x, y):
    n = x[0] * y[1] - y[0] * x[1]
    d = x[1] * y[1]
    return reduce(n, d)


def mul(x, y):
    n = x[0] * y[0]
    d = x[1] * y[1]
    return reduce(n, d)


def div(x, y):
    # 健壮性检查：除法运算中，除数的分子不能为0
    if y[0] == 0:
        raise ZeroDivisionError(
            "Cannot divide by a rational number with numerator 0 (division by zero)."
        )
    n = x[0] * y[1]
    d = x[1] * y[0]
    return reduce(n, d)


def output(x):
    print(f"{x[0]}/{x[1]}")


def get_rational(s):
    """
    解析字符串并检查初始输入的合法性。
    """
    try:
        s = s.strip("()")
        parts = s.split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid format: {s}. Expected (n/d).")
        n = int(parts[0])
        d = int(parts[1])

        # 核心健壮性检查：输入的分母不能为0
        if d == 0:
            raise ValueError(
                f"Invalid rational number: {s}. Denominator cannot be zero."
            )

        return [n, d]
    except ValueError as ve:
        print(f"Input Error: {ve}")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1] == "-h":
        print(__doc__)
    elif len(sys.argv) == 2 and sys.argv[1] == "test":
        test_all_functions()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--op", type=str, required=True)
        parser.add_argument("--x", type=str, required=True)
        parser.add_argument("--y", type=str, required=True)

        args = parser.parse_args()

        # 1. 解析并检查输入合法性
        x = get_rational(args.x)
        y = get_rational(args.y)

        # 2. 执行运算并处理可能的运行时数学错误
        f = {"add": add, "sub": sub, "mul": mul, "div": div}
        if args.op in f:
            try:
                result = f[args.op](x, y)
                output(result)
            except ZeroDivisionError as e:
                print(f"Math Error: {e}")
                sys.exit(1)
        else:
            print(f"Unknown operation: {args.op}")
            sys.exit(1)
