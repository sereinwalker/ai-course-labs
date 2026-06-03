def calculate_repayment():
    a = 1000000
    years = 30
    n = years * 12
    annual_rates = [0.04, 0.05, 0.06]

    print("等额本息还款计算结果：")
    for r in annual_rates:
        monthly_rate = r / 12
        p = (monthly_rate * a) / (1 - (1 + monthly_rate) ** (-n))
        total_repayment = p * n
        print(f"年利率 {r * 100:.0f}%: 每月还款 = {p:.2f}, 还款总额 = {total_repayment:.2f}")


if __name__ == "__main__":
    calculate_repayment()