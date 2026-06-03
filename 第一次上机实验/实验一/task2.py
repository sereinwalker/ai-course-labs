import math

def calculate_triangle_angles():
    a, b, c = 3, 6, 7
    cos_alpha = (b ** 2 + c ** 2 - a ** 2) / (2 * b * c)
    cos_beta = (a ** 2 + c ** 2 - b ** 2) / (2 * a * c)
    cos_gamma = (a ** 2 + b ** 2 - c ** 2) / (2 * a * b)

    alpha = math.degrees(math.acos(cos_alpha))
    beta = math.degrees(math.acos(cos_beta))
    gamma = math.degrees(math.acos(cos_gamma))

    print("三角形内角计算结果：")
    print(f"alpha: {alpha}")
    print(f"beta:  {beta}")
    print(f"gamma: {gamma}")

    total_sum = alpha + beta + gamma
    print(f"\n三个内角之和为: {total_sum}")
    print(f"和是否接近180度: {math.isclose(total_sum, 180)}")


if __name__ == "__main__":
    calculate_triangle_angles()