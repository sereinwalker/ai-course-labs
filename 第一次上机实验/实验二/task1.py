n_str = input("请输入一个正整数 n: ")
n = int(n_str)

if n <= 0:
    print("输入错误，请输入一个正整数。")
else:
    while n != 1:
        print(n, end=" ")

        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1

    print(1)