n = int(input("请输入一个不小于-15的非零整数作为偏移量: "))
if n == 0 or n < -15:
    print("偏移量不符合要求。")
else:
    original_text = input("请输入要加密的字符串: ")
    encrypted_text = ""

    for char in original_text:
        new_unicode = ord(char) + n
        encrypted_text += chr(new_unicode)

    print(f"加密后的字符串为: {encrypted_text}")