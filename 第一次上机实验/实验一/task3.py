def task3_list_experiment():

    s_orig =[2,7,5,3,11]
    t=[13,21,17]

    def reset_s():
        return list(s_orig)

    s = reset_s()
    s[0] = 99
    print(f"s[i] = x        -> 修改首位: {s}")

    s = reset_s()
    s[1:3] = [10, 20]
    print(f"s[i:j] = t     -> 切片替换: {s}")

    s = reset_s()
    s[0:6:2] = [11, 22, 33]  # 步长切片替换，元素个数需匹配
    print(f"s[i:j:k] = t   -> 步长切片替换: {s}")

    # 2. 删除运算
    s = reset_s()
    del s[1:4]
    print(f"del s[i:j]     -> 删除索引1到3: {s}")

    s = reset_s()
    del s[0:10:3]
    print(f"del s[i:j:k]   -> 步长删除: {s}")

    # 3. 基础方法
    s = reset_s()
    s.append(100)
    print(f"s.append(x)    -> 末尾追加100: {s}")

    s = reset_s()
    s_copy = s.copy()
    print(f"s.copy()       -> 复制列表: {s_copy}")

    s = reset_s()
    s.clear()
    print(f"s.clear()      -> 清空列表: {s}")

    # 4. 扩展与重复
    s = reset_s()
    s.extend(t)
    print(f"s.extend(t)    -> 扩展列表t: {s}")

    s = reset_s()
    s += t
    print(f"s += t         -> 加法合并: {s}")

    s = reset_s()
    s *= 2
    print(f"s *= n         -> 列表翻倍: {s}")

    # 5. 插入、弹出与移除
    s = reset_s()
    s.insert(2, 88)
    print(f"s.insert(i, x) -> 在索引2插入88: {s}")

    s = reset_s()
    val = s.pop(3)
    print(f"s.pop(i)       -> 弹出索引3的值({val}): {s}")

    s = reset_s()
    s.remove(2)
    print(f"s.remove(x)    -> 移除元素9: {s}")

    # 6. 排序
    s = reset_s()
    s.sort()
    print(f"s.sort()       -> 升序排序: {s}")

    s = reset_s()
    s.sort(reverse=True)
    print(f"s.sort(rev)    -> 降序排序: {s}")


if __name__ == "__main__":
    task3_list_experiment()