def is_sorted(s):
    for i in range(len(s) - 1):
        if s[i] > s[i + 1]:
            return False
    return True


def qsort(s):
    if len(s) <= 1: return s
    s_less = []
    s_greater = []
    s_equal = []
    pivot = s[0]
    for k in s:
        if k < pivot:
            s_less.append(k)
        elif k > pivot:
            s_greater.append(k)
        else:
            s_equal.append(k)
    return qsort(s_less) + s_equal + qsort(s_greater)


def binary_search(s, low, high, k):
    if low > high:
        return -1

    mid = (low + high) // 2

    if s[mid] == k:
        return mid
    elif k < s[mid]:
        return binary_search(s, low, mid - 1, k)
    else:
        return binary_search(s, mid + 1, high, k)

s = [5, 6, 21, 32, 51, 60, 67, 73, 77, 99]

if not is_sorted(s):
    s = qsort(s)
    print("排序后的列表:", s)

print(binary_search(s, 0, len(s) - 1, 5))
print(binary_search(s, 0, len(s) - 1, 31))
print(binary_search(s, 0, len(s) - 1, 99))
print(binary_search(s, 0, len(s) - 1, 64))
print(binary_search(s, 0, len(s) - 1, 51))