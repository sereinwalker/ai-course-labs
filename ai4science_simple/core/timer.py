"""简单计时器：支持多次 stop 累积计时."""

import time


class Timer:
    """高精度计时器，基于 time.perf_counter.

    用法:
        ti = Timer()
        ... do work ...
        elapsed = ti.stop()          # 返回本次段耗时
        total = ti.total()           # 所有段累积耗时
        print(ti.cumsum())           # 各段累积和
        ti.reset()                   # 清零
    """

    def __init__(self):
        self._ticks = [time.perf_counter()]
        self._elapsed: list[float] = []

    def stop(self) -> float:
        """停止当前段计时，返回该段耗时（秒）."""
        now = time.perf_counter()
        dt = now - self._ticks[-1]
        self._elapsed.append(dt)
        self._ticks.append(now)
        return dt

    def cumsum(self) -> list[float]:
        """返回到每个 stop 时刻的累积耗时列表."""
        total = 0.0
        values = []
        for elapsed in self._elapsed:
            total += elapsed
            values.append(total)
        return values

    def total(self) -> float:
        """返回所有段的总耗时."""
        return sum(self._elapsed)

    def reset(self):
        """清零计时器，重新开始计时."""
        self._ticks.clear()
        self._elapsed.clear()
        self._ticks.append(time.perf_counter())
