import time


class Timer:
    """记录多次运行时间（使用 time.perf_counter，单调递增，不受 NTP 调整影响）"""

    def __init__(self):
        self.times = []
        self._running = False
        self.start()

    def start(self):
        """启动计时器"""
        self.tik = time.perf_counter()
        self._running = True

    def stop(self):
        """停止计时器并将时间记录在列表中"""
        if not self._running:
            raise RuntimeError("stop() 前必须先调用 start()")
        self.times.append(time.perf_counter() - self.tik)
        self._running = False
        return self.times[-1]

    def avg(self):
        """返回平均时间"""
        if not self.times:
            return 0.0
        return sum(self.times) / len(self.times)

    def sum(self):
        """返回时间总和"""
        return sum(self.times)

    def cumsum(self):
        """返回累计时间"""
        total = 0.0
        result = []
        for t in self.times:
            total += t
            result.append(total)
        return result
