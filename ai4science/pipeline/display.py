"""结果展示：logging 输出 top-N 结果."""

import logging
import os

from core.feature_information import FeatureInformation

logger = logging.getLogger("sisso")


def display_result(results: list[FeatureInformation], top_n: int, path: str):
    """输出结果日志文件."""
    lines = [["id", "r2", "loss", "model"]]
    for i, r in enumerate(results[:top_n]):
        lines.append(
            [
                str(r.get_id()),
                str(r.get_r2()),
                str(r.get_loss()),
                r.get_full_name(),
            ]
        )

    # 格式化输出
    log_text = "\n" + "\n".join("{:<5}{:<15}{:<15}{}".format(*line) for line in lines)
    logger.info(log_text)

    log_path = os.path.join(path, "result.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(log_text)
    logger.info(f"日志已写入: {log_path}")
