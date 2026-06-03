from collections.abc import Sequence

import pandas as pd

_ROUND_DIGITS = 10


class FeatureInformation:
    """储存每个特征的信息"""

    def __init__(
        self,
        id: int,
        data: pd.DataFrame,
        coef: Sequence[float] | None = None,
        r2: float = -1.0,
        loss: float = 0.0,
        parent_ids: list[int] | None = None,
    ):
        if id < 1:
            raise ValueError(f"id 必须 > 0，收到 {id}")
        if data.empty:
            raise ValueError("data 不能为空 DataFrame")
        coef = coef or []
        self.__id = id
        self.__data = data
        self.__coef = [round(i, _ROUND_DIGITS) for i in coef]
        self.__r2 = round(r2, _ROUND_DIGITS)
        self.__loss = round(loss, _ROUND_DIGITS)
        self.__parent_ids = parent_ids or []

    def get_name(self) -> str:
        return self.__data.columns[0]

    def get_coef(self) -> list[float]:
        return list(self.__coef)

    def get_id(self) -> int:
        return self.__id

    def get_r2(self) -> float:
        return self.__r2

    def get_parent_ids(self) -> list[int]:
        return list(self.__parent_ids)

    def set_parent_ids(self, parent_ids: list[int]):
        self.__parent_ids = list(parent_ids)

    def set_coef(self, c1: float, b: float = 0.0):
        self.__coef = [round(c1, _ROUND_DIGITS), round(b, _ROUND_DIGITS)]

    def set_r2(self, r2: float):
        self.__r2 = round(r2, _ROUND_DIGITS)

    def set_loss(self, loss: float):
        self.__loss = round(loss, _ROUND_DIGITS)

    def get_loss(self) -> float:
        return self.__loss

    def get_full_name(self) -> str:
        if len(self.__coef) < 2:
            return f"{self.__data.columns[0]}"
        c1 = self.__coef[0]
        b = self.__coef[1]
        expr = self.__data.columns[0]
        if b >= 0:
            return f"{c1}*{expr}+{b}"
        return f"{c1}*{expr}{b}"

    def get_full_data(self) -> pd.DataFrame:
        data_str = self.__data.columns[0]
        data_num = self.__data[data_str].to_numpy(dtype=float)

        if len(self.__coef) < 2:
            return pd.DataFrame(data_num, columns=[data_str])
        out_num = self.__coef[0] * data_num + self.__coef[1]
        return pd.DataFrame(out_num, columns=[self.get_full_name()])
