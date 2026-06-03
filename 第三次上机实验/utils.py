import numpy as np
import pandas as pd


class DataUtils:
    def __init__(self, df, config=None):
        self.df = df.copy()
        self.config = config or {}

        required_keys = {
            "earlies_creditline_format",
            "employment_map",
            "float_dtype",
            "drop_columns",
        }
        missing_keys = sorted(required_keys - set(self.config.keys()))
        if missing_keys:
            raise KeyError(f"预处理配置缺少必要字段: {missing_keys}")

        self.earlies_creditline_format = self.config["earlies_creditline_format"]
        self.employment_map = self.config["employment_map"]
        dtype_name = self.config["float_dtype"]
        self.target_dtype = np.float64 if dtype_name == "float64" else np.float32

        # 1. 删除高基数和无意义特征
        # 注意：保留了 subGrade，删除了 grade，因为 subGrade 信息更丰富
        cols_to_drop = self.config["drop_columns"]
        self.df = self.df.drop(
            columns=[c for c in cols_to_drop if c in self.df.columns]
        )

    def date_init(self, issue_date_min=None):
        # 将日期转换为 datetime 类型
        self.df["issueDate"] = pd.to_datetime(self.df["issueDate"], errors="coerce")
        self.df["earliesCreditLine"] = pd.to_datetime(
            self.df["earliesCreditLine"],
            format=self.earlies_creditline_format,
            errors="coerce",
        )

        # 强特征构造：信用历史长度 (借款日 - 首次开户日) 的天数
        self.df["credit_history_days"] = (
            self.df["issueDate"] - self.df["earliesCreditLine"]
        ).dt.days

        # 处理 issueDate 基准天数
        if issue_date_min is None:
            issue_date_min = self.df["issueDate"].min()
        self.df["issue_days_diff"] = (self.df["issueDate"] - issue_date_min).dt.days

        # 提取月份特征（带有季节性信息）
        self.df["issue_month"] = self.df["issueDate"].dt.month

        # 删除原始日期列
        self.df = self.df.drop(columns=["issueDate", "earliesCreditLine"])

        return issue_date_min

    def subgrade_process(self):
        # 将 subGrade (A1~G5) 转换为 1~35 的数值
        if "subGrade" in self.df.columns:

            def subgrade2int(x):
                if pd.isnull(x):
                    return np.nan
                x_str = str(x).strip()
                if len(x_str) != 2 or not x_str[0].isalpha() or not x_str[1].isdigit():
                    return np.nan
                grade = x_str[0].upper()
                rank = int(x_str[1])
                if grade < "A" or grade > "G" or rank < 1 or rank > 5:
                    return np.nan
                return (ord(grade) - ord("A")) * 5 + rank

            self.df["subGrade"] = self.df["subGrade"].map(subgrade2int)

    def employment_length_process(self):
        # 向量化映射工龄
        if "employmentLength" in self.df.columns:
            self.df["employmentLength"] = self.df["employmentLength"].map(
                self.employment_map
            )

    def pipeline(self, issue_date_min=None):
        # 1. 日期处理
        actual_issue_min = self.date_init(issue_date_min)

        # 2. 评级处理
        self.subgrade_process()

        # 3. 工作年限处理
        self.employment_length_process()

        # 4. 强制类型转换检查
        for col in self.df.columns:
            if self.df[col].dtype == "object":
                self.df[col] = pd.to_numeric(self.df[col], errors="coerce")

        # 5. 内存优化与 PyTorch 对齐
        self.df = self.df.astype(self.target_dtype)

        return self.df, actual_issue_min
