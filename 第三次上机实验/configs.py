from copy import deepcopy
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    ValidationError,
    model_validator,
)
from pydantic_core import core_schema


class FloatLike(float):
    @classmethod
    def __get_pydantic_core_schema__(cls, _source_type: Any, _handler: Any):
        return core_schema.no_info_before_validator_function(
            cls._validate,
            core_schema.float_schema(),
        )

    @classmethod
    def _validate(cls, v: Any):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"需要数值类型(int/float)，当前为 {type(v).__name__}")
        return float(v)


Prob01 = Annotated[FloatLike, Field(ge=0.0, le=1.0)]
PositiveFloat = Annotated[FloatLike, Field(gt=0.0)]
NonNegativeFloat = Annotated[FloatLike, Field(ge=0.0)]


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    class RuntimeConfig(BaseModel):
        model_config = ConfigDict(extra="forbid")
        seed: StrictInt = Field(ge=0)
        deterministic: StrictBool

    class ArtifactsConfig(BaseModel):
        model_config = ConfigDict(extra="forbid")
        dir: StrictStr = Field(min_length=1)

    class ConstraintsConfig(BaseModel):
        model_config = ConfigDict(extra="forbid")
        max_acceptable_fpr: Prob01

    class ModelCfg(BaseModel):
        model_config = ConfigDict(extra="forbid")
        norm_type: Literal["l1", "l2"]

    class TrainConfig(BaseModel):
        model_config = ConfigDict(extra="forbid")
        initial_threshold: Prob01
        learning_rate: PositiveFloat
        num_epochs: StrictInt = Field(gt=0)
        l1_weight: NonNegativeFloat
        l2_weight_decay: NonNegativeFloat
        patience: StrictInt = Field(gt=0)
        batch_size: StrictInt = Field(gt=0)
        baseline_pos_weight: PositiveFloat

    class EvalConfig(BaseModel):
        model_config = ConfigDict(extra="forbid")

        class ThresholdGridConfig(BaseModel):
            model_config = ConfigDict(extra="forbid")
            min: Prob01
            max: Prob01
            steps: StrictInt = Field(gt=1)

            @model_validator(mode="after")
            def validate_min_max(self):
                if self.min >= self.max:
                    raise ValueError(
                        "eval.threshold_grid.min 必须小于 eval.threshold_grid.max"
                    )
                return self

        class ThresholdSweepConfig(BaseModel):
            model_config = ConfigDict(extra="forbid")
            min: Prob01
            max: Prob01
            steps: StrictInt = Field(gt=1)

            @model_validator(mode="after")
            def validate_min_max(self):
                if self.min >= self.max:
                    raise ValueError(
                        "eval.threshold_sweep.min 必须小于 eval.threshold_sweep.max"
                    )
                return self

        class CalibrationConfig(BaseModel):
            model_config = ConfigDict(extra="forbid")
            n_bins: StrictInt = Field(gt=1)
            strategy: Literal["uniform", "quantile"]

        class StratifyConfig(BaseModel):
            model_config = ConfigDict(extra="forbid")
            quantile_bins: StrictInt = Field(gt=1)
            min_group_size: StrictInt = Field(gt=0)
            group_columns: list[StrictStr] = Field(min_length=1)
            default_numeric_method: Literal["quantile", "categorical"] = "quantile"
            feature_methods: dict[StrictStr, Literal["quantile", "categorical"]] = (
                Field(default_factory=dict)
            )

            @model_validator(mode="after")
            def validate_feature_methods(self):
                unknown_features = set(self.feature_methods.keys()) - set(
                    self.group_columns
                )
                if unknown_features:
                    raise ValueError(
                        "eval.stratify.feature_methods 包含不在 group_columns 中的字段: "
                        f"{sorted(unknown_features)}"
                    )
                return self

        class BootstrapConfig(BaseModel):
            model_config = ConfigDict(extra="forbid")
            n_samples: StrictInt = Field(gt=0)

        batch_size: StrictInt = Field(gt=0)
        threshold_grid: ThresholdGridConfig
        threshold_sweep: ThresholdSweepConfig
        calibration: CalibrationConfig
        stratify: StratifyConfig
        bootstrap: BootstrapConfig
        weight_prune_threshold: NonNegativeFloat

    class PreprocessConfig(BaseModel):
        model_config = ConfigDict(extra="forbid")
        drop_columns: list[StrictStr] = Field(min_length=1)
        earlies_creditline_format: StrictStr = Field(min_length=1)
        float_dtype: Literal["float32", "float64"]
        employment_map: dict[StrictStr, StrictInt] = Field(min_length=1)

    runtime: RuntimeConfig
    artifacts: ArtifactsConfig
    constraints: ConstraintsConfig
    model: ModelCfg
    train: TrainConfig
    eval: EvalConfig
    preprocess: PreprocessConfig

    @model_validator(mode="after")
    def validate_cross_field_constraints(self):
        if not (
            self.eval.threshold_grid.min
            <= self.train.initial_threshold
            <= self.eval.threshold_grid.max
        ):
            raise ValueError(
                "train.initial_threshold 必须落在 [eval.threshold_grid.min, eval.threshold_grid.max] 区间内"
            )
        return self


def load_experiment_config_from_yaml(config_path="configs.yaml", overrides=None):
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"未找到配置文件: {path.resolve()}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise TypeError("配置文件必须是 YAML 字典（key-value 结构）")

    cfg = deepcopy(raw)
    if overrides:
        if not isinstance(overrides, dict):
            raise TypeError("overrides 必须是 dict")

        # 递归深合并，避免浅层 update 导致整段配置被覆盖丢字段
        def _deep_update(base: dict, patch: dict) -> dict:
            result = deepcopy(base)
            for key, value in patch.items():
                if (
                    key in result
                    and isinstance(result[key], dict)
                    and isinstance(value, dict)
                ):
                    result[key] = _deep_update(result[key], value)
                else:
                    result[key] = deepcopy(value)
            return result

        cfg = _deep_update(cfg, overrides)

    try:
        validated = ExperimentConfig.model_validate(cfg)
    except ValidationError as e:
        raise ValueError(f"配置校验失败:\n{e}") from e

    return validated.model_dump()
