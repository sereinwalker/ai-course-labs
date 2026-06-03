"""算子注册入口.

register_all() 将所有内置算子注册到 OperatorRegistry 中。
新增算子时在此处 import 并调用 registry.register() 即可。
"""

from core.operators import OperatorRegistry

from operators.binary import BinaryOperator
from operators.math_ops import CosOperator, ExpOperator, LogOperator, SinOperator
from operators.power import PowerOperator
from operators.ternary import TernaryOperator


def register_all(registry: OperatorRegistry):
    """注册所有内置算子到 registry."""
    registry.register(PowerOperator())
    registry.register(BinaryOperator())
    registry.register(TernaryOperator())
    registry.register(LogOperator())
    registry.register(ExpOperator())
    registry.register(SinOperator())
    registry.register(CosOperator())
