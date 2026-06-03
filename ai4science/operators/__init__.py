"""注册所有可用算子."""

from core.operators import OperatorRegistry
from .power import PowerOperator
from .binary import BinaryOperator
from .ternary import TernaryOperator
from .math_ops import LogOperator, ExpOperator, TrigOperator


def register_all(reg: OperatorRegistry) -> OperatorRegistry:
    reg.register(PowerOperator())
    reg.register(BinaryOperator())
    reg.register(TernaryOperator())
    reg.register(LogOperator())
    reg.register(ExpOperator())
    reg.register(TrigOperator())
    return reg
