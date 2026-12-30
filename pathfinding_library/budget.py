"""Measure CPython opcode events for a single trusted search and its helpers.

Native work (including heapq internals) is not counted. Compare runs on the
same interpreter build. Run outside debuggers or coverage instrumentation.
"""
import sys
from dataclasses import dataclass
from typing import Optional

from .training import TrainingMap
from .compiler import prepare
from .expressions import Expression


class _Limit(BaseException):
    pass


@dataclass(frozen=True)
class Trial:
    cost: Optional[int]
    bytecodes: int
    exhausted: bool


def run_trial(grid: TrainingMap, expression: Expression, bytecode_budget: int,
              *, mode="compiled") -> Trial:
    """Stop before opcode budget+1. Invalid math propagates to the caller."""
    if type(bytecode_budget) is not int or bytecode_budget < 0:
        raise ValueError("Expected a nonnegative integer budget")
    if sys.implementation.name != "cpython" or sys.gettrace() is not None:
        raise RuntimeError("Use CPython without an active tracer")
    score_fn = prepare(expression, mode)
    used = 0

    def trace(frame, event, arg):
        nonlocal used
        if event == "call":
            frame.f_trace_lines = False
            frame.f_trace_opcodes = True
        elif event == "opcode":
            if used >= bytecode_budget:
                raise _Limit
            used += 1
        return trace

    # CPython 3.12 requires opcode tracing enabled before settrace.
    current = sys._getframe()
    previous = current.f_trace_opcodes
    current.f_trace_opcodes = True
    try:
        sys.settrace(trace)
        cost = grid.search(score_fn)
    except _Limit:
        return Trial(None, used, True)
    finally:
        sys.settrace(None)
        current.f_trace_opcodes = previous
        del current
    if not used:
        raise RuntimeError("Opcode tracing unavailable")
    return Trial(cost, used, False)
