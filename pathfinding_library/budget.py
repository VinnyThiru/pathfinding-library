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


# A private signal stops the search immediately when the next opcode
# would exceed the limit. It is separate from arithmetic errors.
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
    # Prepare the formula before counting so the budget measures search work.
    # Interpreted mode still walks the tree each time a priority is needed.
    score_fn = prepare(expression, mode)
    used = 0

    def trace(frame, event, arg):
        # All traced helper calls share the same counter from run_trial.
        nonlocal used
        # On entry to each Python function, ask for individual instruction events.
        # A single source line can execute many instructions.
        if event == "call":
            # Attach the callback before requesting opcodes. On CPython 3.13,
            # waiting until the return below can miss the first call to search.
            frame.f_trace = trace
            frame.f_trace_lines = False
            frame.f_trace_opcodes = True
        elif event == "opcode":
            # The event arrives before execution. With a budget of 10 we allow
            # instructions 1 through 10 and interrupt just before instruction 11.
            if used >= bytecode_budget:
                raise _Limit
            used += 1
        # Returning this function keeps tracing active inside the current call.
        return trace

    # CPython 3.12 requires opcode tracing enabled before settrace.
    current = sys._getframe()
    previous = current.f_trace_opcodes
    current.f_trace_opcodes = True
    try:
        sys.settrace(trace)
        cost = grid.search(score_fn)
    except _Limit:
        # No path cost was returned before the cap. This alone tells us nothing
        # about whether a path exists without the cap.
        return Trial(None, used, True)
    finally:
        # finally runs even after a return or exception. Stop counting before
        # scoring the result or trying the next candidate.
        sys.settrace(None)
        current.f_trace_opcodes = previous
        del current
    if not used:
        raise RuntimeError("Opcode tracing unavailable")
    return Trial(cost, used, False)
