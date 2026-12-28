"""
Loop detection for the agent loop.

A stuck agent repeats the same tool call verbatim, turn after turn: a failing
edit it keeps retrying unchanged, a command that keeps erroring, a re-read of
a file that never changes. `max_turns` eventually catches these, but only
after burning up to hundreds of turns of tokens and tool side effects.

LoopDetector fingerprints every tool call (tool name + canonical argument
JSON) and tracks the current streak of consecutive identical fingerprints.
It answers with one of two escalating responses:

1. Nudge — at ``nudge_repetitions``, a synthetic user message tells the model
   it is repeating itself and to change approach. A healthy agent reacts
   (different arguments, a different tool, an explanation); any different
   call resets the streak. Fires at most once per streak.
2. Stop — at ``stop_repetitions``, the run ends with ``StopReason.LOOP``. By
   then the model has repeated the *identical* call several more times after
   being explicitly warned, which is as close to "genuinely stuck" as we can
   measure without judging content.

Deliberately not checked: tool *results*. A polling agent waits on identical
calls whose results only change at the end, and an error-retry loop can have
bouncing error text. The call fingerprint alone, combined with the nudge
first, keeps false positives rare without needing heuristics about output.
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum, auto

from .core.types import ToolCall

ToolCallFingerprint = tuple[str, str]


class LoopAction(Enum):
    NONE = auto()
    NUDGE = auto()
    STOP = auto()


@dataclass
class LoopDecision:
    action: LoopAction = LoopAction.NONE
    tool_name: str = ""
    repetitions: int = 0


def fingerprint_tool_call(tool_call: ToolCall) -> ToolCallFingerprint:
    try:
        arguments = json.dumps(
            tool_call.arguments, sort_keys=True, separators=(",", ":"), default=str
        )
    except (TypeError, ValueError):  # non-serialisable arguments — fall back to repr
        arguments = repr(tool_call.arguments)
    return (tool_call.name, arguments)


@dataclass
class LoopDetector:
    nudge_repetitions: int = 3
    stop_repetitions: int = 6
    _streak_key: ToolCallFingerprint | None = None
    _streak_count: int = 0
    _nudged: bool = False

    def observe(self, tool_calls: Iterable[ToolCall]) -> LoopDecision:
        """Fold a turn's tool calls into the streak and decide what to do."""
        for tool_call in tool_calls:
            key = fingerprint_tool_call(tool_call)
            if key == self._streak_key:
                self._streak_count += 1
            else:
                self._streak_key = key
                self._streak_count = 1
                self._nudged = False

        if self._streak_key is None:
            return LoopDecision()

        # Stop is checked first so a streak that jumps past both thresholds
        # (or a config where nudge >= stop) terminates instead of nudging.
        if self.stop_repetitions > 0 and self._streak_count >= self.stop_repetitions:
            return LoopDecision(
                action=LoopAction.STOP,
                tool_name=self._streak_key[0],
                repetitions=self._streak_count,
            )
        if (
            self.nudge_repetitions > 0
            and self._streak_count >= self.nudge_repetitions
            and not self._nudged
        ):
            self._nudged = True
            return LoopDecision(
                action=LoopAction.NUDGE,
                tool_name=self._streak_key[0],
                repetitions=self._streak_count,
            )
        return LoopDecision()

    def reset(self) -> None:
        """Forget the current streak (e.g. after compaction changed the context)."""
        self._streak_key = None
        self._streak_count = 0
        self._nudged = False

    @property
    def current_repetitions(self) -> int:
        return self._streak_count


DEFAULT_LOOP_NUDGE_PROMPT = """\
You have called {tool} with exactly the same arguments {count} times in a row.
You appear to be stuck in a loop. Do not repeat this identical call again.

Re-read the results you already have, change your approach, or ask the user
how to proceed. If the repetition is intentional (e.g. waiting on a
background job), vary the call so it makes progress — or stop and summarise
what you are waiting for.
"""
