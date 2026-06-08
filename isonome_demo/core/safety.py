"""Safety governor and agent modes."""
from __future__ import annotations

from enum import Enum


class AgentMode(str, Enum):
    BOOT = "boot"
    IDLE = "idle"
    RUNTIME = "runtime"
    CALIBRATING = "calibrating"
    SAFE_STOP = "safe_stop"


class EmergencyStop(Exception):
    """Raised when the reflex layer triggers an emergency stop."""
    pass


class SafetyGovernor:
    """Determines whether critical operations are permitted in the current mode."""

    def __init__(self, agent: object) -> None:
        self._agent = agent

    def can_execute(self) -> bool:
        return self._agent.mode in (AgentMode.RUNTIME, AgentMode.CALIBRATING)

    def can_load_kernel(self) -> bool:
        return self._agent.mode in (AgentMode.IDLE, AgentMode.RUNTIME)
