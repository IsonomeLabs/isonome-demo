"""HardwareBridge — hardware interface stub.

In the production framework, this connects to ROS2, EtherCAT, or custom motor drivers.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class HardwareBridge(ABC):
    """Abstract base for hardware interfaces."""

    @abstractmethod
    def connect(self) -> None:
        pass

    @abstractmethod
    def send_commands(self, commands: list[float]) -> None:
        pass

    @abstractmethod
    def read_sensors(self) -> dict:
        pass


class StubHardwareBridge(HardwareBridge):
    """Stub implementation for testing without physical hardware."""

    def connect(self) -> None:
        print("[HARDWARE] Connected to stub hardware")

    def send_commands(self, commands: list[float]) -> None:
        print(f"[HARDWARE] Sent commands: {commands[:3]}...")

    def read_sensors(self) -> dict:
        return {"joints": [0.0] * 7, "timestamp": 0.0}
