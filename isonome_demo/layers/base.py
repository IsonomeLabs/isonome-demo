"""Base class for all agent layers."""
from __future__ import annotations

from abc import ABC, abstractmethod


class LayerBase(ABC):
    """Abstract base for Soma, JEPA, Cortex, Reflex, and Plasticity layers."""

    def __init__(self, frequency_hz: float) -> None:
        self.frequency_hz = frequency_hz
        self.tick_period = 1.0 / frequency_hz if frequency_hz > 0 else float("inf")
        self._active = False

    @abstractmethod
    async def boot(self) -> None:
        self._active = True

    @abstractmethod
    async def shutdown(self) -> None:
        self._active = False
