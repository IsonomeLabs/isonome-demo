"""CortexLayer — discrepancy watcher and natural-language advisor."""
from __future__ import annotations

from collections import deque

from isonome_demo.layers.base import LayerBase
from isonome_demo.core.state import RawSensorState, CanonicalActionChunk, ExecutionResult, Discrepancy, CortexAdvice


class DiscrepancyBuffer:
    """Ring buffer of observed intent-vs-outcome discrepancies."""

    def __init__(self, size: int = 10) -> None:
        self._buf: deque[Discrepancy] = deque(maxlen=size)

    def add(self, intended: CanonicalActionChunk, actual: ExecutionResult, raw: RawSensorState) -> None:
        self._buf.append(Discrepancy(intended=intended, actual=actual, raw_state=raw))

    def last(self) -> Discrepancy | None:
        return self._buf[-1] if self._buf else None

    def __len__(self) -> int:
        return len(self._buf)


class CortexLayer(LayerBase):
    """Discrepancy watcher: observes execution results and advises JEPA.

    Cortex NEVER touches motors. It only produces natural-language advice
    that gets injected into JEPA's prompt on the next tick.
    """

    def __init__(self, frequency_hz: float = 0.5) -> None:
        super().__init__(frequency_hz)
        self.buffer = DiscrepancyBuffer(size=10)

    def advise(self) -> list[CortexAdvice]:
        """Analyze the buffer and generate advice for JEPA."""
        if len(self.buffer) < 2:
            return []
        last = self.buffer.last()
        if last is None:
            return []
        error = last.actual.error_metric
        if error > 0.1:
            return [CortexAdvice(
                text=f"Large tracking error detected: {error:.3f}. Consider slower approach.",
                summary=f"error={error:.3f}",
                priority="high",
            )]
        return []

    def build_prompt(self, raw_state: RawSensorState, advice: list[CortexAdvice]) -> str:
        """Build the prompt for JEPA, injecting any advice."""
        prompt = f"Current proprioception: {raw_state.proprioception.tolist()[:3]}..."
        if advice:
            prompt += "\nAdvice: " + "; ".join(a.text for a in advice)
        return prompt

    async def boot(self) -> None:
        await super().boot()
        print(f"[CORTEX] Booted @ {self.frequency_hz} Hz")

    async def shutdown(self) -> None:
        await super().shutdown()
        print("[CORTEX] Shutdown")
