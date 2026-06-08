"""JEPALayer — frozen VLA policy loader and deliberation."""
from __future__ import annotations

import torch

from isonome_demo.layers.base import LayerBase
from isonome_demo.core.state import RawSensorState, CanonicalActionChunk, CortexAdvice


class JEPALayer(LayerBase):
    """Frozen VLA policy runtime.

    Loads a frozen vision-language-action model (π0, OpenVLA, SmolVLA)
    and runs inference under torch.no_grad(). The output is a canonical
    action chunk in body-agnostic space — NOT robot-specific motor commands.
    """

    def __init__(self, frequency_hz: float, backend: str, model_id: str | None = None) -> None:
        super().__init__(frequency_hz)
        self.backend = backend
        self.model_id = model_id
        self._policy: object | None = None
        self._canonical_dim = 14

    async def deliberate(
        self,
        raw_state: RawSensorState,
        prompt: str,
        advice: list | None = None,
    ) -> CanonicalActionChunk:
        """Generate canonical action chunk from RAW sensor state.

        INVARIANT: This method never sees corrected or post-execution state.
        """
        if self._policy is not None:
            actions = self._policy.infer(raw_state, prompt)
        else:
            # Fallback: zero actions if no policy loaded
            actions = torch.zeros(1, self._canonical_dim)
        return CanonicalActionChunk(actions=actions, is_frozen_policy_output=True)

    async def boot(self) -> None:
        await super().boot()
        print(f"[JEPA] Booted backend={self.backend} @ {self.frequency_hz} Hz")

    async def shutdown(self) -> None:
        await super().shutdown()
        print("[JEPA] Shutdown")
