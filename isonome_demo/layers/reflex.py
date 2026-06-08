"""ReflexLayer — safety enforcement and action interpolation."""
from __future__ import annotations

import torch

from isonome_demo.layers.base import LayerBase
from isonome_demo.core.state import CorrectedMotorCommand, SafeMotorCommand


class ReflexLayer(LayerBase):
    """Safety enforcement at ~100 Hz (or 1 kHz on dedicated CPU thread).

    Responsibilities:
      - Interpolate from policy frequency to control frequency
      - Clamp commands to joint limits
      - Enforce velocity limits
      - Trigger emergency stance / E-stop
    """

    def __init__(self, frequency_hz: float, control_freq: float, policy_freq: float) -> None:
        super().__init__(frequency_hz)
        self.control_freq = control_freq
        self.policy_freq = policy_freq
        self._joint_limits = None

    def process(self, corrected: CorrectedMotorCommand) -> list[SafeMotorCommand]:
        """Interpolate and enforce safety on corrected motor commands."""
        commands = corrected.commands  # [chunk_size, robot_dof]
        safe_commands = []
        for i in range(commands.size(0)):
            cmd = commands[i]
            clamped, was_clamped = self._clamp(cmd)
            safe_commands.append(SafeMotorCommand(
                command=clamped,
                was_clamped=was_clamped,
                emergency_stop=False,
            ))
        return safe_commands

    def _clamp(self, cmd: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Clamp command to [-1, 1] for demo purposes."""
        clamped = torch.clamp(cmd, -1.0, 1.0)
        was_clamped = not torch.allclose(cmd, clamped, atol=1e-5)
        return clamped, was_clamped

    async def boot(self) -> None:
        await super().boot()
        print(f"[REFLEX] Booted @ {self.frequency_hz} Hz (control={self.control_freq} Hz, policy={self.policy_freq} Hz)")

    async def shutdown(self) -> None:
        await super().shutdown()
        print("[REFLEX] Shutdown")
