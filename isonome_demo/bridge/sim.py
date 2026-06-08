"""SimBridge — simulation interface stub.

In the production framework, this connects to PyBullet, Isaac Lab, or MuJoCo MJX.
This demo version provides a mock interface for standalone demonstrations.
"""
from __future__ import annotations

import numpy as np


class SimBridge:
    """Mock simulation bridge for demo purposes."""

    def __init__(self, urdf_path: str, gui: bool = False) -> None:
        self.urdf_path = urdf_path
        self.gui = gui
        self._joint_positions = np.zeros(7)
        self._step_count = 0

    def reset(self) -> None:
        self._joint_positions = np.zeros(7)
        self._step_count = 0

    def step(self, commands: np.ndarray) -> dict:
        """Simulate one physics step with deterministic bias."""
        self._joint_positions += commands * 0.01
        self._step_count += 1
        return {
            "joint_positions": self._joint_positions.copy(),
            "step": self._step_count,
        }

    def get_camera(self) -> np.ndarray:
        """Return a dummy camera frame."""
        return np.zeros((240, 320, 3), dtype=np.uint8)
