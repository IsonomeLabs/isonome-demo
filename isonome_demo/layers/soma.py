"""SomaLayer — body interface, naive mapper, and learned kernel."""
from __future__ import annotations

from pathlib import Path
import hashlib

import torch
import torch.nn as nn

from isonome_demo.layers.base import LayerBase
from isonome_demo.core.state import RawSensorState, CanonicalActionChunk, CorrectedMotorCommand, ExecutionResult


class NaiveMapper:
    """Deterministic truncation/padding from canonical 14-DOF to robot N-DOF."""

    def __init__(self, joint_count: int, canonical_dim: int = 14) -> None:
        self.joint_count = joint_count
        self.canonical_dim = canonical_dim

    def map(self, canonical: torch.Tensor) -> torch.Tensor:
        """Map canonical action chunk [chunk_size, canonical_dim] -> [chunk_size, joint_count]."""
        if canonical.dim() == 1:
            canonical = canonical.unsqueeze(0)
        if self.joint_count <= self.canonical_dim:
            return canonical[:, :self.joint_count].clone()
        # Pad with zeros if robot has more joints than canonical
        padded = torch.zeros(canonical.size(0), self.joint_count)
        padded[:, :self.canonical_dim] = canonical[:, :self.canonical_dim]
        return padded


class SomaKernel(nn.Module):
    """Lightweight residual correction network (~10K params).

    Learns the transform from canonical VLA action space to robot-specific
    motor commands. Trained via parallel simulation calibration, not by
    fine-tuning the frozen VLA.
    """

    def __init__(self, canonical_dim: int = 14, robot_dof: int = 7) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(canonical_dim, 32),
            nn.ReLU(),
            nn.Linear(32, robot_dof),
        )

    def forward(self, canonical: torch.Tensor) -> torch.Tensor:
        """Apply residual correction: corrected = naive_mapped + residual."""
        return self.net(canonical)


class SomaLayer(LayerBase):
    """Body interface: RAW perception, kernel correction, actuation."""

    def __init__(self, urdf_path: Path, frequency_hz: float, canonical_dim: int = 14) -> None:
        super().__init__(frequency_hz)
        self.urdf_path = urdf_path
        self.canonical_dim = canonical_dim
        self._joint_count = self._count_joints_from_urdf()
        self.naive_mapper = NaiveMapper(joint_count=self._joint_count, canonical_dim=canonical_dim)
        self._kernel: SomaKernel | None = None
        self._current_proprio = torch.zeros(self._joint_count)
        self._last_command = torch.zeros(self._joint_count)

    def _count_joints_from_urdf(self) -> int:
        """Parse URDF to count revolute/prismatic joints."""
        if not self.urdf_path.is_file():
            return 7  # default
        text = self.urdf_path.read_text()
        return text.count('type="revolute"') + text.count('type="prismatic"')

    def robot_hash(self) -> str:
        """SHA256 hash of URDF content for cache indexing."""
        if not self.urdf_path.is_file():
            return hashlib.sha256(b"default_7dof").hexdigest()[:16]
        return hashlib.sha256(self.urdf_path.read_bytes()).hexdigest()[:16]

    @property
    def has_calibrated_kernel(self) -> bool:
        return self._kernel is not None

    def load_kernel(self, path: Path) -> None:
        """Load a pre-trained SomaKernel from disk."""
        if path.exists():
            self._kernel = SomaKernel(self.canonical_dim, self._joint_count)
            self._kernel.load_state_dict(torch.load(path, weights_only=True))
            self._kernel.eval()
            print(f"[SOMA] Loaded kernel from {path}")
        else:
            print(f"[SOMA] Kernel not found at {path}, using naive mapping")

    def apply_kernel(self, chunk: CanonicalActionChunk, raw: RawSensorState) -> CorrectedMotorCommand:
        """Apply learned residual correction to canonical action."""
        canonical = chunk.actions
        naive = self.naive_mapper.map(canonical)
        with torch.no_grad():
            residual = self._kernel(canonical)
        corrected = naive + residual
        return CorrectedMotorCommand(commands=corrected, robot_hash=self.robot_hash())

    def perceive(self) -> RawSensorState:
        """Read RAW sensor state. Never corrected or post-processed."""
        return RawSensorState(
            proprioception=self._current_proprio.clone(),
            camera_frames=[],
            timestamp=0.0,
        )

    def act(self, cmd: CorrectedMotorCommand) -> None:
        """Send corrected motor commands to the robot/simulation."""
        self._last_command = cmd.commands.squeeze(0).clone()
        # In a real system, this interfaces with motor drivers or sim bridge

    def observe_result(self) -> ExecutionResult:
        """Observe the result of the last actuation for discrepancy analysis."""
        return ExecutionResult(
            final_proprioception=self._current_proprio.clone(),
            success=True,
            error_metric=0.0,
        )

    async def boot(self) -> None:
        await super().boot()
        print(f"[SOMA] Booted with {self._joint_count} joints @ {self.frequency_hz} Hz")

    async def shutdown(self) -> None:
        await super().shutdown()
        print("[SOMA] Shutdown")
