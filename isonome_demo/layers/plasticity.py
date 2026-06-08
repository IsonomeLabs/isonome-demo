"""PlasticityLayer — kernel persistence and runtime state management."""
from __future__ import annotations

from pathlib import Path

from isonome_demo.layers.base import LayerBase


class PlasticityLayer(LayerBase):
    """Manages kernel loading/saving and runtime adaptation state."""

    def __init__(self, kernel_dir: str = "~/.isonome/kernels") -> None:
        super().__init__(frequency_hz=0.0)
        self.kernel_dir = Path(kernel_dir).expanduser()
        self.kernel_dir.mkdir(parents=True, exist_ok=True)

    def kernel_path(self, robot_hash: str) -> Path:
        return self.kernel_dir / f"{robot_hash}.pt"

    async def boot(self) -> None:
        await super().boot()
        print(f"[PLASTICITY] Booted, kernel_dir={self.kernel_dir}")

    async def shutdown(self) -> None:
        await super().shutdown()
        print("[PLASTICITY] Shutdown")
