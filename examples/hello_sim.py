"""Hello Simulation — demo with naive mapping only (no calibrated kernel).

Demonstrates the full loop:
  1. Load mock VLA backend
  2. Load a URDF
  3. Run 10 ticks: perceive → deliberate → act
  4. Show that without a calibrated kernel, the robot acts poorly (intentional)
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import torch

from isonome_demo.core.config import AppConfig, SimConfig, SomaConfig
from isonome_demo.core.agent import Agent
from isonome_demo.core.safety import AgentMode
from isonome_demo.core.state import RawSensorState, ExecutionResult, CorrectedMotorCommand
from examples.mock_vla import MockVLABackend

logging.basicConfig(level=logging.INFO)

DEFAULT_URDF = """<?xml version="1.0"?>
<robot name="demo_arm">
  <link name="base_link"/>
  <joint name="j1" type="revolute"><parent link="base_link"/><child link="l1"/><axis xyz="0 0 1"/></joint>
  <link name="l1"/>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><axis xyz="0 1 0"/></joint>
  <link name="l2"/>
  <joint name="j3" type="revolute"><parent link="l2"/><child link="l3"/><axis xyz="0 1 0"/></joint>
  <link name="l3"/>
  <joint name="j4" type="revolute"><parent link="l3"/><child link="l4"/><axis xyz="1 0 0"/></joint>
  <link name="l4"/>
  <joint name="j5" type="revolute"><parent link="l4"/><child link="l5"/><axis xyz="0 1 0"/></joint>
  <link name="l5"/>
  <joint name="j6" type="revolute"><parent link="l5"/><child link="l6"/><axis xyz="1 0 0"/></joint>
  <link name="l6"/>
  <joint name="j7" type="revolute"><parent link="l6"/><child link="l7"/><axis xyz="0 1 0"/></joint>
  <link name="l7"/>
</robot>
"""


class MockSomaAgent(Agent):
    """Agent with mock soma for demonstration."""

    def __init__(self, config: AppConfig) -> None:
        super().__init__(config)
        self._tick_count = 0
        self._mock_vla = MockVLABackend(canonical_dim=14)
        self._current_proprio = torch.zeros(self.soma.naive_mapper.joint_count)
        self._last_cmd = torch.zeros(self.soma.naive_mapper.joint_count)

    async def boot(self) -> None:
        await super().boot()
        self.jepa._policy = self._mock_vla

    async def _async_perceive(self) -> RawSensorState:
        joint_count = self.soma.naive_mapper.joint_count
        if self._current_proprio.numel() != joint_count:
            self._current_proprio = torch.zeros(joint_count)
        return RawSensorState(
            proprioception=self._current_proprio.clone(),
            camera_frames=[],
            timestamp=self._tick_count * 0.1,
        )

    async def _async_act(self, safe_commands: list) -> None:
        if safe_commands:
            cmd = safe_commands[0].command
            self._last_cmd = cmd.clone()
            # Naive mapping: actuator has systematic bias on axis 2
            self._current_proprio = cmd.clone()
            self._current_proprio[2] -= 0.15  # systematic bias!

    async def _async_observe_result(self) -> ExecutionResult:
        return ExecutionResult(
            final_proprioception=self._current_proprio.clone(),
            success=True,
            error_metric=0.15,
        )


async def main() -> None:
    config = AppConfig(
        agent_name="hello_sim",
        sim=SimConfig(gui=False),
        soma=SomaConfig(urdf_path="assets/urdfs/demo_arm.urdf"),
    )

    urdf_path = Path(config.soma.urdf_path)
    urdf_path.parent.mkdir(parents=True, exist_ok=True)
    if not urdf_path.exists():
        urdf_path.write_text(DEFAULT_URDF)

    agent = MockSomaAgent(config)
    await agent.boot()
    agent.mode = AgentMode.RUNTIME

    print("\n=== Isonome Demo: Hello Sim (Naive Mapping) ===\n")
    print("Without a calibrated kernel, the naive mapper causes systematic drift.")
    print(f"Robot joints: {agent.soma.naive_mapper.joint_count}")
    print()

    for tick in range(10):
        await agent.tick()
        agent._tick_count = tick + 1

        last = agent.cortex.buffer.last()
        if last is not None:
            intended = last.intended.actions[0, :3].tolist()
            actual = last.actual.final_proprioception[:3].tolist()
            delta = [a - b for a, b in zip(intended, actual)]
            print(
                f"Tick {tick + 1:2d} | "
                f"Intended[:3]: [{intended[0]:+.2f}, {intended[1]:+.2f}, {intended[2]:+.2f}] | "
                f"Actual[:3]:   [{actual[0]:+.2f}, {actual[1]:+.2f}, {actual[2]:+.2f}] | "
                f"Delta[:3]:    [{delta[0]:+.2f}, {delta[1]:+.2f}, {delta[2]:+.2f}]"
            )

    await agent.shutdown()
    print("\nDone. Notice the persistent -0.15m error on axis 2 (naive mapping bias).")
    print("Run hello_kernel.py to see the calibrated kernel correct this.\n")


if __name__ == "__main__":
    asyncio.run(main())
