"""Hello Multi-Agent — coordination demo.

Demonstrates Isonome's multi-agent decomposition:
  - A pick-and-place task is split into 3 agents: locomotion, arm, gripper
  - Each agent runs its own VLA instance
  - Coordination via event/guard FSM (not learned implicit sync)
  - Guard conditions enforce safety (e.g., "do not grasp while base is moving")
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Literal

import torch


@dataclass
class AgentState:
    """Runtime state for a single agent track."""
    agent_id: str
    phase: Literal["idle", "running", "done", "blocked"] = "idle"
    proprio: torch.Tensor = field(default_factory=lambda: torch.zeros(7))
    target: torch.Tensor = field(default_factory=lambda: torch.zeros(3))


class FSMCoordinator:
    """Explicit finite-state machine coordinator.

    Replaces learned implicit synchronization with debuggable event/guard rules.
    """

    def __init__(self) -> None:
        self.global_phase: Literal["approach", "reach", "grasp", "lift", "place", "done"] = "approach"
        self.agents: dict[str, AgentState] = {}
        self._transitions = {
            "approach": ("reach", lambda s: s["locomotion"].phase == "done"),
            "reach": ("grasp", lambda s: s["arm"].phase == "done"),
            "grasp": ("lift", lambda s: s["gripper"].phase == "done"),
            "lift": ("place", lambda s: s["arm"].phase == "done"),
            "place": ("done", lambda s: s["gripper"].phase == "done"),
        }

    def register(self, agent_id: str) -> None:
        self.agents[agent_id] = AgentState(agent_id=agent_id)

    def tick(self) -> None:
        """Evaluate guards and advance global phase."""
        if self.global_phase == "done":
            return
        next_phase, guard = self._transitions.get(self.global_phase, (None, lambda _: False))
        if next_phase and guard(self.agents):
            print(f"  [FSM] Phase transition: {self.global_phase} -> {next_phase}")
            self.global_phase = next_phase
            # Reset agent phases for next stage
            for a in self.agents.values():
                if a.phase == "done":
                    a.phase = "idle"

    def get_active_agents(self) -> list[str]:
        """Return which agents should run in the current global phase."""
        phase_map = {
            "approach": ["locomotion"],
            "reach": ["arm"],
            "grasp": ["gripper"],
            "lift": ["arm"],
            "place": ["arm", "gripper"],
            "done": [],
        }
        return phase_map.get(self.global_phase, [])


class MockMultiAgentRuntime:
    """Simplified runtime demonstrating multi-agent coordination."""

    def __init__(self) -> None:
        self.coordinator = FSMCoordinator()
        self.coordinator.register("locomotion")
        self.coordinator.register("arm")
        self.coordinator.register("gripper")
        self._tick = 0

    def _agent_tick(self, agent_id: str) -> None:
        state = self.coordinator.agents[agent_id]
        if state.phase == "idle":
            state.phase = "running"
            print(f"  [{agent_id:12s}] Starting task...")
        elif state.phase == "running":
            # Simulate work: progress toward target
            state.proprio += torch.randn_like(state.proprio) * 0.05
            if torch.norm(state.proprio[:3]) > 0.4:
                state.phase = "done"
                print(f"  [{agent_id:12s}] Task complete.  proprio={state.proprio[:3].tolist()}")

    async def run(self, max_ticks: int = 40) -> None:
        print("\n=== Isonome Demo: Multi-Agent Coordination ===\n")
        print("Task: Pick up the red cup and place it on the shelf")
        print("Agents: locomotion | arm | gripper")
        print("Coordination: Explicit FSM with guard conditions\n")

        while self._tick < max_ticks and self.coordinator.global_phase != "done":
            print(f"--- Tick {self._tick + 1:2d} | Global Phase: {self.coordinator.global_phase} ---")

            # Run active agents
            for agent_id in self.coordinator.get_active_agents():
                self._agent_tick(agent_id)

            # Evaluate coordination guards
            self.coordinator.tick()

            self._tick += 1
            await asyncio.sleep(0.05)

        print(f"\nCompleted in {self._tick} ticks.")
        print("\nKey concepts demonstrated:")
        print("  1. Task decomposition into independent agent tracks")
        print("  2. Explicit FSM coordination (events/guards, not learned sync)")
        print("  3. Safety via guard conditions (e.g., don't grasp while moving)")
        print("  4. Each agent runs its own frozen VLA instance")


async def main() -> None:
    runtime = MockMultiAgentRuntime()
    await runtime.run()


if __name__ == "__main__":
    asyncio.run(main())
