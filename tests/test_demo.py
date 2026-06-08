"""Sanity tests for the Isonome demo package."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import torch

from isonome_demo.core.config import AppConfig
from isonome_demo.core.agent import Agent
from isonome_demo.core.safety import AgentMode
from isonome_demo.core.state import RawSensorState, CanonicalActionChunk
from isonome_demo.layers.soma import SomaLayer, NaiveMapper, SomaKernel
from isonome_demo.layers.jepa import JEPALayer
from isonome_demo.layers.cortex import CortexLayer, DiscrepancyBuffer
from isonome_demo.layers.reflex import ReflexLayer
from isonome_demo.layers.plasticity import PlasticityLayer


@pytest.mark.asyncio
async def test_agent_boot_shutdown():
    agent = Agent(AppConfig())
    await agent.boot()
    assert agent.mode == AgentMode.IDLE
    await agent.shutdown()


@pytest.mark.asyncio
async def test_layer_boot_shutdown():
    soma = SomaLayer(Path("dummy.urdf"), 100.0)
    await soma.boot()
    assert soma._active
    await soma.shutdown()
    assert not soma._active


def test_naive_mapper():
    mapper = NaiveMapper(joint_count=7, canonical_dim=14)
    canonical = torch.randn(1, 14)
    mapped = mapper.map(canonical)
    assert mapped.shape == (1, 7)


def test_naive_mapper_pad():
    mapper = NaiveMapper(joint_count=20, canonical_dim=14)
    canonical = torch.randn(1, 14)
    mapped = mapper.map(canonical)
    assert mapped.shape == (1, 20)
    assert torch.all(mapped[:, 14:] == 0)


def test_soma_kernel():
    kernel = SomaKernel(canonical_dim=14, robot_dof=7)
    x = torch.randn(1, 14)
    out = kernel(x)
    assert out.shape == (1, 7)


def test_cortex_advice():
    cortex = CortexLayer(frequency_hz=0.5)
    advice = cortex.advise()
    assert isinstance(advice, list)


def test_reflex_clamp():
    reflex = ReflexLayer(frequency_hz=100.0, control_freq=100.0, policy_freq=1.0)
    from isonome_demo.core.state import CorrectedMotorCommand
    cmd = CorrectedMotorCommand(commands=torch.tensor([[1.5, -0.5, 2.0]]))
    safe = reflex.process(cmd)
    assert len(safe) == 1
    assert safe[0].was_clamped
    assert torch.all(torch.abs(safe[0].command) <= 1.0)


def test_discrepancy_buffer():
    buf = DiscrepancyBuffer(size=3)
    chunk = CanonicalActionChunk(actions=torch.zeros(1, 14))
    from isonome_demo.core.state import ExecutionResult
    result = ExecutionResult(final_proprioception=torch.zeros(7))
    raw = RawSensorState(proprioception=torch.zeros(7))

    buf.add(chunk, result, raw)
    buf.add(chunk, result, raw)
    assert len(buf) == 2
    buf.add(chunk, result, raw)
    buf.add(chunk, result, raw)  # should evict oldest
    assert len(buf) == 3
