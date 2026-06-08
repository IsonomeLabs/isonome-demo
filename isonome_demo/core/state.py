"""Isonome Demo state models — Frozen Brain + Learned Nervous System.

All tensor-bearing models use custom validators for torch.Tensor and override
model_dump() to serialize tensors as nested lists.
"""
from __future__ import annotations

import time
from typing import Any, List, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator


class RawSensorState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    """Uncorrected proprioception and camera frames. Never post-processed."""

    proprioception: torch.Tensor
    camera_frames: List[torch.Tensor] = Field(default_factory=list)
    timestamp: float = Field(default_factory=time.time)

    @field_validator("proprioception", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        return torch.as_tensor(v)

    @field_validator("camera_frames", mode="before")
    @classmethod
    def _validate_tensor_list(cls, v: Any) -> List[torch.Tensor]:
        if v is None:
            return []
        return [torch.as_tensor(item) for item in v]

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["proprioception"] = self.proprioception.tolist()
        d["camera_frames"] = [f.tolist() for f in self.camera_frames]
        return d


class CanonicalActionChunk(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    """VLA-native action space. Body-agnostic."""

    actions: torch.Tensor  # shape: [chunk_size, canonical_dim]
    is_frozen_policy_output: Literal[True] = True

    @field_validator("actions", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        return torch.as_tensor(v)

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["actions"] = self.actions.tolist()
        return d


class CorrectedMotorCommand(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    """Robot-specific motor commands after kernel correction."""

    commands: torch.Tensor
    robot_hash: str = ""

    @field_validator("commands", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        return torch.as_tensor(v)

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["commands"] = self.commands.tolist()
        return d


class CortexAdvice(BaseModel):
    """Natural language advice from Cortex to JEPA."""

    text: str
    summary: str = ""
    priority: Literal["low", "medium", "high", "critical"] = "medium"
    target_layer: str = "jepa"


class ExecutionResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    """What actually happened after motor execution."""

    final_proprioception: torch.Tensor
    success: bool = True
    error_metric: float = 0.0

    @field_validator("final_proprioception", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        return torch.as_tensor(v)

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["final_proprioception"] = self.final_proprioception.tolist()
        return d


class Discrepancy(BaseModel):
    """A single observed difference between intent and outcome."""

    intended: CanonicalActionChunk
    actual: ExecutionResult
    raw_state: RawSensorState
    timestamp: float = Field(default_factory=time.time)


class SafeMotorCommand(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    """Motor command after safety enforcement."""

    command: torch.Tensor
    was_clamped: bool = False
    emergency_stop: bool = False

    @field_validator("command", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        return torch.as_tensor(v)

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["command"] = self.command.tolist()
        return d
