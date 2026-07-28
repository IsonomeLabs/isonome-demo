# Isonome Architecture

## Overview

Isonome is a runtime for embodied AI. It uses a frozen VLA model as a generalist brain and provides a learned nervous system that adapts the brain to any robot body.

The architecture solves three problems with monolithic VLA models:

1. **Body bias**: a VLA trained on one morphology does not work on another
2. **Black-box coordination**: multi-task behavior is not debuggable
3. **Sim-to-real gap**: one-shot deployment gives unpredictable results

## The four chambers

### Chamber 1: Deliberative (LLM Orchestrator) — ~1 Hz

**Input**: natural language task, URDF, optional scene description
**Output**: task manifest (YAML)

The LLM decomposes the task into logical agents. It does not assign physical joints. It generates safety constraints, success criteria, and coordination rules.

### Chamber 2: Tactical (Morphology Analyzer) — Batch

**Input**: URDF, task manifest
**Output**: agent partition, topology hash

This chamber parses the URDF into a kinematic tree. It traces root-to-end-effector paths and clusters joints into chains. It binds logical agents to physical chains.

It generates a 32-dimensional topology vector and a SHA256 hash for cache indexing.

### Chamber 3: Operational (Coordination Engine) — 200 Hz

**Input**: agent partition, manifest coordination block
**Output**: merged whole-robot action vector

This chamber converts coordination rules into a deterministic finite state machine (FSM). At runtime it:

- Evaluates guard conditions against shared world state
- Triggers phase transitions
- Merges partial action vectors from parallel VLA agents

Merge strategies include priority, weighted average, and nullspace projection.

### Chamber 4: Reactive (Reflex Layer) — 1 kHz

**Input**: merged action vector
**Output**: safe motor commands

This chamber runs on a dedicated CPU thread. It has no GPU dependency. It performs:

- Joint limit clamping
- Velocity limit enforcement
- Emergency stance (triggered by IMU tilt or COM outside support polygon)
- Collision reflex (triggered by unexpected force)
- E-stop relay

All overrides are logged with timestamp, trigger condition, and action taken.

## Calibration pipeline

The simulation layer is the production calibration pipeline. It generates certified policy packages.

### Step 1: Parallel isolated calibration

For each agent:

1. Strip the URDF to the agent joints only
2. Spawn 256 parallel Isaac Lab environments
3. Apply domain randomization (mass, friction, damping, lighting, camera noise)
4. Optimize the affine action transform with CMA-ES
5. Require >95% isolated success rate before composition

### Step 2: Composition validation

Run full-body simulation with all agents, coordinator, and reflex layer:

- 1000 randomized episodes
- Attribute each failure to agent, guard, merge conflict, reflex, or physics
- Require >99% composition success rate before certification

### Step 3: Auto-adjustment

If composition fails:

1. Analyze failure patterns
2. Adjust guard thresholds, merge strategy, reflex gains, or prompt tuning
3. Maximum 5 iterations
4. >80% of failures resolve within 3 iterations

### Step 4: Export

The certified policy package (.zip) contains:

- Task manifest
- Per-agent policies
- Coordinator configuration
- Reflex gains
- Simulation metrics
- Certification video
- Deployment launcher

## Runtime: edge execution

### VLA runtime

- Load a single frozen VLA into GPU memory once
- Spawn N inference contexts (one per agent) with separate prompts and masks
- Route sensor data to per-agent observation ring buffers (size 10)
- Maintain lock-free shared world state at 200 Hz
- If inference exceeds the tick period: emit previous action and log deadline miss
- Hot-swap a single agent policy without restart
- Graceful degradation: a crashed agent holds position

### ROS2 integration

```bash
ros2 launch isonome_runtime policy.launch.py package:=policy_package.zip
```

**Topics**:

- `/isonome/agents/{agent_id}/partial_action` (debug)
- `/isonome/coordinator/full_action` (pre-reflex)
- `/isonome/reflex/safe_action` (final hardware command)
- `/isonome/fsm/phase` (current state)

## Topology vector

A 32-dimensional vector enables cache lookup and interpolation between morphologies.

| DIM | Feature | Normalization |
|-----|---------|---------------|
| 0-2 | Base type (fixed, diff-drive, holonomic, legged) | One-hot |
| 3-5 | Max DOF per arm | /20 |
| 6-8 | Max DOF per leg | /20 |
| 9-11 | End-effector type | One-hot |
| 12-14 | Link length ratios (arm) | Log scale |
| 15-17 | Mass ratios (arm vs torso) | /10 |
| 18-20 | Max torque ratios | /100 |
| 21-23 | Workspace volume (approx) | Log scale |
| 24-26 | Joint damping mean | /1.0 |
| 27-29 | Friction coefficients mean | /1.0 |
| 30 | Presence of head or gaze joints | Binary |
| 31 | Presence of force sensors | Binary |

Cache key: `SHA256(topology_hash + task_type + vla_model_version)`

## Safety architecture

```
+---------------------------------------------------+
|  Emergency stop (hardware + software)             |
+---------------------------------------------------+
|  Reflex layer (1 kHz, CPU-only)                   |
|  - Joint limit clamping                           |
|  - Velocity limits                                |
|  - Emergency stance                               |
|  - Collision reflex                               |
+---------------------------------------------------+
|  Coordination engine (200 Hz)                     |
|  - Deadlock detection (compile time)              |
|  - Guard evaluation                               |
|  - Action merge conflict resolution               |
+---------------------------------------------------+
|  VLA runtime (50-100 Hz)                          |
|  - Inference timeout handling                     |
|  - Graceful degradation                           |
|  - Deadline miss logging                          |
+---------------------------------------------------+
```

## Performance targets

| Metric | Target |
|--------|--------|
| VLA inference latency | <10 ms per agent (Jetson AGX Orin) |
| Coordination tick | <5 ms |
| Reflex tick | <1 ms |
| End-to-end latency | <20 ms |
| Deadline miss rate | <0.1% |
| Hot-swap reload | <2 seconds |
| Sim-to-real transfer | >85% of sim success rate |
| Pipeline throughput | <4 hours for novel morphology (4x A100) |
| Cache hit retrieval | <30 seconds |
