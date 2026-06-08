# Isonome Architecture

> High-level system architecture for investors and technical collaborators.

---

## 1. Philosophy

Current robot foundation models are **monolithic**: one network controls all joints. This creates three fundamental problems:

1. **Body bias** — VLAs trained on humanoid data fail on non-humanoid morphologies
2. **Black-box coordination** — Multi-task behavior emerges implicitly from weights, making it un-debuggable
3. **Sim-to-real gap** — One-shot deployment without calibration yields unpredictable results

Isonome solves these by treating:
- **The VLA as a frozen generalist brain** (replaceable, not fine-tuned)
- **The body as a composable kinematic chain** (automatically partitioned)
- **Coordination as explicit rules** (FSM with events/guards, not learned sync)
- **Simulation as the production calibration layer** (not just testing)

---

## 2. The Four Chambers

Isonome's runtime is organized into four hierarchical layers ("Chambers") inspired by biological nervous system organization:

### Chamber 1: Deliberative (LLM Orchestrator) — ~1 Hz

**Input:** Natural language task + URDF + optional scene description  
**Output:** Task Manifest (YAML)

The LLM decomposes strategic intent into logical agents (e.g., "arm", "gripper", "base") without assigning specific joints. It generates safety constraints, success criteria, and coordination rules.

**Key constraint:** The LLM never assigns physical joints — only logical agent names. Joint binding happens in Chamber 2.

### Chamber 2: Tactical (Morphology Analyzer) — Batch

**Input:** URDF + Task Manifest  
**Output:** Agent Partition + Topology Hash

Parses URDF into a directed kinematic tree, traces root-to-end-effector paths, and clusters joints into candidate chains. Binds logical agents from the manifest to physical chains.

Generates a **32-dimensional topology vector** and SHA256 hash for cache indexing.

### Chamber 3: Operational (Coordination Engine) — 200 Hz

**Input:** Agent Partition + Manifest coordination block  
**Output:** Merged whole-robot action vector

Converts manifest coordination rules into a deterministic finite state machine (FSM). At runtime:
- Evaluates guard conditions against shared world state
- Triggers phase transitions
- Merges partial action vectors from parallel VLA agents

**Merge strategies for shared joints:** Priority, Weighted Average, Nullspace Projection.

### Chamber 4: Reactive (Reflex Layer) — 1 kHz

**Input:** Merged action vector  
**Output:** Safe motor commands

Runs on a dedicated CPU thread with zero GPU dependency:
- Joint limit clamping
- Velocity limit enforcement
- Emergency stance (IMU tilt > 15° or COM outside support polygon)
- Collision reflex (unexpected force spike)
- E-stop relay

All overrides are logged with timestamp, trigger condition, and action taken.

---

## 3. Data Plane: Simulation Software

The simulation layer is where calibration happens. It is **not** a test environment — it is the production pipeline that generates certified policy packages.

### Step 1: Parallel Isolated Calibration

For each agent:
1. Strip URDF to agent-assigned joints only
2. Spawn 256 parallel Isaac Lab environments
3. Apply domain randomization (mass, friction, damping, lighting, camera noise)
4. Optimize affine action transform `a_calibrated = W · a_vla + b` via CMA-ES
5. Require >95% isolated success rate before composition

### Step 2: Composition Validation

Run full-body simulation with all agents, coordinator, and reflex layer active:
- 1000 randomized episodes
- Failure mode attribution: agent, guard, merge conflict, reflex, physics
- Require >99% composition success rate before certification

### Step 3: Auto-Adjustment

If composition fails:
- Analyze failure patterns
- Adjust guard thresholds, merge strategy, reflex gains, or prompt tuning
- Max 5 iterations
- >80% of failures resolve within 3 iterations

### Step 4: Export

Certified Policy Package (.zip) containing:
- Task manifest
- Per-agent policies
- Coordinator config
- Reflex gains
- Sim metrics
- Certification video
- Deployment launcher

---

## 4. Runtime: Edge Execution

### VLA Runtime

- Load single frozen VLA into GPU memory once
- Spawn N inference contexts (one per agent) with separate prompts and masks
- Route sensor data to per-agent observation ring buffers (size 10)
- Maintain lock-free Shared World State dict at 200 Hz
- If inference exceeds tick period: emit previous action + log deadline miss
- Hot-swap single agent policy without restart
- Graceful degradation: crashed agent holds position

### ROS2 Integration

```bash
ros2 launch isonome_runtime policy.launch.py package:=policy_package.zip
```

**Topics:**
- `/isonome/agents/{agent_id}/partial_action` (debug)
- `/isonome/coordinator/full_action` (pre-reflex)
- `/isonome/reflex/safe_action` (final hardware command)
- `/isonome/fsm/phase` (current state)

---

## 5. Topology Vector (32-Dimensional)

The topology vector enables cache lookup and interpolation between similar morphologies.

| Dim   | Feature                                       | Normalization |
| ----- | --------------------------------------------- | ------------- |
| 0-2   | Base type (fixed/diff-drive/holonomic/legged) | One-hot       |
| 3-5   | Max DOF per arm                               | /20           |
| 6-8   | Max DOF per leg                               | /20           |
| 9-11  | End-effector type                             | One-hot       |
| 12-14 | Link length ratios (arm)                      | Log scale     |
| 15-17 | Mass ratios (arm vs torso)                    | /10           |
| 18-20 | Max torque ratios                             | /100          |
| 21-23 | Workspace volume (approx)                     | Log scale     |
| 24-26 | Joint damping mean                            | /1.0          |
| 27-29 | Friction coefficients mean                    | /1.0          |
| 30    | Presence of head/gaze joints                  | Binary        |
| 31    | Presence of force sensors                     | Binary        |

Cache key = `SHA256(topology_hash + task_type + vla_model_version)`

---

## 6. Safety Architecture

```
┌─────────────────────────────────────────┐
│  Emergency Stop (hardware + software)   │
├─────────────────────────────────────────┤
│  Reflex Layer (1 kHz, CPU-only)         │
│  ├── Joint limit clamping               │
│  ├── Velocity limits                    │
│  ├── Emergency stance                   │
│  └── Collision reflex                   │
├─────────────────────────────────────────┤
│  Coordination Engine (200 Hz)           │
│  ├── Deadlock detection (compile time)  │
│  ├── Guard evaluation                   │
│  └── Action merge conflict resolution   │
├─────────────────────────────────────────┤
│  VLA Runtime (50-100 Hz)                │
│  ├── Inference timeout handling         │
│  ├── Graceful degradation               │
│  └── Deadline miss logging              │
└─────────────────────────────────────────┘
```

---

## 7. Performance Targets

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
