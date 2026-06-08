# Isonome Public API Surface

> This document defines the public contract for the Isonome framework.
> The production implementation lives in private source control; this is the
> interface that investors, partners, and early adopters should target.

---

## Python SDK

### `isonome.ingest()`

```python
manifest = isonome.ingest(
    task: str,                    # Natural language task description
    urdf_path: str | Path,       # Robot URDF file
    scene: str | Path | None,    # Optional scene description JSON
    constraints: list[str] | None,
) -> TaskManifest
```

Decomposes a natural language task into a structured manifest with logical agents, coordination rules, and safety constraints.

### `isonome.calibrate()`

```python
package = isonome.calibrate(
    manifest: TaskManifest,
    vla_model: str,              # "pi0-base", "openvla-7b", "smolvla"
    sim_backend: str,            # "isaac_lab", "mujoco_mjx"
    use_cache: bool = True,
    gpu_ids: list[int] | None,
    max_hours: float = 4.0,
) -> PolicyPackage
```

Runs the full calibration pipeline: parallel isolated calibration, composition validation, auto-adjustment, and certification export.

### `isonome.deploy()`

```python
isonome.deploy(
    package: PolicyPackage,
    robot_ip: str,
    protocol: str,               # "ros2", "standalone", "ethercat"
    dry_run: bool = False,
)
```

Deploys a certified policy package to target hardware.

### Runtime API

```python
from isonome.runtime import RobotRuntime

runtime = RobotRuntime.from_package("policy_package.zip")
runtime.start()
runtime.wait_for_phase("complete")
runtime.stop()
```

---

## CLI

### Calibration

```bash
isonome calibrate \
  --urdf robot.urdf \
  --task "grab the red cup" \
  --vla pi0-base \
  --sim-backend isaac_lab \
  --output policy.zip \
  --gpus 0,1,2,3
```

### Deployment

```bash
isonome deploy policy.zip \
  --robot-ip 192.168.1.100 \
  --protocol ros2
```

### Cache Operations

```bash
# Look up cached policy for a morphology + task
isonome cache lookup \
  --urdf robot.urdf \
  --task reach \
  --vla pi0-base

# List cached policies by topology hash
isonome cache list \
  --topology-hash <hash>

# Export cache metrics
isonome cache stats
```

### Runtime

```bash
# Start runtime with a policy package
isonome runtime start policy.zip

# Monitor runtime status
isonome runtime status

# Trigger graceful shutdown
isonome runtime stop
```

### Project Scaffolding

```bash
# Create a new robot project
isonome init my_robot

# Validate project config
isonome validate
```

---

## Configuration Schema

### `config.yaml`

```yaml
jepa:
  backend: openvla              # pi0 | openvla | smolvla
  model_id: openvla/openvla-7b  # HuggingFace model ID
  frequency_hz: 1.0
  device: cuda:0

soma:
  urdf_path: urdf/robot.urdf
  kernel_path: kernels/{robot_hash}.pt  # optional
  canonical_dim: 14

cortex:
  frequency_hz: 0.5
  discrepancy_buffer_size: 10

reflex:
  control_freq_hz: 100.0
  policy_freq_hz: 1.0
  frequency_hz: 100.0
  joint_limit_margin: 0.05
  max_velocity: 2.0

safety:
  permit_boot_adaptation: false
  error_window_s: 300.0
  error_repeat_threshold: 3
  emergency_imu_pitch_deg: 15.0

sim:
  engine: pybullet
  timestep: 0.004167
  gravity: [0.0, 0.0, -9.81]
  gui: false
```

### `isonome.toml` (Project Manifest)

```toml
[tool.isonome]
agent_name = "my_robot"
version = "0.1.0"
cache_namespace = "private"      # public | private
```

---

## Data Models

### `TaskManifest`

```python
class TaskManifest(BaseModel):
    task_id: str
    robot_id: str
    intent: str
    priority: str
    constraints: list[str]
    agents: list[AgentSpec]
    coordination: CoordinationSpec
    calibration: CalibrationSpec
```

### `AgentSpec`

```python
class AgentSpec(BaseModel):
    id: str
    vla_model: str
    joints: list[str]          # Bound at runtime by MorphologyAnalyzer
    prompt: str
    sensors: list[str]
    rate: int
    depends_on: list[str] | None
```

### `CoordinationSpec`

```python
class CoordinationSpec(BaseModel):
    guards: list[Guard]
    events: list[Event]
    merge_strategy: MergeStrategy
```

### `PolicyPackage`

```python
class PolicyPackage(BaseModel):
    manifest: TaskManifest
    agent_policies: dict[str, AgentPolicy]
    coordinator_config: CoordinatorConfig
    reflex_gains: ReflexConfig
    sim_metrics: SimMetrics
    certification_video: bytes
    launcher: DeploymentLauncher
```

---

## ROS2 Topic Interface

When running with `--protocol ros2`, the runtime publishes to:

| Topic | Type | Direction | Description |
|-------|------|-----------|-------------|
| `/isonome/agents/{id}/partial_action` | `geometry_msgs/Twist[]` | Pub | Per-agent action before merge |
| `/isonome/coordinator/full_action` | `sensor_msgs/JointState` | Pub | Merged action before reflex |
| `/isonome/reflex/safe_action` | `sensor_msgs/JointState` | Pub | Final hardware command |
| `/isonome/fsm/phase` | `std_msgs/String` | Pub | Current FSM phase |
| `/isonome/safety/estop` | `std_msgs/Bool` | Sub | External emergency stop |
| `/isonome/cmd/override` | `sensor_msgs/JointState` | Sub | Manual joint override |

---

## Extension Points

The framework supports custom layers via inheritance:

```python
from isonome.core.layers.reflex import ReflexLayer

class MyReflex(ReflexLayer):
    def process(self, corrected):
        # Custom safety logic
        return super().process(corrected)
```

Register in `config.yaml`:

```yaml
layers:
  reflex: my_project.layers.MyReflex
```

---

## Version Compatibility

| SDK Version | VLA Backends | Sim Backends | Python |
|-------------|--------------|--------------|--------|
| 0.2.x | pi0, OpenVLA, SmolVLA | PyBullet, Isaac Lab, MuJoCo MJX | ≥3.11 |
| 0.3.x (planned) | +GR00T | +NVIDIA Isaac Sim | ≥3.12 |
