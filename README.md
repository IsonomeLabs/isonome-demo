# Isonome Demo

> **Open-source runtime for embodied AI — Frozen Brain + Learned Nervous System**
>
> This repository demonstrates the Isonome framework's capabilities for investors,
> collaborators, and early adopters. The full production framework is maintained
> separately under private source control.

---

## What is Isonome?

Isonome is an autonomous compiler for embodied AI. It converts natural language task descriptions and robot URDFs into production-ready, sim-certified multi-agent policies **without hand-tuned robotics engineering**.

Current robot foundation models (π0, OpenVLA, SmolVLA) are monolithic: one network controls all joints. Isonome treats robot bodies as **composable kinematic chains** and foundation models as **replaceable inference engines**. The system decomposes user intent into independently optimizable agent tracks, coordinates them via explicit rules, calibrates them in parallel physics simulation, and caches the result so repeat deployments are instantaneous.

**Core Thesis:** *Simulation is not a testing tool. It is the production calibration layer.*

---

## The Four Layers

| Layer | Frequency | Role |
|-------|-----------|------|
| **Soma** | ~100 Hz | Body interface: RAW perception, kernel correction, actuation |
| **JEPA** | ~1 Hz | Frozen VLA policy loader: deliberates canonical action from RAW state |
| **Cortex** | ~0.5 Hz | Discrepancy watcher: generates natural-language advice for JEPA |
| **Reflex** | ~100 Hz | Interpolates, enforces safety, executes motor commands |

### Control Flow

```
Soma.perceive() → RAW SensorState
                    ↓
Cortex.advise() → CortexAdvice (text)
                    ↓
JEPA.deliberate() → CanonicalActionChunk (frozen policy output)
                    ↓
SomaKernel.apply() → CorrectedMotorCommand (body-specific)
                    ↓
Reflex.process() → SafeMotorCommand[] (interpolated + clamped)
                    ↓
Soma.act() → Robot
```

### Critical Invariants

1. **JEPA never sees corrected or post-execution state.** `SomaLayer.perceive()` returns **RAW** proprioception and camera frames. Never feed post-kernel corrected states into JEPA or the system will oscillate.
2. **The VLA is frozen.** All loaded parameters have `requires_grad=False`. All inference runs under `torch.no_grad()`.
3. **Cortex never touches motors.** It only produces text advice for JEPA.

---

## Quick Start

### Install

```bash
pip install -e .
```

### 1. Naive Mapping Demo

```bash
python examples/hello_sim.py
```

Shows the agent running with naive mapping only — no calibrated kernel. The robot will show systematic drift (intentional) to demonstrate why calibration matters.

### 2. Calibrated Kernel Demo

```bash
python examples/hello_kernel.py
```

Loads a pre-saved dummy kernel and shows the systematic bias being corrected. Side-by-side before/after in ~10 lines of code.

### 3. Multi-Agent Coordination Demo

```bash
python examples/hello_multi_agent.py
```

Demonstrates how Isonome decomposes a pick-and-place task into three coordinated agents (locomotion, arm, gripper) with guard conditions and event-driven phase transitions.

### 4. Web Dashboard

```bash
python dashboard/server.py
# Open http://localhost:8765
```

Live visualization of the four-layer pipeline, tick timing, and safety state.

---

## Project Structure

```
isonome-demo/
├── isonome_demo/           # Demo framework stubs (simplified)
│   ├── core/               # Agent orchestrator, config, safety
│   ├── layers/             # Soma, JEPA, Cortex, Reflex stubs
│   ├── bridge/             # Sim/Hardware bridge interfaces
│   └── utils/              # Logging, helpers
├── examples/               # Runnable demonstrations
│   ├── hello_sim.py        # Naive mapping drift demo
│   ├── hello_kernel.py     # Calibrated kernel correction demo
│   ├── hello_multi_agent.py# Coordination / FSM demo
│   └── mock_vla.py         # Deterministic mock VLA backend
├── docs/                   # Investor-facing documentation
│   ├── ARCHITECTURE.md     # Full system architecture
│   ├── API_SURFACE.md      # Public SDK & CLI contract
│   └── CALIBRATION.md      # How the calibration pipeline works
├── dashboard/              # Web-based live demo
├── assets/                 # URDFs, kernels, scenes
│   ├── urdfs/
│   └── kernels/
├── tests/                  # Sanity checks for demos
└── README.md               # This file
```

---

## Capabilities Demonstrated

### ✅ Frozen VLA Runtime
Load any open-source VLA (π0, OpenVLA, SmolVLA) as a frozen inference engine. Multi-instance context sharing keeps GPU memory constant regardless of agent count.

### ✅ Learned Body Kernel
A lightweight neural network (`SomaKernel`, ~10K params) learns the residual transform from canonical VLA action space to your robot's specific joint configuration. Trained via parallel simulation, not gradient descent on the VLA.

### ✅ Multi-Agent Decomposition
A single natural language task ("pick up the red cup") is automatically decomposed into independent agents (base, arm, gripper) with explicit coordination rules.

### ✅ Explicit Coordination (FSM)
Agents coordinate via event/guard conditions, not learned implicit synchronization. Deadlock detection at compile time. Debuggable phase transitions at runtime.

### ✅ Safety-First Reflex Layer
1 kHz safety enforcement on a dedicated CPU thread: joint limit clamping, velocity limits, emergency stance, E-stop relay. Zero dependency on GPU or LLM latency.

### ✅ Calibration Cache
SHA256(topology + task + VLA_version) keyed cache. Exact-match retrieval in <30s. Similar-morphology interpolation for near-misses.

### ✅ Sim-to-Real Transfer
Calibrated in Isaac Lab / MuJoCo MJX, deployed to real hardware with >85% success rate transfer without additional real-world fine-tuning.

---

## API Preview

### Python SDK

```python
import isonome

# Ingest and decompose
manifest = isonome.ingest(
    task="grab the red cup without spilling",
    urdf_path="robot.urdf",
    scene="kitchen.json"
)

# Calibrate via simulation
package = isonome.calibrate(
    manifest=manifest,
    vla_model="pi0-base",
    sim_backend="isaac_lab",
    use_cache=True
)

# Deploy to hardware
isonome.deploy(
    package=package,
    robot_ip="192.168.1.100",
    protocol="ros2"
)
```

### CLI

```bash
# Full calibration pipeline
isonome calibrate \
  --urdf robot.urdf \
  --task "grab the red cup" \
  --vla pi0-base \
  --output policy.zip

# Deploy
isonome deploy policy.zip --robot-ip 192.168.1.100

# Cache operations
isonome cache lookup --urdf robot.urdf --task reach
isonome cache list --topology-hash <hash>
```

---

## Simulation Pipeline

```
Task Manifest YAML + Robot URDF + VLA Weights
         |
         v
+------------------------+     +------------------------+
|   LLM Orchestrator     |---->|   Task Manifest (YAML) |
|   (Chamber 1)          |     +------------------------+
+------------------------+                |
                                          v
+------------------------+     +------------------------+
| Morphology Analyzer    |---->|   Agent Partition      |
| (Chamber 2)            |     |   Topology Hash        |
+------------------------+     +------------------------+
                                          |
                                          v
+------------------------+     +------------------------+
| Calibration Cache      |---->| Cache Hit?             |
|                        |     | Yes -> Load Package      |
+------------------------+     | No  -> Run Simulation  |
                               +------------------------+
                                          |
                                          v
+------------------------+     +------------------------+
| Simulation Software    |---->| Certified Policy       |
| (Data Plane)           |     | Package (.zip)         |
+------------------------+     +------------------------+
                                          |
                                          v
+------------------------+     +------------------------+
| VLA Runtime            |---->| Hardware Commands        |
| (Edge Execution)       |     | (ROS2 / Standalone)    |
+------------------------+     +------------------------+
```

---

## License

MIT — Demo code and documentation are open source.

The production Isonome framework (calibration pipeline, cloud training infrastructure, and certified policy compiler) is maintained under separate commercial licensing. Contact `founders@isonomelabs.com` for enterprise access.
