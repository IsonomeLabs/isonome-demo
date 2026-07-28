# Isonome Demo

This repository demonstrates the Isonome framework for embodied AI. It shows how a frozen vision-language-action (VLA) model works with a learned body kernel to control a robot.

The system has four layers:

| Layer | Frequency | Function |
|-------|-----------|----------|
| Soma | ~100 Hz | Body interface: perception, kernel correction, actuation |
| JEPA | ~1 Hz | Frozen VLA policy: produces canonical actions from raw state |
| Cortex | ~0.5 Hz | Discrepancy watcher: generates text advice for JEPA |
| Reflex | ~100 Hz | Interpolates, enforces safety, executes motor commands |

## Install

```bash
pip install -e .
```

For visualization support:

```bash
pip install -e ".[viz]"
```

## Run the demos

### 1. Naive mapping demo

Shows the agent with no calibrated kernel. The robot shows systematic drift.

```bash
python examples/hello_sim.py
```

### 2. Calibrated kernel demo

Loads a pre-saved kernel and corrects the systematic bias.

```bash
python examples/hello_kernel.py
```

### 3. Multi-agent coordination demo

Shows how the system decomposes a pick-and-place task into three agents: locomotion, arm, and gripper.

```bash
python examples/hello_multi_agent.py
```

### 4. Plug-and-play calibration demo

Simulates a PnP device on the bus, then applies calibration. Saves a before/after chart.

```bash
pip install -e ".[viz]"
python examples/hello_pnp.py
```

### 5. Web dashboard

Provides a live view of the four-layer pipeline and system state.

```bash
python dashboard/server.py
```

Open http://localhost:8765 in a browser.

## Project structure

```
isonome-demo/
  isonome_demo/         Framework stubs
    core/               Agent orchestrator, config, safety
    layers/             Soma, JEPA, Cortex, Reflex
    bridge/             Sim and hardware bridge interfaces
    utils/              Logging and helpers
  examples/             Runnable demos
  docs/                 Documentation
  dashboard/            Web dashboard
  assets/               URDFs, kernels, scenes
  tests/                Sanity checks
```

## Key concepts

- **Frozen VLA runtime**: load a VLA model once, run multiple inference contexts
- **Learned body kernel**: a small neural network (~10K params) that adapts canonical actions to a specific robot
- **Explicit coordination**: agents use event and guard conditions, not learned synchronization
- **Safety reflex**: a dedicated 1 kHz CPU thread for joint limits, velocity limits, and emergency stop
- **Calibration cache**: SHA256 keyed cache for repeated deployments

## License

MIT
