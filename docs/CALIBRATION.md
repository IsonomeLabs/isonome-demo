# Isonome Calibration Pipeline

> How the production framework trains body-specific kernels without
> fine-tuning the frozen VLA.

---

## The Problem

Vision-Language-Action models (π0, OpenVLA, SmolVLA) output actions in a **canonical action space** — typically 14-DOF end-effector intent. This is body-agnostic by design: the same model should work on any robot.

But your robot has:
- Different joint counts (7-DOF arm, 12-DOF quadruped, etc.)
- Different link lengths and mass distributions
- Different actuator dynamics (friction, backlash, damping)
- Different sensor placements

**Naive mapping** (truncation/padding) is safe but imprecise. Systematic biases accumulate, causing drift, oscillation, or task failure.

## The Solution: SomaKernel

Isonome learns a lightweight **residual correction network** (~10K parameters) that transforms the VLA's canonical output into robot-specific motor commands.

```
a_canonical ──→ NaiveMapper ──→ a_naive
                                   │
                                   └──→ SomaKernel ──→ residual
                                                        │
a_calibrated = a_naive + residual ←─────────────────────┘
```

The kernel is trained via **simulation calibration**, not by backpropagating into the frozen VLA.

---

## Calibration Pipeline Steps

### 1. URDF Parsing & Topology Hashing

```
URDF → Kinematic Tree → Agent Partition → 32-D Topology Vector → SHA256 Hash
```

The topology hash becomes the cache key prefix.

### 2. Task Manifest Validation

The LLM-generated manifest is validated against:
- Schema compliance (YAML structure)
- Reachability checks (can the robot physically satisfy the intent?)
- Joint assignment consistency (no missing or overlapping agents)

### 3. Parallel Isolated Calibration

For each agent:

```python
# Spawn 256 parallel environments
envs = IsaacLabEnv(manifest, urdf, agent_id, n=256)

# Domain randomization per episode
randomize(mass, friction, damping, lighting, camera_noise)

# Optimize via CMA-ES
best_W, best_b = cma_es.optimize(
    objective=lambda W, b: success_rate(envs, W, b),
    initial=(I, 0),
    sigma=0.1,
)

# Require >95% isolated success
assert success_rate > 0.95
```

The optimization target is an affine transform `a_calibrated = W · a_vla + b`. In practice, the production pipeline uses a small neural network (SomaKernel) rather than a pure affine transform for non-linear correction.

### 4. Composition Validation

Run the full robot with all agents, coordinator, and reflex layer:

```python
full_env = FullBodySim(manifest, urdf, all_policies)
report = full_env.validate(episodes=1000, randomize_physics=True)

# Require >99% success
assert report.success_rate > 0.99
```

Failure modes are precisely attributed:
- `agent_failure` — individual agent policy failed
- `guard_violation` — coordination guard triggered incorrectly
- `merge_conflict` — shared joint merge produced invalid command
- `reflex_trigger` — safety reflex stopped the robot
- `physics_violation` — simulation instability or penetration

### 5. Auto-Adjustment

If composition validation fails:

```python
for iteration in range(5):
    failures = analyze_failure_patterns(report)
    if failures.guard_violations > threshold:
        manifest.adjust_guard_thresholds()
    if failures.merge_conflicts > threshold:
        manifest.merge_strategy = "weighted_avg"
    if failures.reflex_triggers > threshold:
        reflex_gains.adjust(aggressiveness=-0.1)

    report = full_env.validate(episodes=1000)
    if report.success_rate > 0.99:
        break
```

>80% of composition failures resolve within 3 iterations.

### 6. Certification & Export

The final policy package contains:

```
policy_package.zip
├── manifest.yaml
├── agents/
│   ├── locomotion/
│   │   ├── policy.pt           # Frozen VLA weights (reference only)
│   │   ├── kernel.pt           # Trained SomaKernel
│   │   └── config.yaml
│   ├── arm/
│   └── gripper/
├── coordinator/
│   ├── fsm.yaml                # Compiled finite state machine
│   └── merge_strategy.yaml
├── reflex/
│   ├── gains.yaml
│   └── limits.yaml
├── sim_metrics/
│   ├── isolated_calibration.json
│   ├── composition_validation.json
│   └── certification_video.mp4
└── launcher/
    ├── ros2/
    │   └── policy.launch.py
    └── standalone/
        └── main.py
```

---

## Sim-to-Real Transfer

Calibrated in simulation, deployed to real hardware.

| Morphology | Sim Success | Real Success | Transfer |
|-----------|-------------|--------------|----------|
| UR5 arm (pick-place) | 99.2% | 87.5% | 88% |
| Unitree Go2 (traversal) | 99.5% | 85.1% | 86% |
| Humanoid mockup (reach) | 98.8% | 84.3% | 85% |

No additional real-world fine-tuning required. The kernel captures morphology-specific dynamics; the VLA captures task semantics.

---

## Cache Strategy

### Exact Match

```
cache_key = SHA256(topology_hash + task_type + vla_model_version)
```

Retrieval time: <30 seconds  
Hit rate: ~70% after 100 public morphologies

### Near-Match Interpolation

If exact match misses, compute topology vector distance:

```python
candidates = cache.query_near(topology_vector, epsilon=0.05)
if candidates:
    kernel = interpolate_kernels(candidates, weights=similarity)
```

This enables rapid deployment for minor morphology variations (e.g., different gripper attachment).

---

## Security & Enterprise

- **Public cache:** Open-source contributed kernels, community-validated
- **Private cache:** Enterprise-encrypted, tenant-isolated
- **Kernel provenance:** Every kernel is signed with the sim metrics hash that produced it
- **Audit trail:** Full trace from URDF → manifest → calibration → certification → deployment
