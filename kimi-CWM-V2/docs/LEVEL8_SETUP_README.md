# LEVEL 8: FEEDBACK LOOP — Setup Guide

## What You're Building

A thermostat-controlled room where **temperature and heater output mutually influence each other** over time. The causal model must learn that:

```
room_temp(t) -> heater_output(t+1)
heater_output(t) -> room_temp(t+1)
```

This is a **cycle when collapsed**, but **acyclic at lag-1**. Standard causal discovery algorithms (PC, NOTEARS) will fail because they assume no cycles. Your model needs **time-lagged causal discovery**.

---

## File Structure

```
your_godot_project/
├── causal_bridge_server.gd          # Base bridge (from earlier)
├── levels/
│   └── level8/
│       ├── env_feedback_loop.tscn   # Main scene
│       ├── ThermalSystem.gd         # Physics + causal state
│       ├── AgentController8.gd    # Player/NPC controller
│       ├── NPCObserver.gd         # Visual observer
│       └── Level8BridgeExtension.gd # Scene-specific bridge
└── python/
    ├── causal_core.py             # Base causal core (from earlier)
    └── level8_causal_extension.py # Time-lagged discovery
```

---

## Step 1: Import Scene into Godot

1. Create folder `res://levels/level8/`
2. Copy `env_feedback_loop.tscn` and all `.gd` files into it
3. Copy `causal_bridge_server.gd` to `res://causal_bridge_server.gd`
4. Open `env_feedback_loop.tscn` in Godot

---

## Step 2: Configure Input Map

Go to **Project → Project Settings → Input Map** and add:

| Action | Key | Purpose |
|--------|-----|---------|
| `ui_accept` | Space or E | Interact with thermostat |
| `ui_page_up` | Q | Increase target temp by 2°C |
| `ui_page_down` | Z | Decrease target temp by 2°C |
| `ui_left` | A | Move left |
| `ui_right` | D | Move right |
| `ui_up` | W | Move forward |
| `ui_down` | S | Move backward |

---

## Step 3: Run the Python Causal Core

### Option A: Use base causal_core.py (simpler, no lagged discovery)
```bash
cd python
pip install torch numpy pandas websockets scikit-learn
python causal_core.py
```

### Option B: Use Level 8 extension (recommended)

Create `python/run_level8.py`:

```python
import asyncio
import sys
sys.path.insert(0, '.')

from causal_core import CausalWorldModel, CWMConfig
from level8_causal_extension import Level8CWM

config = CWMConfig(
    port=8080,
    state_vars=[
        "agent_x", "agent_z",
        "room_temp", "heater_output", "thermostat_target",
        "agent_set_target", "ambient_loss", "energy_used",
        "npc_anxiety"
    ],
    action_vars=["move_x", "move_z", "interact", "set_target_temp"],
    hidden_dim=64,
    batch_size=256,
    buffer_size=100000,
    discovery_interval=500,
    train_interval=10,
    learning_rate=3e-4,
    checkpoint_dir="./checkpoints_level8"
)

cwm = CausalWorldModel(config)
level8_ext = Level8CWM(cwm)

# Monkey-patch to handle lagged transitions
original_handle = cwm._process_message
async def patched_handle(ws, msg):
    try:
        data = json.loads(msg)
        if data.get("type") == "lagged_transition":
            await level8_ext.handle_lagged_transition(data)
        else:
            await original_handle(ws, msg)
    except:
        await original_handle(ws, msg)

cwm._process_message = patched_handle

asyncio.run(cwm.run())
```

Run it:
```bash
python run_level8.py
```

---

## Step 4: Launch Godot Scene

1. Press **F6** (Play Scene) on `env_feedback_loop.tscn`
2. The bridge auto-connects to Python on `ws://localhost:8080`
3. You should see: `[CausalBridge] Python causal core connected`

---

## How to Interact

### As a Human Player
- **WASD**: Move around the room
- **E / Space**: Stand near thermostat button and press to cycle presets (18°, 22°, 25°, 28°, 32°)
- **Q**: Increase target by 2°C
- **Z**: Decrease target by 2°C

### Watch the Model Learn
1. **Start**: The room is at 18°C. Target is 25°C.
2. **Observe**: The heater turns on (glows red). Particles emit. Temperature rises.
3. **Oscillation**: As temp approaches target, heater modulates. You may see overshoot.
4. **Causal Graph**: In the viewer, you should eventually see:
   - `room_temp(t-1) -> heater_output(t)` (negative correlation: high temp -> low heater)
   - `heater_output(t-1) -> room_temp(t)` (positive correlation)
   - `thermostat_target -> heater_output` (the setpoint)

### Human Corrections
When the model struggles with the cycle:
1. Open the viewer
2. Select `room_temp` as parent, `heater_output` as child
3. Set strength to 0.8, click **Inject Edge**
4. The model will lock this lagged relationship

---

## Key Physics Parameters (Tweak in Inspector)

| Parameter | Default | Effect |
|-----------|---------|--------|
| `target_temp` | 25.0 | Thermostat setpoint |
| `heater_power` | 2.5 | How fast heater warms room (°C/sec at 100%) |
| `ambient_loss_rate` | 0.4 | How fast heat leaks out |
| `ambient_temp` | 15.0 | Outside temperature |
| `thermostat_hysteresis` | 0.8 | Deadband around target |
| `noise_amplitude` | 0.15 | Random draft strength |

**To make it harder**: Increase `noise_amplitude` or `ambient_loss_rate`. The model must separate signal from noise.

**To make it easier**: Decrease `heater_power` and `ambient_loss_rate` for slower, more predictable dynamics.

---

## What Success Looks Like

### Early Training (0–500 transitions)
- Graph is mostly random edges
- Predictions are poor
- Ghost temperature readings drift wildly

### Mid Training (500–2000 transitions)
- Discovers `thermostat_target -> heater_output`
- Discovers `heater_output -> room_temp` (lag-1)
- Predictions improve but oscillation phase is wrong

### Mastery (2000+ transitions)
- Full lagged graph discovered:
  - `room_temp(t-1) -> heater_output(t)` weight > 0.7
  - `heater_output(t-1) -> room_temp(t)` weight > 0.8
  - `thermostat_target -> heater_output` weight > 0.9
- Predicts damped oscillation when target changes
- Counterfactual: "If target were 30° at t=0, temp at t=5s would be ~28° (overshoot)"

---

## Debugging Tips

### Model not discovering lagged edges?
- Check that `lagged_transition` messages are being sent (look in Python logs)
- Increase `max_lag` in `TimeLaggedDiscoveryEngine` to 5
- Reduce `discovery_interval` to 300

### Predictions too noisy?
- Decrease `noise_amplitude` in ThermalSystem
- Increase `batch_size` in CWMConfig to 512
- Add temperature smoothing: `room_temp = lerp(room_temp, target, 0.1)` in physics

### Heater never turns off?
- Check `thermostat_hysteresis` — if too small, the heater chatters
- Check that `room_temp` is being captured correctly in `_capture_state()`

---

## Extending to Level 10 (Self-Reference)

The `NPCObserver.gd` is already set up for this. To activate the "truth breaker":

1. In `NPCObserver._process()`, change:
```gdscript
var target_anxiety = model_confidence * 0.3  # Level 8: benign
```
to:
```gdscript
var target_anxiety = model_confidence * 1.5  # Level 10: panics!
```

2. Add door-jamming logic in `_wander()` when `anxiety > 0.8`

3. In Python, the model must learn to call `withhold_prediction` action when confidence gets too high

---

## Expected Timeline

| Phase | Transitions | What Happens |
|-------|-------------|--------------|
| Warmup | 0–500 | Random exploration, no usable graph |
| Discovery | 500–1500 | Lagged edges appear, predictions rough |
| Refinement | 1500–3000 | Oscillation dynamics learned, predictions smooth |
| Mastery | 3000+ | Accurate counterfactuals, efficient control |

Real-time: ~30–45 minutes at 10Hz tick rate.

---

## Next: Level 9 (Causal Transfer)

Once Level 8 is mastered, duplicate this scene, change all variable names and visuals (factory theme, forest theme, space theme), but keep the same underlying thermal physics. The model should transfer its learned lagged graph structure across domains without retraining.
