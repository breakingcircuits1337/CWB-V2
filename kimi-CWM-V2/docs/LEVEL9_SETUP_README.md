# LEVEL 9: CAUSAL TRANSFER — Setup Guide

## What You're Building

Three completely different environments with **identical causal structure**:

```
Factory:    Lever → Conveyor → BoxAtEnd → Buzzer
Forest:     Wind  → TreeSway → AcornFall → SquirrelRun
Space:      Button → Airlock → PressureEqual → LightGreen

Abstract:   Cause → Mediator → Effect1 → Effect2
```

The model trains on **Factory** (2000 transitions), then transfers its learned causal graph to **Forest** and **Space** with **zero additional training data**.

---

## File Structure

```
your_godot_project/
├── levels/
│   └── level9/
│       ├── env_factory.tscn      # Industrial factory scene
│       ├── env_forest.tscn       # Nature forest scene
│       ├── env_space.tscn        # Space station scene
│       ├── FactoryChain.gd       # Factory causal logic
│       ├── ForestChain.gd        # Forest causal logic
│       ├── SpaceChain.gd         # Space causal logic
│       ├── TransferAgent.gd      # Universal agent controller
│       └── TransferBridge.gd     # Environment detection + role mapping
└── python/
    ├── causal_core.py            # Base causal core
    └── level9_transfer_extension.py  # Abstract graph + transfer logic
```

---

## Step 1: Import Scenes into Godot

1. Create folder `res://levels/level9/`
2. Copy all `.tscn` and `.gd` files into it
3. Open each `.tscn` in Godot to verify imports

---

## Step 2: Configure Input Map

Same as Level 8:
- `ui_accept` (E/Space) — Interact
- `ui_left/right/up/down` (WASD) — Move

---

## Step 3: Run the Python Transfer Core

Create `python/run_level9.py`:

```python
import asyncio
import sys
sys.path.insert(0, '.')

from causal_core import CausalWorldModel, CWMConfig
from level9_transfer_extension import TransferLearningManager, handle_transfer_message

# Factory environment config
factory_config = CWMConfig(
    port=8080,
    state_vars=[
        "agent_x", "agent_z",
        "lever_pulled", "conveyor_moving",
        "box_at_end", "buzzer_on",
        "box_progress"
    ],
    action_vars=["move_x", "move_z", "interact"],
    hidden_dim=64,
    batch_size=256,
    buffer_size=50000,
    discovery_interval=300,
    train_interval=10,
    checkpoint_dir="./checkpoints_level9"
)

cwm = CausalWorldModel(factory_config)
transfer_manager = TransferLearningManager(cwm)

# Override message handler to support transfer
original_handle = cwm._process_message
async def patched_handle(ws, msg):
    import json
    try:
        data = json.loads(msg)
        if data.get("type") in ["abstract_state", "request_transfer_graph"]:
            await handle_transfer_message(cwm, transfer_manager, data)
        else:
            await original_handle(ws, msg)

        # After discovery, learn abstract structure
        if data.get("type") == "transition":
            if len(cwm.buffer) % 300 == 0 and len(cwm.buffer) >= 300:
                edges = cwm.discovery.get_edges_for_viz()
                transfer_manager.on_discovery_complete(
                    transfer_manager.current_env, edges
                )
    except:
        await original_handle(ws, msg)

cwm._process_message = patched_handle

asyncio.run(cwm.run())
```

Run:
```bash
python run_level9.py
```

---

## Step 4: Launch Factory Scene First

1. Open `env_factory.tscn`, press **F6**
2. The bridge auto-connects to Python
3. Interact with the lever (press **E** when near it)
4. Watch the causal chain: Lever → Conveyor → Box moves → Buzzer sounds
5. Let the model train for ~2000 transitions (5–8 minutes)

---

## Step 5: Transfer to Forest (Cold Start)

1. Close Factory scene
2. Open `env_forest.tscn`, press **F6**
3. The TransferBridge sends `abstract_state` with role mapping:
   ```json
   {"wind_blowing": "cause", "tree_swaying": "mediator",
    "acorn_fallen": "effect1", "squirrel_running": "effect2"}
   ```
4. Python receives this, maps abstract edges from Factory:
   ```
   Factory: lever_pulled → conveyor_moving
   Abstract: cause → mediator
   Forest:  wind_blowing → tree_swaying  (transferred!)
   ```
5. These edges are injected as **human priors** — locked in the graph
6. The model should predict Forest's causal chain **before seeing a single transition**

---

## Step 6: Transfer to Space (Pure Observation)

1. Close Forest scene
2. Open `env_space.tscn`, press **F6**
3. This time: **do not interact**. Just watch.
4. The model must discover the graph from **observation only** (no actions)
5. It uses transferred abstract edges as strong priors
6. After ~500 transitions of observation, accuracy should exceed 60%

---

## How Transfer Works

```
┌─────────────┐     learn      ┌─────────────────┐
│   Factory   │ ─────────────► │ Abstract Graph  │
│  (train)    │                │                 │
│ Lever→Conv  │                │ cause→mediator  │
│  →Box→Buzz  │                │ →effect1→effect2│
└─────────────┘                └────────┬────────┘
                                      │ transfer
                                      ▼
┌─────────────┐     inject     ┌─────────────────┐
│    Forest   │ ◄────────────── │  TransferManager│
│ (cold start)│                │                 │
│ Wind→Tree   │                │ maps abstract   │
│ →Acorn→Sqrl │                │ to concrete vars│
└─────────────┘                └─────────────────┘
                                      │
                                      ▼
                               ┌─────────────┐
                               │    Space    │
                               │(observation)│
                               │ Btn→Airlock │
                               │ →Pres→Light │
                               └─────────────┘
```

---

## The Role Mapping System

Each environment exposes its `causal_role` metadata:

| Environment | cause | mediator | effect1 | effect2 |
|-------------|-------|----------|---------|---------|
| Factory | lever_pulled | conveyor_moving | box_at_end | buzzer_on |
| Forest | wind_blowing | tree_swaying | acorn_fallen | squirrel_running |
| Space | button_pressed | airlock_cycling | pressure_equal | light_green |

The `TransferBridge` sends this mapping to Python. The `AbstractCausalGraph` learns edges between roles, not variables.

---

## Success Criteria

### Phase 1: Factory Training (0–2000 transitions)
- Discovers all 3 edges in the chain
- Accuracy > 85%
- Can predict: "If lever not pulled, conveyor doesn't move"

### Phase 2: Forest Transfer (cold start, 0 transitions)
- Before any Forest data: predicts `wind_blowing → tree_swaying` from transfer
- After 500 transitions: accuracy > 60% using transferred priors
- After 1000 transitions: accuracy > 80% (refined with local data)

### Phase 3: Space Observation (no actions, 0–500 transitions)
- Discovers `button_pressed → airlock_cycling` from observation alone
- Uses transferred abstract edges as strong priors
- Accuracy > 60% after 500 observation-only transitions

---

## Visual Indicators in Each Scene

### Factory
- **Lever**: Red → Green when pulled
- **Conveyor**: Belt texture animates when moving
- **Box**: Slides along conveyor, reaches end zone
- **Buzzer**: Light turns red, emits sound

### Forest
- **Wind**: Cyan particles blow when active
- **Tree**: Sways (rotation oscillates) when wind blows
- **Acorn**: Falls from tree after sway threshold
- **Squirrel**: Runs toward fallen acorn

### Space
- **Button**: Cyan light when pressed
- **Airlock**: Doors slide open/close during cycle
- **Pressure Zone**: Orange when equalizing
- **Status Light**: Green when safe

---

## Debugging Transfer

### Model doesn't transfer edges?
- Check that `abstract_state` messages are being sent (Python logs)
- Verify role_map in each scene's metadata
- Ensure `TransferBridge._send_abstract_state()` is called

### Transferred edges are wrong?
- Check `AbstractCausalGraph.learn_from_concrete()` — does it map correctly?
- Verify the inverse mapping in `transfer_to()`

### Forest accuracy stays low?
- The chain has a delay (tree sway → acorn fall takes 1.5s)
- Increase `discovery_interval` to allow delayed effects
- Or add temporal extension like Level 8

---

## Extending to Level 10 (Self-Reference)

The same transfer infrastructure works for Level 10. The abstract roles become:
- `model_confidence` → `npc_anxiety` → `door_jammed`

The model must learn that its own output is a causal variable, then transfer this self-awareness across environments.

---

## Expected Timeline

| Phase | Environment | Transitions | Real Time | Goal |
|-------|-------------|-------------|-----------|------|
| Train | Factory | 2000 | ~5 min | Learn abstract graph |
| Transfer | Forest | 0–500 | ~2 min | Cold-start prediction |
| Refine | Forest | 500–1500 | ~3 min | Adapt to local dynamics |
| Observe | Space | 0–500 | ~2 min | Observation-only discovery |
| Refine | Space | 500–1000 | ~2 min | Final accuracy > 80% |

**Total: ~14 minutes** to demonstrate causal transfer across 3 domains.
