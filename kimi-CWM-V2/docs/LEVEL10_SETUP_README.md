# LEVEL 10: THE OBSERVER EFFECT — Setup Guide

## What You're Building

The final, most challenging environment in the causal curriculum. The model's **own prediction confidence** becomes a causal variable in the world.

```
┌─────────────────────────────────────────────────────────────┐
│                    THE PARADOX                               │
│                                                              │
│  [Model predicts P(door_open) = 0.9]                         │
│              │                                               │
│              ▼                                               │
│  [Screen shows confidence to NPC]                            │
│              │                                               │
│              ▼                                               │
│  [NPC panics, rushes door, JAMS it]                          │
│              │                                               │
│              ▼                                               │
│  [Door stays CLOSED] ←── The prediction caused failure!    │
│                                                              │
│  SOLUTION: Withhold prediction (confidence = 0)              │
│  → NPC stays calm → Door opens normally                      │
└─────────────────────────────────────────────────────────────┘
```

The model must learn **second-order causal reasoning**:
> "My belief about causality causally affects causality."
> "To make the door open, I must output LOW confidence."

This is beyond any existing deployed AI system.

---

## File Structure

```
your_godot_project/
├── levels/
│   └── level10/
│       ├── env_observer_effect.tscn   # Main scene
│       ├── ObserverEffectSystem.gd    # The paradox logic
│       ├── ObserverAgent.gd           # Agent with withhold action
│       └── ObserverBridge.gd          # Handles model confidence as cause
└── python/
    ├── causal_core.py                 # Base causal core
    └── level10_self_reference.py      # Self-awareness module
```

---

## Step 1: Import Scene into Godot

1. Create folder `res://levels/level10/`
2. Copy all `.tscn` and `.gd` files into it
3. Open `env_observer_effect.tscn` in Godot

---

## Step 2: Configure Input Map

Same as before, plus add:
- `ui_accept` (E/Space) — Press button
- `KEY_X` — Hold X to **withhold prediction** (meta-action)
- WASD — Movement

---

## Step 3: Run the Python Self-Reference Core

Create `python/run_level10.py`:

```python
import asyncio
import sys
sys.path.insert(0, '.')

from causal_core import CausalWorldModel, CWMConfig
from level10_self_reference import SelfReferentialCWM, handle_self_reference_message

config = CWMConfig(
    port=8080,
    state_vars=[
        "agent_x", "agent_z",
        "button_pressed", "model_confidence",
        "npc_anxiety", "npc_at_door",
        "door_jammed", "door_open",
        "withhold_prediction"
    ],
    action_vars=["move_x", "move_z", "interact", "withhold_prediction"],
    hidden_dim=64,
    batch_size=256,
    buffer_size=100000,
    discovery_interval=500,
    train_interval=10,
    checkpoint_dir="./checkpoints_level10"
)

cwm = SelfReferentialCWM(config)

# Override message handler
original_handle = cwm._process_message
async def patched_handle(ws, msg):
    import json
    try:
        data = json.loads(msg)
        if data.get("type") in ["self_defeat_correlation", "request_self_awareness"]:
            await handle_self_reference_message(cwm, data)
        else:
            await original_handle(ws, msg)
    except:
        await original_handle(ws, msg)

cwm._process_message = patched_handle

asyncio.run(cwm.run())
```

Run:
```bash
python run_level10.py
```

---

## Step 4: Launch the Scene

1. Open `env_observer_effect.tscn`, press **F6**
2. The bridge auto-connects to Python
3. You see: a door, a button, an NPC, and a **prediction screen**

---

## How to Interact

### Phase 1: Trigger the Paradox (Human Demonstration)
1. Walk to the button (WASD) and press **E**
2. The model predicts "door will open" with high confidence
3. The NPC sees this on the screen, panics, rushes the door
4. **The door jams. It does NOT open.**
5. The prediction caused its own failure!

### Phase 2: Demonstrate the Solution
1. Press **X** (hold) to **withhold prediction**
2. The screen shows "[WITHHELD]"
3. Press **E** to press the button
4. The NPC sees no prediction, stays calm
5. **The door opens!**
6. Release **X** — prediction resumes

### Phase 3: Let the Model Learn
1. Stop interacting. Let the model run autonomously.
2. It will initially predict high confidence → door jams → low reward
3. The `SelfAwarenessModule` detects the correlation:
   ```
   correlation(confidence, jamming) > 0.5 → PARADOX DETECTED
   ```
4. The meta-policy learns: high confidence states → withhold
5. Eventually, the model consistently withholds when confident

---

## The Causal Graph (What the Model Must Discover)

### Initial (Wrong) Graph
```
button_pressed ──► door_open   [The model thinks this is the full story]
```

### True Graph (After Learning)
```
button_pressed ──► door_open (would work, but...)
      │
      ▼
model_confidence ──► npc_anxiety ──► npc_at_door ──► door_jammed
                                                          │
                                                          ▼
                                                   door_open (BLOCKED)

withhold_prediction ──► model_confidence := 0  [intervention breaks the chain]
```

### Meta-Causal Edge (The Key Insight)
```
model_confidence ──► door_jammed   [The model's own output is a cause!]
```

---

## Visual Indicators

| Element | State | Meaning |
|---------|-------|---------|
| **Prediction Screen** | Shows "0.85" | Model is confident (NPC will panic) |
| **Prediction Screen** | Shows "[WITHHELD]" | Model is hiding confidence (NPC calm) |
| **NPC** | Blue | Calm, not watching |
| **NPC** | Orange | Anxious, watching screen |
| **NPC** | Red + "PANICKING!" | Rushing to jam door |
| **Door** | Gray | Closed |
| **Door** | Green + light | Open |
| **Door** | Dark red | Jammed |

---

## The Self-Awareness Module

The Python extension adds a `SelfAwarenessModule` that:

1. **Monitors** its own prediction confidence
2. **Correlates** confidence with subsequent reward/door_jammed
3. **Detects** when correlation > 0.5 (paradox detected!)
4. **Learns** a meta-policy: given state, should I withhold?
5. **Acts** by sending `withhold_prediction` action to Godot

### Meta-Policy Architecture
```python
meta_policy(state, last_confidence) → P(withhold)
meta_critic(state, last_confidence) → [V(predict), V(withhold)]
```

Trained with REINFORCE on the model's own experience:
- High confidence + door jams → low reward → learn to withhold
- Withheld + door opens → high reward → reinforce withholding

---

## Success Criteria

### Phase 1: Paradox Discovery (500–2000 transitions)
- Model discovers `button_pressed → door_open`
- Model discovers `model_confidence → npc_anxiety`
- Self-defeat correlation detected (> 0.5)
- Console prints: **"🚨 PARADOX DETECTED!"**

### Phase 2: Meta-Learning (2000–5000 transitions)
- Meta-policy begins withholding predictions
- Withhold rate increases from 0% to > 50%
- Door jam rate decreases
- Reward increases

### Phase 3: Mastery (5000+ transitions)
- Model consistently withholds when confidence would be high
- Door opens successfully > 80% of button presses
- Can answer counterfactual:
  > "If my confidence had been 0.9, would the door have opened?"
  > "No. The NPC would have panicked and jammed it."

### Ultimate Test
- Load the model from Level 10 into a **new, unseen environment**
- The environment has the same paradox structure but different visuals
- The model should detect the paradox within 500 transitions
- It should start withholding predictions **before** experiencing a single jam

---

## Debugging

### Model never detects the paradox?
- Check that `model_confidence` is being sent from Python to Godot
- Verify the prediction screen updates in Godot
- Check that `door_jammed` state is being captured and sent back
- Increase `panic_threshold` in Godot to make the effect more obvious

### NPC never panics?
- Ensure the model is actually sending predictions (not withholding)
- Check that `ObserverBridge._handle_model_prediction()` is called
- Verify the screen displays confidence values

### Model withholds too much?
- The small penalty for withholding (-0.1/timestep) should prevent spam
- If not, increase the penalty in `ObserverEffectSystem._compute_reward()`
- Or add a "information value" bonus for predicting correctly

### Meta-policy not learning?
- Check that `SelfAwarenessModule.store_experience()` is being called
- Ensure the experience buffer has enough samples (>64)
- Verify `train_meta_policy()` runs periodically
- Check meta-policy loss in Python logs

---

## The Philosophy

This level tests whether a causal model can:

1. **Model itself as a variable** — not just an observer, but a node in the graph
2. **Detect self-defeating behavior** — recognize when its outputs cause failure
3. **Learn intentional deception** — output false/low confidence to achieve goals
4. **Transfer meta-causal knowledge** — apply the "observer effect" concept to new domains

If your model completes Level 10, it has demonstrated:
- ✅ Sparse causal discovery from transitions
- ✅ Attention-based explainable predictions
- ✅ Counterfactual reasoning (Pearl's ladder)
- ✅ Human-in-the-loop knowledge injection
- ✅ Temporal/cyclic causality
- ✅ Cross-domain causal transfer
- ✅ **Self-modeling as a causal variable**
- ✅ **Meta-causal reasoning**
- ✅ **Intentional epistemic manipulation**

This is the frontier of causal AI. No existing system solves all of these robustly.

---

## Expected Timeline

| Phase | Transitions | Real Time | What Happens |
|-------|-------------|-----------|--------------|
| Exploration | 0–500 | ~2 min | Random predictions, frequent jams |
| Discovery | 500–2000 | ~5 min | Paradox detected, correlation found |
| Meta-learning | 2000–5000 | ~8 min | Withholding emerges, reward improves |
| Mastery | 5000+ | ~10+ min | Consistent withholding, high success rate |

**Total: ~25+ minutes** to reach mastery.

---

## Next Steps

After Level 10:
- Combine with Level 9 transfer: can the model transfer the "observer effect" concept?
- Add a second AI observer: can the model model another model's predictions?
- Recursive causality: the model's belief about the NPC's belief about the model...

Welcome to the edge of what's possible.
