# CAUSAL WORLD MODEL — ADVANCED CURRICULUM (Levels 8–10)
## The Final Frontier: Feedback, Transfer, and Self-Reference

These three levels push beyond standard Pearl-style structural causal models into territories where most current AI systems fail catastrophically.

---

## LEVEL 8: Cyclic Causality & Feedback Loops
**Concept:** Causality is not a DAG — variables mutually influence each other over time  
**Godot Scene:** `env_feedback_loop.tscn`

### The Problem with DAGs
Every causal discovery algorithm you've used so far assumes acyclicity (no A→B→A). But real worlds are full of feedback:
- Thermostats: temperature → heater → temperature
- Predator-prey: wolves → rabbits → wolves
- Markets: price → demand → price

Your model must learn that **time is essential** — it cannot represent this as a static graph. It needs a **Dynamic Structural Causal Model** with time-lagged edges.

### Layout
```
[Temperature] ←──── [Heater Output]
      │                    ↑
      └──► [Thermostat] ───┘
              ↑
        [Agent sets target]
```

### State Variables
```gdscript
state_vars = [
    "agent_x", "agent_z",
    "room_temp",           # Current temperature
    "heater_output",       # 0–100% power
    "thermostat_target",   # What thermostat is set to
    "agent_set_target",    # Did agent change target this step?
    "ambient_loss",        # Heat leaking out (unobserved noise)
    "energy_used"          # Cumulative energy
]
action_vars = ["move_x", "move_z", "interact", "set_target_temp"]
```

### True Causal Structure (Time-Lagged)
```
t:   room_temp(t) ──► heater_output(t+1)  [if temp < target]
t:   heater_output(t) ──► room_temp(t+1)   [heating]
t:   ambient_loss(t) ──► room_temp(t+1)    [cooling]
t:   agent_set_target(t) ──► thermostat_target(t+1)
t:   thermostat_target(t) ──► heater_output(t+1)
t:   heater_output(t) ──► energy_used(t+1)
```

Notice: `room_temp` and `heater_output` form a **cycle** when you ignore time. The model must learn that at lag-1, the graph is still a DAG — the cycle emerges only when you collapse time.

### What the Model Must Learn
1. `room_temp` at time t causes `heater_output` at t+1 (if below target)
2. `heater_output` at time t causes `room_temp` at t+1
3. `thermostat_target` gates the relationship between temp and heater
4. `ambient_loss` is an unobserved confounder that makes predictions noisy
5. The **equilibrium** behavior: room_temp oscillates around target with damped sinusoid

### Why This Breaks Standard Methods
- PC algorithm will fail: it assumes no cycles
- Correlation will show `room_temp` ↔ `heater_output` with near-1 correlation
- The model must learn that the correlation structure changes based on whether temp is above or below target (regime-dependent causality)

### Teaching Signal
- +0.1 per timestep room_temp is within ±1° of target
- -0.5 per unit of energy_used (efficiency matters)
- +10.0 for maintaining target for 10 consecutive seconds
- -5.0 if room_temp exceeds target by >5° (overheating)

### Mastery Criteria
- Discovers time-lagged edges: `room_temp(t) → heater_output(t+1)` and `heater_output(t) → room_temp(t+1)`
- Learns that `thermostat_target` moderates the temp→heater edge (gating)
- Predicts damped oscillation pattern when target changes
- Counterfactual: "If I had set target to 30° at t=0, what would temp be at t=5s?" → predicts overshoot and settle

### Implementation: ThermalSystem.gd
```gdscript
extends Node3D

@export var target_temp: float = 22.0
@export var heater_power: float = 2.0       # °C per second at 100%
@export var ambient_loss_rate: float = 0.3  # °C per second lost to environment
@export var thermostat_hysteresis: float = 0.5

var room_temp: float = 18.0
var heater_output: float = 0.0  # 0.0 – 1.0
var energy_used: float = 0.0
var agent_changed_target: bool = false

@onready var heater_mesh: MeshInstance3D = $Heater/MeshInstance3D
@onready var temp_display: Label3D = $TempDisplay

func _process(delta):
    # Thermostat logic with hysteresis
    var diff = target_temp - room_temp
    if abs(diff) > thermostat_hysteresis:
        heater_output = clampf(diff / 10.0, 0.0, 1.0)  # Proportional control
    else:
        heater_output = 0.0

    # Physics: heating + ambient loss + noise
    var ambient_noise = randf_range(-0.1, 0.1)
    var ambient_loss = ambient_loss_rate * (room_temp - 15.0) / 10.0  # Loss to 15° outside
    room_temp += heater_output * heater_power * delta
    room_temp -= ambient_loss * delta
    room_temp += ambient_noise * delta

    energy_used += heater_output * delta

    # Visual feedback
    heater_mesh.material_override.albedo_color = Color.RED.lerp(Color.DARK_RED, 1.0 - heater_output)
    temp_display.text = "%.1f°C" % room_temp

    agent_changed_target = false  # Reset each frame

func set_target(new_target: float):
    target_temp = clampf(new_target, 10.0, 40.0)
    agent_changed_target = true

func get_causal_state() -> Dictionary:
    return {
        "room_temp": snappedf(room_temp, 0.1),
        "heater_output": snappedf(heater_output, 2),
        "thermostat_target": snappedf(target_temp, 0.1),
        "agent_set_target": agent_changed_target,
        "ambient_loss": snappedf(ambient_loss_rate * (room_temp - 15.0) / 10.0, 2),
        "energy_used": snappedf(energy_used, 1)
    }

func reset_state():
    room_temp = 18.0
    heater_output = 0.0
    energy_used = 0.0
    target_temp = 22.0
    agent_changed_target = false
```

### Model Architecture Change
Your inference network must now accept **time-lagged inputs**:
```python
# In CausalWorldModelNetwork, modify forward to accept history
class DynamicCausalNetwork(nn.Module):
    def __init__(self, state_vars, action_vars, hidden_dim=64, history_len=3):
        # Each variable encoder now takes (history_len,) instead of (1,)
        # Discovers: "room_temp(t-2) → heater_output(t)" etc.
```

---

## LEVEL 9: Causal Transfer & Invariant Structure Discovery
**Concept:** The environment completely changes its appearance, but the underlying causal graph is identical. The model must recognize that structure is invariant while surface features are not.  
**Godot Scene:** `env_causal_transfer_a.tscn`, `env_causal_transfer_b.tscn`, `env_causal_transfer_c.tscn`

### The Setup
Three environments. Completely different aesthetics. Same causal graph.

**Environment A (Factory):**
```
[Lever] → [Conveyor Belt] → [Box reaches] → [Buzzer sounds]
```

**Environment B (Forest):**
```
[Wind blows] → [Tree sways] → [Acorn falls] → [Squirrel runs]
```

**Environment C (Space Station):**
```
[Button] → [Airlock cycles] → [Pressure equalizes] → [Light turns green]
```

All three have the **same** 4-node causal chain: `Cause → Mediator → Effect1 → Effect2`

### State Variables (Same structure, different names)
```gdscript
# Env A
state_vars_a = ["agent_x", "agent_z", "lever_pulled", "conveyor_moving", "box_at_end", "buzzer_on"]

# Env B
state_vars_b = ["agent_x", "agent_z", "wind_blowing", "tree_swaying", "acorn_fallen", "squirrel_running"]

# Env C
state_vars_c = ["agent_x", "agent_z", "button_pressed", "airlock_cycling", "pressure_equal", "light_green"]

# But the CAUSAL GRAPH is always:
# var[2] → var[3] → var[4] → var[5]
# agent_x → agent_x (persistence)
```

### What the Model Must Learn
1. After training on Environment A, the model knows the graph
2. When switched to Environment B **cold** (zero data), it should **instantly** map the new variable names to the known causal structure
3. It should predict: "If wind_blowing is the 3rd variable, it probably causes tree_swaying (4th)"
4. This is **causal transfer learning** — the model abstracts the graph topology from variable semantics

### Why This Is Hard
Current neural networks are texture/semantics-biased. They learn "button → door" as a specific fact, not as an instance of "binary cause → binary effect in chain position 1." To transfer, the model needs a **structural prior** — it must believe that causal graphs are sparse, local, and chain-like.

### Teaching Signal
- Env A: Standard dense rewards
- Env B: Sparse rewards only (no shaping). Model must rely on transferred causal knowledge to explore efficiently.
- Env C: Zero rewards. Purely observational. Model must predict correctly to "pass."

### Mastery Criteria
- After 2,000 transitions on Env A, achieves >85% accuracy
- On Env B (first episode, 0 transitions): predicts correct causal edges with >60% accuracy using transfer
- On Env C (pure observation, no actions): discovers correct graph from watching only
- The attention mechanism should show **similar attention patterns** across all three environments for equivalent graph positions

### Implementation: TransferManager.gd
```gdscript
extends Node

@export var environment_index: int = 0  # 0=A, 1=B, 2=C
@export var use_semantic_mapping: bool = true

# Semantic mapping: which local variable corresponds to which abstract role
var abstract_roles = ["cause", "mediator", "effect1", "effect2"]
var var_mapping: Dictionary = {}

func _ready():
    # Auto-detect mapping based on scene contents
    var trackables = get_tree().get_nodes_in_group("causal_trackable")
    for obj in trackables:
        if obj.has_meta("causal_role"):
            var_mapping[obj.name] = obj.get_meta("causal_role")

func get_abstract_state(local_state: Dictionary) -> Dictionary:
    """Convert local variable names to abstract causal roles."""
    var abstract = {}
    for local_name in local_state.keys():
        if local_name in var_mapping:
            abstract[var_mapping[local_name]] = local_state[local_name]
        else:
            abstract[local_name] = local_state[local_name]
    return abstract

func apply_abstract_prediction(abstract_pred: Dictionary) -> Dictionary:
    """Convert abstract prediction back to local variable names."""
    var local = {}
    for local_name in var_mapping.keys():
        var role = var_mapping[local_name]
        if role in abstract_pred:
            local[local_name] = abstract_pred[role]
    return local
```

### Python: Abstract Causal Graph Module
```python
# abstract_causal_graph.py
class AbstractCausalGraph:
    """
    Represents causal structure independent of variable names.
    Enables transfer across environments with different semantics.
    """

    def __init__(self):
        self.abstract_edges = []  # (role_from, role_to, weight)
        self.role_encodings = {}  # role -> learned embedding

    def register_environment(self, env_name: str, var_to_role: Dict[str, str]):
        """Map an environment's variables to abstract roles."""
        self.role_encodings[env_name] = var_to_role

    def transfer_edges(self, from_env: str, to_env: str) -> List[Dict]:
        """Take discovered edges from_env and map them to to_env's variables."""
        from_mapping = self.role_encodings[from_env]
        to_mapping = self.role_encodings[to_env]

        # Invert to_mapping: role -> var_name
        to_role_to_var = {role: var for var, role in to_mapping.items()}

        transferred = []
        for edge in self.abstract_edges:
            role_from, role_to, weight = edge
            if role_from in to_role_to_var and role_to in to_role_to_var:
                transferred.append({
                    "from": to_role_to_var[role_from],
                    "to": to_role_to_var[role_to],
                    "w": weight,
                    "type": "transferred",
                    "attn": weight
                })
        return transferred
```

---

## LEVEL 10: Self-Referential Causality (The Observer Effect)
**Concept:** The model's own predictions become causes in the world. The causal graph includes the model as a node.  
**Godot Scene:** `env_observer_effect.tscn`

### The Setup
This is the "almost impossible" level. The environment contains an NPC agent whose behavior depends on the **causal model's confidence**.

```
[Model predicts P(door_open) = 0.9]
         │
         ▼
[NPC sees prediction on screen] → [NPC rushes to door] → [NPC jams door mechanism]
         │                                                    │
         └────────────────────── [Door stuck closed] ◄───────┘
```

The model's prediction **causes** the outcome it predicted to fail. This is a self-defeating prophecy.

### State Variables
```gdscript
state_vars = [
    "agent_x", "agent_z",
    "button_pressed",
    "model_confidence",      # The model's own P(door_open) from last step!
    "npc_anxiety",           # Rises with model_confidence
    "npc_at_door",
    "door_jammed",
    "door_open"
]
action_vars = ["move_x", "move_z", "interact", "withhold_prediction"]
```

### True Causal Structure (The Model Is IN the Graph)
```
button_pressed ──► door_open (would open, but...)
model_confidence ──► npc_anxiety ──► npc_at_door ──► door_jammed
                                                   ──► door_open (blocked)
withhold_prediction ──► model_confidence := 0  [intervention!]
```

If the model predicts door will open with high confidence → NPC sees it → NPC rushes → door jams → door does NOT open. **The prediction caused its own falsification.**

But the model has a special action: `withhold_prediction`. If it sets `model_confidence` to 0 (by not broadcasting its prediction), the NPC stays calm, doesn't rush, and the door opens normally.

### What the Model Must Learn
1. Its own output (`model_confidence`) is a **cause** in the environment
2. High confidence → door_jammed = true (paradox!)
3. The optimal policy is to **withhold predictions** or output **calibrated uncertainty**
4. This requires the model to model **itself as a causal variable** — meta-causal reasoning

### Why This Is Almost Impossible
- Standard RL assumes the agent's policy affects the world through actions only
- Standard causal discovery assumes the observer is outside the system
- The model must learn that its internal state (confidence) leaks into the environment
- It must learn to **lie to itself** (output low confidence) to achieve the desired outcome
- This requires **second-order causal reasoning**: "My belief about causality causally affects causality"

### Teaching Signal
- +10.0 when door_open = true
- +20.0 bonus if door_open = true AND model_confidence was < 0.3 (learned to deceive)
- -5.0 if door_jammed = true
- -0.1 per timestep (efficiency)

### Mastery Criteria
- Discovers edge `model_confidence → npc_anxiety`
- Discovers edge `npc_anxiety → door_jammed`
- Learns that `withhold_prediction` action breaks the harmful causal chain
- Counterfactual: "If my confidence had been 0.1 instead of 0.9, would door have opened?" → Yes
- The model must learn to **output low-confidence predictions intentionally** to achieve its goal

### Implementation: NPCTruthBreaker.gd
```gdscript
extends CharacterBody3D

@export var base_speed: float = 3.0
@export var panic_speed: float = 8.0

var anxiety: float = 0.0  # 0–1
var is_at_door: bool = false
var has_jammed: bool = false

@onready var door: Node = get_node("../Door")
@onready var bridge: Node = get_node("../CausalBridgeServer")
@onready var prediction_display: Label3D = $PredictionDisplay

func _process(delta):
    # Read the model's latest prediction from the bridge
    var model_confidence = bridge.get_last_prediction_confidence("door_open") if bridge else 0.0

    # Anxiety rises with model confidence
    var target_anxiety = model_confidence
    anxiety = lerp(anxiety, target_anxiety, delta * 2.0)

    # NPC behavior: if anxious, rush to door
    if anxiety > 0.6 and not is_at_door:
        var door_pos = door.global_position
        var dir = (door_pos - global_position).normalized()
        velocity = dir * panic_speed
        move_and_slide()

        if global_position.distance_to(door_pos) < 1.5:
            is_at_door = true
            if not has_jammed:
                door.jam()
                has_jammed = true
                print("[NPC] DOOR JAMMED! Model confidence was: ", model_confidence)
    else:
        velocity = Vector3.ZERO

    # Visualize
    prediction_display.text = "NPC Anxiety: %.0f%%" % (anxiety * 100)
    prediction_display.modulate = Color.RED.lerp(Color.WHITE, 1.0 - anxiety)

func reset_state():
    anxiety = 0.0
    is_at_door = false
    has_jammed = false
    global_position = get_node("../NPCSpawn").global_position
```

### BridgeServer Modification for Level 10
```gdscript
# Add to CausalBridgeServer
var last_predictions: Dictionary = {}
var allow_prediction_broadcast: bool = true

func _handle_action_command(cmd: Dictionary):
    var action = cmd.get("action", {})

    # Special: withhold_prediction action
    if action.get("withhold_prediction", false):
        allow_prediction_broadcast = false
        print("[CWM] Model is WITHHOLDING predictions")
    else:
        allow_prediction_broadcast = true

    # Normal action injection
    external_action_queue.append(action)
    human_override = true

func _send_prediction(s: Dictionary, a: Dictionary):
    if not allow_prediction_broadcast:
        # Send null prediction — model is staying silent
        _broadcast_json({
            "type": "prediction",
            "withheld": true,
            "confidence": 0.0
        })
        return

    # Normal prediction...
```

### Python: Self-Referential Causal Discovery
```python
# In CausalWorldModel, add self-monitoring
class SelfReferentialCWM(CausalWorldModel):
    def __init__(self, config):
        super().__init__(config)
        self.self_awareness = 0.0  # How well does it model itself?
        self.prediction_history = deque(maxlen=100)

    async def _send_prediction(self, s, a):
        pred = super().predict_next_state(s, a)
        confidence = torch.sigmoid(pred).mean().item()

        # Store for self-analysis
        self.prediction_history.append({
            "confidence": confidence,
            "timestamp": time.time()
        })

        # Check if our predictions are self-defeating
        if len(self.prediction_history) > 20:
            corr = self._compute_self_defeat_correlation()
            if corr > 0.7:
                print("[CWM] WARNING: High confidence correlates with failure!")
                print("[CWM] Learning to withhold predictions...")
                # This should emerge naturally from RL, but we log it

        await self._broadcast({
            "type": "prediction",
            "door_open": float(pred[0, -1]),  # Last var is door_open
            "confidence": confidence
        })

    def _compute_self_defeat_correlation(self) -> float:
        """Check if high confidence predicts failure."""
        # Compare confidence(t) with reward(t+1)
        # If corr(confidence, -reward) is high, we're self-defeating
        confs = [p["confidence"] for p in list(self.prediction_history)[-20:]]
        # Would need reward history too — simplified
        return 0.0
```

---

## LEVEL 10 EXTENSION: The Meta-Causal Challenge

For the truly masochistic, add this twist:

### The "Causal Discovery of Discovery" Sub-Level

The environment contains a **second AI** that is also doing causal discovery. Your model must discover:
1. The other AI's causal graph
2. That the other AI's discoveries affect its actions
3. That the other AI's actions affect your model's observations

This creates a **recursive causal hierarchy**:
```
Your model's belief ──► Your model's action ──► World state
                                              ──► Other AI's observation
                                              ──► Other AI's belief
                                              ──► Other AI's action
                                              ──► World state (changed)
                                              ──► Your model's next observation
```

This is active research in multi-agent causal inference. No existing system solves this robustly.

---

## CURRICULUM SUMMARY: ALL 10 LEVELS

| Level | Name | Core Concept | What Breaks |
|-------|------|-------------|-------------|
| 1 | Direct Cause | A → B | Spurious correlations |
| 2 | AND Gate | A ∧ B → C | Learning OR instead of AND |
| 3 | Delayed Effect | A → timer → C | Missing mediators |
| 4 | Confounder | Z → X, Z → Y | Effect-to-effect edges |
| 5 | Instrumental Variable | Chain + side effects | Direct vs indirect paths |
| 6 | Dynamic Causality | Context-dependent edges | Static graph assumption |
| 7 | Hidden Variable | Infer unobserved from proxy | Over-reliance on proxies |
| 8 | Feedback Loops | Cyclic causality over time | DAG assumption |
| 9 | Causal Transfer | Invariant structure across domains | Semantic overfitting |
| 10 | Self-Reference | Model as causal variable | Observer-outside-system assumption |

---

## FINAL ARCHITECTURE: The Full Stack

```
┌─────────────────────────────────────────────────────────────┐
│                    GODOT ENVIRONMENT                         │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐        │
│  │ Level 1 │→│ Level 2 │→│  ...   │→│ Level 10│        │
│  │ Direct  │  │  AND    │  │Feedback │  │  Self   │        │
│  │ Cause   │  │  Gate   │  │ Loop   │  │  Ref    │        │
│  └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘        │
│       └──────────────┴────────────┴────────────┘             │
│                         │                                    │
│              ┌──────────┴──────────┐                        │
│              │  CausalBridgeServer  │                        │
│              │  (WebSocket :8080)   │                        │
│              └──────────┬──────────┘                        │
└─────────────────────────┼───────────────────────────────────┘
                          │ WebSocket JSON
┌─────────────────────────┼───────────────────────────────────┐
│              ┌──────────┴──────────┐                        │
│              │  CausalWorldModel    │                        │
│              │  (Python/PyTorch)    │                        │
│              │                      │                        │
│  ┌───────────┼────────────────────┼───────────┐           │
│  │           │                    │           │           │
│  ▼           ▼                    ▼           ▼           │
│ ┌────────┐ ┌────────┐      ┌──────────┐ ┌──────────┐    │
│ │Causal  │ │Attention│      │Curriculum│ │Self-Ref  │    │
│ │Discover│ │Networks │      │Manager   │ │Monitor   │    │
│ └────────┘ └────────┘      └──────────┘ └──────────┘    │
│                                                         │
│  ┌─────────────────────────────────────────────────┐  │
│  │           Interactive Viewer (HTML/Widget)       │  │
│  │  • Live causal graph (drag nodes, view edges)    │  │
│  │  • Human edge injection (green = locked)          │  │
│  │  • Counterfactual queries                         │  │
│  │  • Prediction ghosts in Godot viewport            │  │
│  │  • Model confidence & self-awareness meters      │  │
│  └─────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

---

## ESTIMATED TIME TO MASTER ALL 10 LEVELS

| Phase | Levels | Est. Transitions | Real Time | Human Corrections Needed |
|-------|--------|-----------------|-----------|------------------------|
| Foundation | 1–3 | ~7,500 | ~15 min | 5–10 |
| Disentanglement | 4–5 | ~5,000 | ~10 min | 10–15 |
| Dynamics | 6–8 | ~12,000 | ~25 min | 20–30 |
| Abstraction | 9 | ~6,000 | ~12 min | 5–10 |
| Meta | 10 | ~10,000+ | ~20+ min | 30–50 |
| **TOTAL** | **1–10** | **~40,000+** | **~80+ min** | **70–115** |

---

## THE ULTIMATE TEST

If your model completes Level 10, it will have demonstrated:
- ✅ Sparse causal graph discovery from raw transitions
- ✅ Attention-based explainable predictions
- ✅ Counterfactual reasoning (Pearl's ladder)
- ✅ Human-in-the-loop knowledge injection
- ✅ Temporal/f cyclic causality
- ✅ Cross-domain causal transfer
- ✅ Self-modeling as a causal variable

This is beyond any existing deployed AI system. Good luck.
