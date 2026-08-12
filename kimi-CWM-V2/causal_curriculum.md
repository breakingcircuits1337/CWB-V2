# CAUSAL WORLD MODEL — TRAINING CURRICULUM
## Progressive Environments for Teaching Causal Reasoning

This curriculum takes your Causal World Model from zero to understanding complex multi-step causality through 6 carefully designed Godot environments. Each level introduces a new causal concept that builds on the previous ones.

---

## LEVEL 1: Direct Cause
**Concept:** One action → one immediate effect  
**Godot Scene:** `env_direct_cause.tscn`

### Layout
```
[Agent] ----(move)----> [Button] ----(press)----> [Door opens]
```

### State Variables
```gdscript
state_vars = ["agent_x", "agent_z", "button_pressed", "door_open"]
action_vars = ["move_x", "move_z", "interact"]
```

### Causal Structure (Ground Truth)
```
interact ──► button_pressed ──► door_open
move_x ────► agent_x
move_z ────► agent_z
```

### What the Model Must Learn
- Pressing the button causes the door to open
- Moving changes agent position
- Nothing else causes door_open (spurious correlations from agent walking near door must be rejected)

### Teaching Signal
- Dense reward: +1.0 when button_pressed becomes true
- +5.0 when door_open becomes true
- Episode ends when door_open = true

### Mastery Criteria
- Causal accuracy > 85%
- Edge `button_pressed → door_open` weight > 0.8
- Edge `agent_x → door_open` weight < 0.2 (rejects spurious)
- Can answer counterfactual: "If I hadn't pressed button, door would be closed"

### Godot Scene Setup
```
World (Node3D)
├── Floor (StaticBody3D + MeshInstance3D)
├── AgentBody (CharacterBody3D)
│   └── CollisionShape3D, MeshInstance3D
├── Button (StaticBody3D)
│   ├── MeshInstance3D (red cylinder)
│   ├── Area3D (trigger zone)
│   └── ButtonLogic.gd
├── Door (AnimatableBody3D)
│   ├── MeshInstance3D (sliding panel)
│   └── DoorLogic.gd
├── SpawnPoint (Marker3D)
├── GoalMarker (Marker3D, behind door)
└── CausalBridgeServer (Node)
```

### ButtonLogic.gd
```gdscript
extends StaticBody3D

@export var is_pressed: bool = false
@onready var area: Area3D = $Area3D
@onready var mesh: MeshInstance3D = $MeshInstance3D

func _ready():
    area.body_entered.connect(_on_body_entered)
    area.body_exited.connect(_on_body_exited)

func _on_body_entered(body: Node3D):
    if body.is_in_group("agent"):
        is_pressed = true
        mesh.material_override.albedo_color = Color.GREEN

func _on_body_exited(body: Node3D):
    if body.is_in_group("agent"):
        is_pressed = false
        mesh.material_override.albedo_color = Color.RED

func get_causal_state() -> Dictionary:
    return {"pressed": is_pressed}

func reset_state():
    is_pressed = false
    mesh.material_override.albedo_color = Color.RED
```

### DoorLogic.gd
```gdscript
extends AnimatableBody3D

@export var is_open: bool = false
@onready var button: Node = get_node("../Button")
@onready var mesh: MeshInstance3D = $MeshInstance3D

func _process(_delta):
    var should_open = button.is_pressed if button else false
    if should_open and not is_open:
        is_open = true
        # Slide up
        var tween = create_tween()
        tween.tween_property(self, "position:y", 3.0, 0.5)
    elif not should_open and is_open:
        is_open = false
        var tween = create_tween()
        tween.tween_property(self, "position:y", 0.0, 0.5)

func get_causal_state() -> Dictionary:
    return {"open": is_open}

func reset_state():
    is_open = false
    position.y = 0.0
```

---

## LEVEL 2: Conjunctive Cause (AND Gate)
**Concept:** Multiple causes required for an effect  
**Godot Scene:** `env_and_gate.tscn`

### Layout
```
[Button A] ──┐
             ├──► [Door opens]
[Button B] ──┘
```

### State Variables
```gdscript
state_vars = ["agent_x", "agent_z", "button_a_pressed", "button_b_pressed", "door_open"]
action_vars = ["move_x", "move_z", "interact"]
```

### Causal Structure (Ground Truth)
```
button_a_pressed ──┐
                   ├──► door_open
button_b_pressed ──┘
```

### What the Model Must Learn
- Door only opens when BOTH buttons are pressed
- Single button press has zero effect on door_open
- This is the first non-linear causal relationship (AND gate)

### Teaching Signal
- +0.5 per button press
- +10.0 when door_open becomes true (requires both)
- -0.1 per timestep (encourages efficiency)

### Mastery Criteria
- Discovers that `button_a_pressed` alone has weak edge to `door_open`
- Discovers that `button_b_pressed` alone has weak edge to `door_open`
- Discovers that the *combination* is what matters (attention pattern shows both parents active simultaneously)
- Counterfactual: "If only A pressed, door stays closed"

### Key Challenge for Model
Standard correlation-based discovery will find each button individually correlates ~50% with door_open. The model must learn the **interaction** — this is where the attention mechanism shines. When both parent attention weights are high simultaneously, the decoder learns to AND them.

### Implementation Note
Add a `timer` state variable that tracks how long both buttons have been held. This gives the model a temporal cue.

---

## LEVEL 3: Delayed Effect + Temporal Causality
**Concept:** Cause and effect separated in time; model must learn temporal dependencies  
**Godot Scene:** `env_delayed_effect.tscn`

### Layout
```
[Button] ──► [3-second delay] ──► [Door opens]
```

### State Variables
```gdscript
state_vars = ["agent_x", "agent_z", "button_pressed", "timer", "door_open"]
action_vars = ["move_x", "move_z", "interact"]
```

### Causal Structure (Ground Truth)
```
button_pressed ──► timer ──► door_open
```

### What the Model Must Learn
- Pressing button starts a timer
- Timer counts up to threshold (3.0 seconds)
- Door opens only when timer >= 3.0
- Releasing button resets timer
- Model must learn that `timer` is the *mediator* between button and door

### Teaching Signal
- +1.0 on button press
- +0.1 per tick while timer is running
- +10.0 when door opens
- -1.0 if button released before door opens (timer reset)

### Mastery Criteria
- Discovers `button_pressed → timer` edge
- Discovers `timer → door_open` edge
- Understands that `button_pressed` has NO direct edge to `door_open` (only indirect through timer)
- Can predict door opening exactly at t=3.0 after press

### Implementation: TimerMediator.gd
```gdscript
extends Node

@export var delay_seconds: float = 3.0
var timer: float = 0.0
var is_running: bool = false

@onready var button: Node = get_node("../Button")
@onready var door: Node = get_node("../Door")

func _process(delta):
    if button.is_pressed:
        is_running = true
        timer += delta
    else:
        is_running = false
        timer = 0.0

    if timer >= delay_seconds and not door.is_open:
        door.open()

func get_causal_state() -> Dictionary:
    return {"timer": snappedf(timer, 0.1), "running": is_running}

func reset_state():
    timer = 0.0
    is_running = false
```

---

## LEVEL 4: Hidden Confounder (Common Cause)
**Concept:** Two variables correlate but do NOT causally influence each other; both caused by a third hidden variable  
**Godot Scene:** `env_confounder.tscn`

### Layout
```
                    ┌──► [Alarm sounds]
[Hidden Lever] ────┤
                    └──► [Lights turn red]
```

The lever is hidden behind a wall. The agent cannot see it directly. The agent only sees alarm and lights changing together.

### State Variables
```gdscript
state_vars = ["agent_x", "agent_z", "alarm_on", "lights_red", "lever_position"]
action_vars = ["move_x", "move_z", "interact"]
```

### Causal Structure (Ground Truth)
```
lever_position ──► alarm_on
lever_position ──► lights_red
```

### What the Model Must Learn
- `alarm_on` and `lights_red` are strongly correlated
- But neither causes the other!
- The model must discover `lever_position` as the common cause
- This tests whether the model avoids false causal edges between correlated effects

### Teaching Signal
- +5.0 for finding the hidden lever (reaching behind wall)
- +1.0 when alarm triggers
- +1.0 when lights turn red
- Episode ends when lever is found

### Mastery Criteria
- Does NOT create edge `alarm_on → lights_red` or vice versa
- Discovers `lever_position → alarm_on` and `lever_position → lights_red`
- Edge weight between alarm and lights < 0.15

### Key Challenge
This is the classic "correlation ≠ causation" test. Without the confounder, MI would find a strong edge between alarm and lights. With the confounder visible in state, the model should learn that lever explains both.

### Implementation Note
The lever auto-toggles every 5 seconds. The agent can also manually toggle it by interacting behind the wall.

---

## LEVEL 5: Instrumental Variable / Chain with Side Effects
**Concept:** Action affects outcome through multiple paths; model must disentangle direct vs indirect effects  
**Godot Scene:** `env_instrumental.tscn`

### Layout
```
[Push Box] ──► [Box on Button] ──► [Door opens]
     │
     └──► [Box blocks laser] ──► [Alarm stops]
```

### State Variables
```gdscript
state_vars = [
    "agent_x", "agent_z", 
    "box_x", "box_z",
    "box_on_button", 
    "laser_blocked",
    "door_open", 
    "alarm_on"
]
action_vars = ["move_x", "move_z", "interact"]
```

### Causal Structure (Ground Truth)
```
agent_x ──► box_x ──► box_on_button ──► door_open
              │
              └──► laser_blocked ──► alarm_on (inverted: blocked = alarm OFF)
```

### What the Model Must Learn
- Pushing the box has TWO effects: opens door AND stops alarm
- `box_x` is the instrumental variable mediating both
- Model must learn that `agent_x` does NOT directly cause `door_open` — only through `box_x`
- Model must learn that `box_on_button` and `laser_blocked` are independent consequences

### Teaching Signal
- +0.1 per unit distance box moves
- +5.0 when box_on_button becomes true
- +3.0 when laser_blocked becomes true (alarm stops)
- +10.0 when door_open becomes true
- -0.5 per timestep while alarm is on

### Mastery Criteria
- Discovers full causal chain: `agent_x → box_x → box_on_button → door_open`
- Discovers parallel chain: `box_x → laser_blocked → alarm_on`
- No direct edge `agent_x → door_open`
- No edge `box_on_button → alarm_on` (these are independent effects)
- Can answer: "If I pushed box but missed button, would alarm still stop?" → Yes

### Implementation: BoxPhysics.gd
```gdscript
extends RigidBody3D

var is_on_button: bool = false
var is_blocking_laser: bool = false

@onready var button_zone: Area3D = get_node("../ButtonZone")
@onready var laser_zone: Area3D = get_node("../LaserZone")
@onready var door: Node = get_node("../Door")
@onready var alarm: Node = get_node("../Alarm")

func _integrate_forces(_state):
    is_on_button = button_zone.overlaps_body(self)
    is_blocking_laser = laser_zone.overlaps_body(self)

    if is_on_button and not door.is_open:
        door.open()

    alarm.is_active = not is_blocking_laser

func get_causal_state() -> Dictionary:
    return {
        "on_button": is_on_button,
        "blocking_laser": is_blocking_laser
    }

func reset_state():
    is_on_button = false
    is_blocking_laser = false
    global_position = get_node("../BoxSpawn").global_position
    linear_velocity = Vector3.ZERO
    angular_velocity = Vector3.ZERO
```

---

## LEVEL 6: Dynamic Causal Structure (Changing Graph)
**Concept:** Causal relationships change based on context; model must learn context-dependent causality  
**Godot Scene:** `env_dynamic_causality.tscn`

### Layout
```
Mode A (Day):
  [Sun] ──► [Solar Panel charges] ──► [Door opens]

Mode B (Night):
  [Generator] ──► [Battery charges] ──► [Door opens]

[Switch] toggles between Mode A and Mode B
```

### State Variables
```gdscript
state_vars = [
    "agent_x", "agent_z",
    "is_day",           # Context variable
    "switch_position",  # 0 = solar, 1 = generator
    "solar_charging",
    "generator_running",
    "battery_level",
    "door_open"
]
action_vars = ["move_x", "move_z", "interact"]
```

### Causal Structure (Context-Dependent)
```
When is_day = true AND switch = 0:
  solar_charging ──► battery_level ──► door_open

When is_day = false OR switch = 1:
  generator_running ──► battery_level ──► door_open
```

### What the Model Must Learn
- The causal graph CHANGES based on `is_day` and `switch_position`
- During day + solar mode: generator_running has NO effect on battery
- During night: solar_charging has NO effect on battery
- Model must learn **context-dependent edges** or maintain both with gating

### Teaching Signal
- +0.1 per tick of battery charging
- +10.0 when door_open becomes true
- -1.0 per tick if battery is depleting
- Episode length: 30 seconds (forces model to adapt to day/night cycle)

### Mastery Criteria
- Discovers that `solar_charging → battery_level` only when `is_day = true`
- Discovers that `generator_running → battery_level` only when `is_day = false`
- Attention weights show context gating (attention to solar drops to near-zero at night)
- Can answer: "If it were night, would solar panel charge the battery?" → No

### Implementation: PowerManager.gd
```gdscript
extends Node

@export var day_duration: float = 15.0
@export var night_duration: float = 15.0

var is_day: bool = true
var cycle_timer: float = 0.0
var battery: float = 0.0
var switch_pos: int = 0  # 0=solar, 1=generator

@onready var sun: DirectionalLight3D = get_node("../Sun")
@onready var door: Node = get_node("../Door")

func _process(delta):
    # Day/night cycle
    cycle_timer += delta
    if is_day and cycle_timer >= day_duration:
        is_day = false
        cycle_timer = 0.0
        sun.light_energy = 0.1
    elif not is_day and cycle_timer >= night_duration:
        is_day = true
        cycle_timer = 0.0
        sun.light_energy = 1.0

    # Charging logic
    if switch_pos == 0 and is_day:
        battery = min(100.0, battery + delta * 10.0)
    elif switch_pos == 1:
        battery = min(100.0, battery + delta * 8.0)
    else:
        battery = max(0.0, battery - delta * 2.0)  # Drain

    # Door opens at full battery
    if battery >= 100.0 and not door.is_open:
        door.open()

func get_causal_state() -> Dictionary:
    return {
        "is_day": is_day,
        "switch_position": switch_pos,
        "battery_level": snappedf(battery, 0.1)
    }

func reset_state():
    is_day = true
    cycle_timer = 0.0
    battery = 0.0
    switch_pos = 0
    sun.light_energy = 1.0
```

---

## LEVEL 7: Causal Inference with Unobserved Variables (Challenge)
**Concept:** Model must infer existence of unobserved variables from observed patterns  
**Godot Scene:** `env_hidden_variable.tscn`

### Layout
```
[Wind] (hidden) ──► [Flag waves] ──┐
                                   ├──► [Sailboat moves]
[Rudder angle] (observed) ────────┘
```

The agent controls the rudder. The boat moves, but sometimes moves even when rudder is centered (wind gusts). The flag waves when wind is strong.

### State Variables (Partial Observability)
```gdscript
state_vars = [
    "agent_x", "agent_z",
    "rudder_angle",
    "flag_waving",      # Proxy for hidden wind
    "boat_velocity"
]
# NOTE: "wind_strength" is NOT in state — hidden!
action_vars = ["move_x", "move_z", "interact"]
```

### Causal Structure (True, partially unobserved)
```
wind_strength ──► flag_waving
wind_strength ──► boat_velocity
rudder_angle ──► boat_velocity
```

### What the Model Must Learn
- `flag_waving` is a proxy for an unobserved confounder (`wind_strength`)
- `rudder_angle` has a direct effect on `boat_velocity`
- But `flag_waving` also predicts `boat_velocity` because it signals wind
- Model should learn: `rudder_angle → boat_velocity` AND `flag_waving → boat_velocity`
- Even though `flag_waving` doesn't *cause* movement, it's a useful predictor

### Teaching Signal
- +0.1 per unit of forward boat velocity
- +5.0 for reaching destination island
- -2.0 for crashing into rocks

### Mastery Criteria
- Discovers `rudder_angle → boat_velocity`
- Discovers `flag_waving → boat_velocity` (as predictive, even if not truly causal)
- When asked counterfactual "If flag weren't waving, would boat move slower?" → model hedges: "Maybe, depends on wind"

### Note
This is an **advanced** level. The model won't discover `wind_strength` because it's unobserved. But it should learn that `flag_waving` is informative. This tests the boundary between causal discovery and predictive modeling.

---

## CURRICULUM MANAGER (Python)

This script automatically advances the model through levels when mastery criteria are met.

```python
# curriculum_manager.py
from dataclasses import dataclass
from typing import Callable, Dict, List
import numpy as np

@dataclass
class LevelConfig:
    name: str
    scene_path: str
    state_vars: List[str]
    action_vars: List[str]
    required_edges: List[tuple]  # (from, to, min_weight)
    forbidden_edges: List[tuple]  # (from, to, max_weight)
    min_accuracy: float
    min_transitions: int

class CurriculumManager:
    """Manages progression through causal learning curriculum."""

    LEVELS = [
        LevelConfig(
            name="Direct Cause",
            scene_path="res://envs/env_direct_cause.tscn",
            state_vars=["agent_x", "agent_z", "button_pressed", "door_open"],
            action_vars=["move_x", "move_z", "interact"],
            required_edges=[("button_pressed", "door_open", 0.8)],
            forbidden_edges=[("agent_x", "door_open", 0.3)],
            min_accuracy=85.0,
            min_transitions=1000
        ),
        LevelConfig(
            name="AND Gate",
            scene_path="res://envs/env_and_gate.tscn",
            state_vars=["agent_x", "agent_z", "button_a_pressed", "button_b_pressed", "door_open"],
            action_vars=["move_x", "move_z", "interact"],
            required_edges=[
                ("button_a_pressed", "door_open", 0.4),  # Weak individually
                ("button_b_pressed", "door_open", 0.4),
            ],
            forbidden_edges=[],
            min_accuracy=80.0,
            min_transitions=2000
        ),
        LevelConfig(
            name="Delayed Effect",
            scene_path="res://envs/env_delayed_effect.tscn",
            state_vars=["agent_x", "agent_z", "button_pressed", "timer", "door_open"],
            action_vars=["move_x", "move_z", "interact"],
            required_edges=[
                ("button_pressed", "timer", 0.7),
                ("timer", "door_open", 0.8),
            ],
            forbidden_edges=[("button_pressed", "door_open", 0.3)],
            min_accuracy=82.0,
            min_transitions=2500
        ),
        LevelConfig(
            name="Confounder",
            scene_path="res://envs/env_confounder.tscn",
            state_vars=["agent_x", "agent_z", "alarm_on", "lights_red", "lever_position"],
            action_vars=["move_x", "move_z", "interact"],
            required_edges=[
                ("lever_position", "alarm_on", 0.7),
                ("lever_position", "lights_red", 0.7),
            ],
            forbidden_edges=[
                ("alarm_on", "lights_red", 0.2),
                ("lights_red", "alarm_on", 0.2),
            ],
            min_accuracy=85.0,
            min_transitions=2000
        ),
        LevelConfig(
            name="Instrumental Variable",
            scene_path="res://envs/env_instrumental.tscn",
            state_vars=["agent_x", "agent_z", "box_x", "box_z", "box_on_button", 
                       "laser_blocked", "door_open", "alarm_on"],
            action_vars=["move_x", "move_z", "interact"],
            required_edges=[
                ("agent_x", "box_x", 0.6),
                ("box_x", "box_on_button", 0.7),
                ("box_on_button", "door_open", 0.8),
                ("box_x", "laser_blocked", 0.6),
                ("laser_blocked", "alarm_on", 0.7),
            ],
            forbidden_edges=[
                ("agent_x", "door_open", 0.3),
                ("box_on_button", "alarm_on", 0.2),
            ],
            min_accuracy=80.0,
            min_transitions=3000
        ),
        LevelConfig(
            name="Dynamic Causality",
            scene_path="res://envs/env_dynamic_causality.tscn",
            state_vars=["agent_x", "agent_z", "is_day", "switch_position",
                       "solar_charging", "generator_running", "battery_level", "door_open"],
            action_vars=["move_x", "move_z", "interact"],
            required_edges=[
                ("solar_charging", "battery_level", 0.5),
                ("generator_running", "battery_level", 0.5),
                ("battery_level", "door_open", 0.8),
            ],
            forbidden_edges=[],
            min_accuracy=75.0,
            min_transitions=4000
        ),
    ]

    def __init__(self, cwm):
        self.cwm = cwm  # CausalWorldModel instance
        self.current_level = 0
        self.level_stats = {i: {"transitions": 0, "best_accuracy": 0.0} 
                           for i in range(len(self.LEVELS))}

    def check_mastery(self, discovery_engine, accuracy: float) -> bool:
        """Check if current level is mastered."""
        level = self.LEVELS[self.current_level]
        stats = self.level_stats[self.current_level]

        # Check transition count
        if stats["transitions"] < level.min_transitions:
            return False

        # Check accuracy
        if accuracy < level.min_accuracy:
            return False

        # Check required edges
        for from_var, to_var, min_w in level.required_edges:
            parents = discovery_engine.get_parents(to_var)
            parent_dict = {p: w for p, w in parents}
            if from_var not in parent_dict or parent_dict[from_var] < min_w:
                return False

        # Check forbidden edges
        for from_var, to_var, max_w in level.forbidden_edges:
            parents = discovery_engine.get_parents(to_var)
            parent_dict = {p: w for p, w in parents}
            if from_var in parent_dict and parent_dict[from_var] > max_w:
                return False

        return True

    def advance(self) -> Optional[LevelConfig]:
        """Advance to next level. Returns new level config or None if complete."""
        if self.current_level < len(self.LEVELS) - 1:
            self.current_level += 1
            print(f"\n[Curriculum] 🎓 LEVEL UP! Now training: {self.LEVELS[self.current_level].name}")
            return self.LEVELS[self.current_level]
        else:
            print("\n[Curriculum] 🏆 All levels complete! Model has mastered causal reasoning.")
            return None

    def get_current_scene(self) -> str:
        return self.LEVELS[self.current_level].scene_path

    def update_stats(self, transitions: int, accuracy: float):
        stats = self.level_stats[self.current_level]
        stats["transitions"] = transitions
        stats["best_accuracy"] = max(stats["best_accuracy"], accuracy)
```

---

## INTEGRATION: Auto-Advancing Godot Scene

Add this to your main scene to automatically load levels:

```gdscript
# curriculum_controller.gd
extends Node

@export var level_scenes: Array[PackedScene] = []
@export var auto_advance: bool = true

var current_level: int = 0
var current_env: Node3D

func _ready():
    load_level(0)

func load_level(idx: int):
    if current_env:
        current_env.queue_free()

    if idx < level_scenes.size():
        current_env = level_scenes[idx].instantiate()
        add_child(current_env)
        current_level = idx
        print("[Curriculum] Loaded level ", idx, ": ", level_scenes[idx].resource_path)
    else:
        print("[Curriculum] All levels complete!")

func advance_level():
    load_level(current_level + 1)
```

---

## EXPECTED LEARNING CURVE

| Level | Transitions to Master | Key Concept | Failure Mode |
|-------|----------------------|-------------|--------------|
| 1 | ~1,000 | Direct cause | Spurious: agent_x → door_open |
| 2 | ~2,000 | AND gate | Learns OR instead of AND |
| 3 | ~2,500 | Temporal mediation | Misses timer mediator |
| 4 | ~2,000 | Confounder | Creates alarm → lights edge |
| 5 | ~3,000 | Instrumental variable | Direct agent→door edge |
| 6 | ~4,000 | Context-dependent | Mixes day/night edges |
| 7 | ~5,000+ | Hidden variables | Over-relies on proxy |

---

## TIPS FOR SUCCESS

1. **Start with dense reward shaping** — sparse rewards make causal discovery much harder
2. **Log every human correction** — these become permanent priors that accelerate later levels
3. **Visualize attention weights live** — when the model struggles, you'll see uniform attention (confused) vs sharp attention (understanding)
4. **Use curriculum warm-starting** — when advancing levels, initialize the new network with weights from the previous level (transfer learning)
5. **Let the model "dream"** — during idle time, run counterfactual rollouts using the learned model to generate synthetic training data
