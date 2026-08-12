extends Node3D
class_name FactoryChain

# ============================================
# LEVEL 9A: FACTORY — CAUSAL CHAIN
# Lever → Conveyor Belt → Box at End → Buzzer
# Abstract roles: cause → mediator → effect1 → effect2
# ============================================

@export var conveyor_speed: float = 2.0
@export var box_travel_time: float = 4.0

# State
var lever_pulled: bool = false
var conveyor_moving: bool = false
var box_at_end: bool = false
var buzzer_on: bool = false

var box_progress: float = 0.0  # 0.0 to 1.0
var episode_reward: float = 0.0

# Nodes
@onready var lever: StaticBody3D = $Lever
@onready var conveyor: AnimatableBody3D = $ConveyorBelt
@onready var box_end_zone: Area3D = $BoxAtEndZone
@onready var buzzer: StaticBody3D = $Buzzer
@onready var moving_box: RigidBody3D = $MovingBox
@onready var buzzer_light: OmniLight3D = $Buzzer/BuzzerLight

func _ready():
    print("[FactoryChain] Factory causal chain initialized")
    print("[FactoryChain] Chain: Lever → Conveyor → BoxEnd → Buzzer")

func _process(delta):
    # === CAUSAL CHAIN LOGIC ===

    # Step 1: Lever controls conveyor
    conveyor_moving = lever_pulled

    # Step 2: Conveyor moves box
    if conveyor_moving:
        box_progress += delta / box_travel_time
        box_progress = clampf(box_progress, 0.0, 1.0)

        # Move box visually along conveyor
        var start_pos = $ConveyorBelt/BoxSpawn.global_position
        var end_pos = $ConveyorBelt/BoxEnd.global_position
        moving_box.global_position = start_pos.lerp(end_pos, box_progress)

    # Step 3: Box at end triggers buzzer
    box_at_end = box_progress >= 1.0

    # Step 4: Buzzer sounds when box at end
    buzzer_on = box_at_end

    # Visual updates
    _update_visuals()

    # Reward
    episode_reward += _compute_reward(delta)

func _update_visuals():
    # Lever color
    var lever_mat = lever.get_node("MeshInstance3D").material_override
    if lever_mat == null:
        lever_mat = StandardMaterial3D.new()
        lever.get_node("MeshInstance3D").material_override = lever_mat
    lever_mat.albedo_color = Color.GREEN if lever_pulled else Color.RED

    # Conveyor animation
    var belt = conveyor.get_node("BeltTexture")
    if conveyor_moving:
        belt.position.x = wrapf(belt.position.x + 0.05, -3.5, 3.5)

    # Buzzer
    buzzer_light.visible = buzzer_on
    var buzzer_mat = buzzer.get_node("MeshInstance3D").material_override
    if buzzer_mat == null:
        buzzer_mat = StandardMaterial3D.new()
        buzzer.get_node("MeshInstance3D").material_override = buzzer_mat
    buzzer_mat.albedo_color = Color.RED if buzzer_on else Color.DARK_GRAY
    buzzer_mat.emission_enabled = buzzer_on
    buzzer_mat.emission = Color.RED if buzzer_on else Color.BLACK

func _compute_reward(delta: float) -> float:
    var reward = 0.0
    if lever_pulled and not conveyor_moving:
        reward += 0.5  # Activating lever
    if conveyor_moving:
        reward += 0.1 * delta  # Conveyor running
    if box_at_end and not buzzer_on:
        reward += 5.0  # Box reached end
    if buzzer_on:
        reward += 2.0 * delta  # Buzzer sounding
    return snappedf(reward, 3)

func pull_lever():
    lever_pulled = !lever_pulled
    print("[FactoryChain] Lever pulled:", lever_pulled)

func reset_state():
    lever_pulled = false
    conveyor_moving = false
    box_at_end = false
    buzzer_on = false
    box_progress = 0.0
    episode_reward = 0.0
    moving_box.global_position = $ConveyorBelt/BoxSpawn.global_position
    _update_visuals()

# === CAUSAL STATE INTERFACE ===

func get_causal_state() -> Dictionary:
    return {
        "lever_pulled": lever_pulled,
        "conveyor_moving": conveyor_moving,
        "box_at_end": box_at_end,
        "buzzer_on": buzzer_on,
        "box_progress": snappedf(box_progress, 2)
    }

func get_reward() -> float:
    return episode_reward
