extends Node3D
class_name SpaceChain

# ============================================
# LEVEL 9C: SPACE STATION — CAUSAL CHAIN
# Button → Airlock Cycling → Pressure Equal → Light Green
# Abstract roles: cause → mediator → effect1 → effect2
# ============================================

@export var cycle_duration: float = 3.0
@export var pressure_equalize_time: float = 2.0

# State
var button_pressed: bool = false
var airlock_cycling: bool = false
var pressure_equal: bool = false
var light_green: bool = false

var cycle_timer: float = 0.0
var pressure_timer: float = 0.0
var episode_reward: float = 0.0

# Nodes
@onready var airlock_button: StaticBody3D = $AirlockButton
@onready var airlock: AnimatableBody3D = $Airlock
@onready var pressure_zone: Area3D = $PressureZone
@onready var status_light: StaticBody3D = $StatusLight
@onready var button_light: OmniLight3D = $AirlockButton/ButtonLight
@onready var status_light_omni: OmniLight3D = $StatusLight/Light
@onready var door_left: MeshInstance3D = $Airlock/DoorLeft
@onready var door_right: MeshInstance3D = $Airlock/DoorRight

func _ready():
    print("[SpaceChain] Space station causal chain initialized")
    print("[SpaceChain] Chain: Button → Airlock → Pressure → Light")

func _process(delta):
    # === CAUSAL CHAIN LOGIC ===

    # Step 1: Button press starts airlock cycle
    if button_pressed and not airlock_cycling:
        airlock_cycling = true
        cycle_timer = 0.0
        _start_airlock_animation()

    # Step 2: Airlock cycling
    if airlock_cycling:
        cycle_timer += delta
        if cycle_timer >= cycle_duration:
            airlock_cycling = false
            pressure_equal = true
            pressure_timer = 0.0

    # Step 3: Pressure equalizes (instant after cycle for simplicity)
    if pressure_equal:
        pressure_timer += delta
        if pressure_timer >= pressure_equalize_time:
            pressure_equal = false
            light_green = true

    # Step 4: Light turns green
    # (Handled in visuals)

    # Visual updates
    _update_visuals()

    # Reward
    episode_reward += _compute_reward(delta)

func _start_airlock_animation():
    # Animate doors opening
    var tween = create_tween()
    tween.tween_property(door_left, "position:x", -1.5, 1.0)
    tween.parallel().tween_property(door_right, "position:x", 1.5, 1.0)

    await tween.finished
    await get_tree().create_timer(1.0).timeout

    # Close doors
    var tween2 = create_tween()
    tween2.tween_property(door_left, "position:x", -0.8, 1.0)
    tween2.parallel().tween_property(door_right, "position:x", 0.8, 1.0)

func _update_visuals():
    # Button
    var btn_mat = airlock_button.get_node("MeshInstance3D").material_override
    if btn_mat == null:
        btn_mat = StandardMaterial3D.new()
        airlock_button.get_node("MeshInstance3D").material_override = btn_mat
    btn_mat.albedo_color = Color.CYAN if button_pressed else Color.DARK_BLUE
    btn_mat.emission_enabled = button_pressed
    btn_mat.emission = Color.CYAN
    button_light.visible = button_pressed

    # Airlock
    var airlock_mat = airlock.get_node("MeshInstance3D").material_override
    if airlock_mat == null:
        airlock_mat = StandardMaterial3D.new()
        airlock.get_node("MeshInstance3D").material_override = airlock_mat
    airlock_mat.albedo_color = Color.YELLOW if airlock_cycling else Color.GRAY

    # Pressure zone
    var p_mat = pressure_zone.get_node("MeshInstance3D").material_override
    if p_mat == null:
        p_mat = StandardMaterial3D.new()
        pressure_zone.get_node("MeshInstance3D").material_override = p_mat
    p_mat.albedo_color = Color.ORANGE if pressure_equal else Color.DARK_GRAY

    # Status light
    var light_mat = status_light.get_node("MeshInstance3D").material_override
    if light_mat == null:
        light_mat = StandardMaterial3D.new()
        status_light.get_node("MeshInstance3D").material_override = light_mat
    light_mat.albedo_color = Color.GREEN if light_green else Color.DARK_RED
    light_mat.emission_enabled = light_green
    light_mat.emission = Color.GREEN
    status_light_omni.visible = light_green

func press_button():
    if not airlock_cycling and not pressure_equal and not light_green:
        button_pressed = true
        print("[SpaceChain] Button pressed")
    else:
        button_pressed = false

func reset_state():
    button_pressed = false
    airlock_cycling = false
    pressure_equal = false
    light_green = false
    cycle_timer = 0.0
    pressure_timer = 0.0
    episode_reward = 0.0
    door_left.position.x = -0.8
    door_right.position.x = 0.8
    _update_visuals()

func get_causal_state() -> Dictionary:
    return {
        "button_pressed": button_pressed,
        "airlock_cycling": airlock_cycling,
        "pressure_equal": pressure_equal,
        "light_green": light_green,
        "cycle_progress": snappedf(cycle_timer / cycle_duration, 2) if airlock_cycling else 0.0
    }

func get_reward() -> float:
    return episode_reward

func _compute_reward(delta: float) -> float:
    var reward = 0.0
    if button_pressed:
        reward += 0.5
    if airlock_cycling:
        reward += 0.2 * delta
    if pressure_equal:
        reward += 1.0 * delta
    if light_green:
        reward += 5.0
    return snappedf(reward, 3)
