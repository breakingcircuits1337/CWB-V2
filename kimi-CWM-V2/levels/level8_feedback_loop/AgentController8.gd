extends CharacterBody3D
class_name AgentController8

# ============================================
# LEVEL 8 AGENT CONTROLLER
# Moves agent, handles thermostat interaction,
# and exposes last_action for the causal bridge
# ============================================

@export_group("Movement")
@export var speed: float = 5.0
@export var rotation_speed: float = 8.0

@export_group("Interaction")
@export var interaction_range: float = 2.0

# Action state (tracked for causal model)
var last_action: Dictionary = {
    "move_x": 0.0,
    "move_z": 0.0,
    "interact": false,
    "set_target_temp": 0.0  # Delta to apply to target
}

# External override (from Python causal model)
var external_action_override: Dictionary = {}
var use_external: bool = false

# Node refs
@onready var thermal_system: ThermalSystem = get_node("../ThermalSystem")
@onready var thermostat_button: StaticBody3D = get_node("../ThermostatButton")
@onready var bridge: Node = get_node("../CausalBridgeServer")

func _ready():
    add_to_group("agent")
    print("[AgentController8] Ready. Controls: WASD=move, E=interact, Q=+target, Z=-target")

func _physics_process(delta):
    var action = _get_action()

    # Movement
    var input_dir = Vector3(action.move_x, 0, action.move_z)
    if input_dir.length() > 0:
        input_dir = input_dir.normalized()
        velocity.x = input_dir.x * speed
        velocity.z = input_dir.z * speed

        # Smooth rotation
        var target_rotation = atan2(input_dir.x, input_dir.z)
        rotation.y = lerp_angle(rotation.y, target_rotation, rotation_speed * delta)
    else:
        velocity.x = move_toward(velocity.x, 0, speed * 5 * delta)
        velocity.z = move_toward(velocity.z, 0, speed * 5 * delta)

    velocity.y = 0  # No vertical movement in this level
    move_and_slide()

    # Interaction
    if action.interact:
        _try_interact()

    # Target adjustment
    if action.set_target_temp != 0.0:
        thermal_system.adjust_target(action.set_target_temp)

    # Store for causal bridge
    last_action = {
        "move_x": snappedf(action.move_x, 1),
        "move_z": snappedf(action.move_z, 1),
        "interact": action.interact,
        "set_target_temp": snappedf(action.set_target_temp, 1)
    }

func _get_action() -> Dictionary:
    """Get action from input or external override."""
    if use_external and not external_action_override.is_empty():
        var act = external_action_override.duplicate()
        external_action_override.clear()
        use_external = false
        return act

    # Human input
    var move_x = Input.get_axis("ui_left", "ui_right")  # A/D
    var move_z = Input.get_axis("ui_up", "ui_down")       # W/S

    # Normalize if diagonal
    if abs(move_x) > 0 and abs(move_z) > 0:
        move_x *= 0.707
        move_z *= 0.707

    var interact = Input.is_action_just_pressed("ui_accept")  # E or Space
    var target_delta = 0.0

    if Input.is_action_just_pressed("ui_page_up"):    # Q
        target_delta = 2.0
    if Input.is_action_just_pressed("ui_page_down"):  # Z
        target_delta = -2.0

    return {
        "move_x": move_x,
        "move_z": move_z,
        "interact": interact,
        "set_target_temp": target_delta
    }

func _try_interact():
    """Try to interact with nearby objects."""
    # Check distance to thermostat button
    var dist = global_position.distance_to(thermostat_button.global_position)
    if dist < interaction_range:
        # Cycle through preset targets
        var targets = [18.0, 22.0, 25.0, 28.0, 32.0]
        var current = thermal_system.target_temp
        var next_target = targets[0]
        for t in targets:
            if t > current:
                next_target = t
                break
        thermal_system.set_target(next_target)
        print("[Agent] Thermostat set to ", next_target, "°C")

# ============================================
# EXTERNAL ACTION INTERFACE (for Python model)
# ============================================

func set_external_action(action: Dictionary):
    """Called by CausalBridgeServer when Python injects an action."""
    external_action_override = action
    use_external = true
    print("[Agent] External action received: ", action)

func get_last_action() -> Dictionary:
    return last_action

func reset_state():
    global_position = get_node("../SpawnPoint").global_position
    velocity = Vector3.ZERO
    rotation = Vector3.ZERO
    last_action = {"move_x": 0.0, "move_z": 0.0, "interact": false, "set_target_temp": 0.0}
    external_action_override.clear()
    use_external = false
