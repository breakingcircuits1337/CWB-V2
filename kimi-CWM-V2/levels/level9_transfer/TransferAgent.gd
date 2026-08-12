extends CharacterBody3D
class_name TransferAgent

# ============================================
# LEVEL 9: TRANSFER AGENT
# Universal controller that works across all 3 environments
# Detects which chain system is present and interacts appropriately
# ============================================

@export var speed: float = 5.0
@export var rotation_speed: float = 8.0
@export var interaction_range: float = 2.5

var last_action: Dictionary = {
    "move_x": 0.0,
    "move_z": 0.0,
    "interact": false
}

var external_action_override: Dictionary = {}
var use_external: bool = false

var chain_system: Node = null
var chain_type: String = ""

func _ready():
    add_to_group("agent")
    _detect_chain_system()
    print("[TransferAgent] Detected chain system: ", chain_type)

func _detect_chain_system():
    """Auto-detect which causal chain system is in the scene."""
    var factory = get_node_or_null("../FactoryChain")
    var forest = get_node_or_null("../ForestChain")
    var space = get_node_or_null("../SpaceChain")

    if factory:
        chain_system = factory
        chain_type = "factory"
    elif forest:
        chain_system = forest
        chain_type = "forest"
    elif space:
        chain_system = space
        chain_type = "space"

func _physics_process(delta):
    var action = _get_action()

    # Movement
    var input_dir = Vector3(action.move_x, 0, action.move_z)
    if input_dir.length() > 0:
        input_dir = input_dir.normalized()
        velocity.x = input_dir.x * speed
        velocity.z = input_dir.z * speed
        var target_rot = atan2(input_dir.x, input_dir.z)
        rotation.y = lerp_angle(rotation.y, target_rot, rotation_speed * delta)
    else:
        velocity.x = move_toward(velocity.x, 0, speed * 5 * delta)
        velocity.z = move_toward(velocity.z, 0, speed * 5 * delta)

    velocity.y = 0
    move_and_slide()

    # Interaction
    if action.interact:
        _try_interact()

    last_action = {
        "move_x": snappedf(action.move_x, 1),
        "move_z": snappedf(action.move_z, 1),
        "interact": action.interact
    }

func _get_action() -> Dictionary:
    if use_external and not external_action_override.is_empty():
        var act = external_action_override.duplicate()
        external_action_override.clear()
        use_external = false
        return act

    var move_x = Input.get_axis("ui_left", "ui_right")
    var move_z = Input.get_axis("ui_up", "ui_down")
    if abs(move_x) > 0 and abs(move_z) > 0:
        move_x *= 0.707
        move_z *= 0.707

    return {
        "move_x": move_x,
        "move_z": move_z,
        "interact": Input.is_action_just_pressed("ui_accept")
    }

func _try_interact():
    if chain_system == null:
        return

    match chain_type:
        "factory":
            var lever = chain_system.get_node("Lever")
            if global_position.distance_to(lever.global_position) < interaction_range:
                chain_system.pull_lever()
        "forest":
            var wind = chain_system.get_node("WindSource")
            if global_position.distance_to(wind.global_position) < interaction_range:
                chain_system.toggle_wind()
        "space":
            var button = chain_system.get_node("AirlockButton")
            if global_position.distance_to(button.global_position) < interaction_range:
                chain_system.press_button()

func set_external_action(action: Dictionary):
    external_action_override = action
    use_external = true

func get_last_action() -> Dictionary:
    return last_action

func reset_state():
    global_position = get_node("../SpawnPoint").global_position
    velocity = Vector3.ZERO
    rotation = Vector3.ZERO
    last_action = {"move_x": 0.0, "move_z": 0.0, "interact": false}
    external_action_override.clear()
    use_external = false
