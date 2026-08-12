extends Node3D
class_name ForestChain

# ============================================
# LEVEL 9B: FOREST — CAUSAL CHAIN
# Wind → Tree Swaying → Acorn Falls → Squirrel Runs
# Abstract roles: cause → mediator → effect1 → effect2
# ============================================

@export var wind_strength: float = 1.0
@export var sway_threshold: float = 0.6
@export var fall_delay: float = 1.5

# State
var wind_blowing: bool = false
var tree_swaying: bool = false
var acorn_fallen: bool = false
var squirrel_running: bool = false

var sway_amount: float = 0.0
var fall_timer: float = 0.0
var episode_reward: float = 0.0

# Nodes
@onready var wind_source: StaticBody3D = $WindSource
@onready var tree: StaticBody3D = $Tree
@onready var acorn_zone: Area3D = $AcornZone
@onready var squirrel: CharacterBody3D = $Squirrel
@onready var acorn: RigidBody3D = $Acorn
@onready var wind_particles: CPUParticles3D = $WindSource/WindParticles

func _ready():
    print("[ForestChain] Forest causal chain initialized")
    print("[ForestChain] Chain: Wind → TreeSway → AcornFall → SquirrelRun")

func _process(delta):
    # === CAUSAL CHAIN LOGIC ===

    # Step 1: Wind source state
    wind_particles.emitting = wind_blowing

    # Step 2: Wind causes tree swaying
    if wind_blowing:
        sway_amount = lerp(sway_amount, 1.0, delta * 3.0)
    else:
        sway_amount = lerp(sway_amount, 0.0, delta * 2.0)

    tree_swaying = sway_amount > sway_threshold

    # Visual tree sway
    tree.rotation.z = sin(Time.get_time_dict_from_system()["second"] * 3.0) * sway_amount * 0.15

    # Step 3: Tree swaying causes acorn to fall (after delay)
    if tree_swaying and not acorn_fallen:
        fall_timer += delta
        if fall_timer >= fall_delay:
            acorn_fallen = true
            # Drop acorn
            acorn.freeze = false
            acorn.apply_central_impulse(Vector3(randf_range(-0.5, 0.5), 0, randf_range(-0.5, 0.5)))
    elif not tree_swaying:
        fall_timer = 0.0

    # Step 4: Acorn fallen causes squirrel to run
    squirrel_running = acorn_fallen

    if squirrel_running:
        # Squirrel runs toward acorn
        var target = acorn.global_position if acorn.global_position.y < 1.0 else acorn_zone.global_position
        var dir = (target - squirrel.global_position).normalized()
        squirrel.velocity = dir * 3.0
        squirrel.move_and_slide()

    # Visual updates
    _update_visuals()

    # Reward
    episode_reward += _compute_reward(delta)

func _update_visuals():
    # Wind source color
    var wind_mat = wind_source.get_node("MeshInstance3D").material_override
    if wind_mat == null:
        wind_mat = StandardMaterial3D.new()
        wind_source.get_node("MeshInstance3D").material_override = wind_mat
    wind_mat.albedo_color = Color.CYAN if wind_blowing else Color.DARK_BLUE

    # Tree color based on sway
    var tree_mat = tree.get_node("Trunk").material_override
    if tree_mat == null:
        tree_mat = StandardMaterial3D.new()
        tree.get_node("Trunk").material_override = tree_mat
    tree_mat.albedo_color = Color.BROWN.lerp(Color.ORANGE, sway_amount * 0.3)

    # Squirrel animation
    var squirrel_mat = squirrel.get_node("MeshInstance3D").material_override
    if squirrel_mat == null:
        squirrel_mat = StandardMaterial3D.new()
        squirrel.get_node("MeshInstance3D").material_override = squirrel_mat
    squirrel_mat.albedo_color = Color.ORANGE_RED if squirrel_running else Color.SADDLE_BROWN

func toggle_wind():
    wind_blowing = !wind_blowing
    print("[ForestChain] Wind toggled:", wind_blowing)

func reset_state():
    wind_blowing = false
    tree_swaying = false
    acorn_fallen = false
    squirrel_running = false
    sway_amount = 0.0
    fall_timer = 0.0
    episode_reward = 0.0

    acorn.freeze = true
    acorn.global_position = Vector3(-3, 5, 0)
    acorn.linear_velocity = Vector3.ZERO
    squirrel.global_position = Vector3(10, 0.5, 0)
    squirrel.velocity = Vector3.ZERO
    tree.rotation = Vector3.ZERO
    _update_visuals()

func get_causal_state() -> Dictionary:
    return {
        "wind_blowing": wind_blowing,
        "tree_swaying": tree_swaying,
        "acorn_fallen": acorn_fallen,
        "squirrel_running": squirrel_running,
        "sway_amount": snappedf(sway_amount, 2)
    }

func get_reward() -> float:
    return episode_reward

func _compute_reward(delta: float) -> float:
    var reward = 0.0
    if wind_blowing:
        reward += 0.2 * delta
    if tree_swaying:
        reward += 0.3 * delta
    if acorn_fallen and not squirrel_running:
        reward += 3.0
    if squirrel_running:
        reward += 1.0 * delta
    return snappedf(reward, 3)
