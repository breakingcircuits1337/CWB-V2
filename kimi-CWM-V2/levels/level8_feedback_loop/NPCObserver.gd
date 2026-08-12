extends CharacterBody3D
class_name NPCObserver

# ============================================
# LEVEL 8 NPC OBSERVER
# Watches the model's prediction confidence and reacts.
# In Level 8, this is a benign observer.
# In Level 10, this becomes the "truth breaker" that jams the door.
# ============================================

@export var observation_radius: float = 8.0
@export var reaction_threshold: float = 0.7

var anxiety: float = 0.0
var is_panicking: bool = false

# Node refs
@onready var prediction_display: Label3D = $PredictionDisplay
@onready var thermal_system: ThermalSystem = get_node("../ThermalSystem")
@onready var bridge: Node = get_node("../CausalBridgeServer")

func _ready():
    print("[NPCObserver] Observer initialized. Watching model predictions...")

func _process(delta):
    # In Level 8, the NPC simply observes and displays info
    # It does NOT interfere with the thermal system

    # Get model's latest prediction confidence for room_temp
    var model_confidence = 0.5
    if bridge and bridge.has_method("get_last_prediction_confidence"):
        model_confidence = bridge.get_last_prediction_confidence("room_temp")

    # Anxiety rises with model confidence (just for visualization)
    var target_anxiety = model_confidence * 0.3  # Low in Level 8
    anxiety = lerp(anxiety, target_anxiety, delta * 2.0)

    # Visual feedback
    prediction_display.text = "NPC: Observing\nConfidence: %.0f%%" % (model_confidence * 100)

    var mat = $MeshInstance3D.material_override
    if mat == null:
        mat = StandardMaterial3D.new()
        $MeshInstance3D.material_override = mat

    # Color shifts from calm blue to anxious orange based on model confidence
    var calm_color = Color(0.2, 0.5, 0.9, 1.0)
    var anxious_color = Color(0.9, 0.4, 0.1, 1.0)
    mat.albedo_color = calm_color.lerp(anxious_color, anxiety)

    # Gentle wandering
    if not is_panicking:
        _wander(delta)

func _wander(delta: float):
    # Simple random walk within bounds
    if randf() < 0.02:
        var random_dir = Vector3(randf_range(-1, 1), 0, randf_range(-1, 1)).normalized()
        velocity = random_dir * 2.0

    velocity.x = move_toward(velocity.x, 0, 5.0 * delta)
    velocity.z = move_toward(velocity.z, 0, 5.0 * delta)
    move_and_slide()

func get_causal_state() -> Dictionary:
    return {
        "npc_anxiety": snappedf(anxiety, 2),
        "npc_panicking": is_panicking
    }

func reset_state():
    anxiety = 0.0
    is_panicking = false
    global_position = Vector3(-3, 1, 3)
    velocity = Vector3.ZERO
