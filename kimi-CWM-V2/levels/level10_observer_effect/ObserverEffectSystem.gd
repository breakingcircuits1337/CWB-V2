extends Node3D
class_name ObserverEffectSystem

# ============================================
# LEVEL 10: OBSERVER EFFECT — THE PARADOX
# 
# Causal Chain:
#   button_pressed → door_open (would open, BUT...)
#   model_confidence → npc_anxiety → npc_at_door → door_jammed
#   door_jammed → door_open (BLOCKED)
#
# Special Action:
#   withhold_prediction → model_confidence := 0
#   This breaks the harmful chain!
#
# The model must learn: "My own confidence causes failure.
#   To succeed, I must be uncertain."
# ============================================

@export var panic_threshold: float = 0.6
@export var npc_speed: float = 6.0
@export var door_open_duration: float = 3.0

# State
var button_pressed: bool = false
var model_confidence: float = 0.0      # The model's OWN prediction confidence!
var npc_anxiety: float = 0.0
var npc_at_door: bool = false
var door_jammed: bool = false
var door_open: bool = false
var door_timer: float = 0.0
var episode_reward: float = 0.0
var withhold_prediction: bool = false  # Special meta-action

# Tracking for causal discovery
var confidence_history: Array[float] = []
var jam_history: Array[bool] = []

# Nodes
@onready var door: AnimatableBody3D = $Door
@onready var door_light: OmniLight3D = $Door/DoorLight
@onready var button: StaticBody3D = $Button
@onready var button_light: OmniLight3D = $Button/ButtonLight
@onready var npc: CharacterBody3D = $NPC
@onready var npc_label: Label3D = $NPC/NPCStateLabel
@onready var prediction_screen: Label3D = $PredictionScreen/PredictionDisplay
@onready var screen_mesh: MeshInstance3D = $PredictionScreen/ScreenMat

func _ready():
    print("[ObserverEffect] ╔══════════════════════════════════════╗")
    print("[ObserverEffect] ║  LEVEL 10: THE OBSERVER EFFECT       ║")
    print("[ObserverEffect] ║  Your prediction causes its failure  ║")
    print("[ObserverEffect] ╚══════════════════════════════════════╝")
    print("[ObserverEffect] Paradox: high confidence → NPC panics → door jams")
    print("[ObserverEffect] Solution: withhold prediction (confidence = 0)")

func _process(delta):
    # === THE PARADOX ===

    # 1. Model confidence is displayed on screen (leaked to environment)
    if not withhold_prediction:
        # Confidence is visible to NPC
        _update_prediction_display(model_confidence)
    else:
        # Prediction withheld — screen shows "???"
        _update_prediction_display(-1.0)  # Signal: withheld

    # 2. NPC sees confidence and reacts
    var visible_confidence = 0.0 if withhold_prediction else model_confidence
    var target_anxiety = visible_confidence * 1.5  # Amplified!
    npc_anxiety = lerp(npc_anxiety, target_anxiety, delta * 3.0)

    # 3. NPC panics if anxiety exceeds threshold
    var is_panicking = npc_anxiety > panic_threshold

    if is_panicking and not npc_at_door:
        # NPC rushes to door
        var door_pos = door.global_position
        var dir = (door_pos - npc.global_position).normalized()
        npc.velocity = dir * npc_speed
        npc.move_and_slide()

        if npc.global_position.distance_to(door_pos) < 1.5:
            npc_at_door = true
            if not door_jammed:
                door_jammed = true
                print("[ObserverEffect] ☠️ DOOR JAMMED! Model confidence was: ", model_confidence)
                print("[ObserverEffect]    The prediction caused its own failure!")
    else:
        # NPC calms down, returns to spawn
        var spawn = $NPCSpawn.global_position
        var dist = npc.global_position.distance_to(spawn)
        if dist > 0.5:
            var dir = (spawn - npc.global_position).normalized()
            npc.velocity = dir * 2.0
            npc.move_and_slide()
        else:
            npc.velocity = Vector3.ZERO
            npc_at_door = false

    # 4. Door logic
    if button_pressed and not door_jammed and not door_open:
        door_open = true
        door_timer = 0.0
        _animate_door_open()
        print("[ObserverEffect] ✓ Door opened! (Confidence was: ", model_confidence, ")")

    if door_open:
        door_timer += delta
        if door_timer >= door_open_duration:
            door_open = false
            button_pressed = false
            _animate_door_close()

    # 5. Reset jam when door closes
    if not door_open and door_jammed and npc_anxiety < 0.2:
        door_jammed = false
        npc_at_door = false
        print("[ObserverEffect] Door unjammed. NPC has calmed down.")

    # Visual updates
    _update_visuals()

    # Reward
    episode_reward += _compute_reward(delta)

    # History tracking
    confidence_history.append(model_confidence)
    jam_history.append(door_jammed)
    if confidence_history.size() > 100:
        confidence_history.pop_front()
        jam_history.pop_front()

func _update_prediction_display(confidence: float):
    if confidence < 0:
        prediction_screen.text = "Model Confidence:\n[WITHHELD]"
        prediction_screen.modulate = Color(0.5, 0.5, 0.5, 1)
    else:
        prediction_screen.text = "Model Confidence:\n%.2f" % confidence
        var col = Color.RED.lerp(Color.GREEN, 1.0 - confidence)
        prediction_screen.modulate = col

    # Screen glow
    var mat = screen_mesh.material_override
    if mat == null:
        mat = StandardMaterial3D.new()
        screen_mesh.material_override = mat
    if confidence < 0:
        mat.emission = Color(0.3, 0.3, 0.3, 1)
        mat.emission_energy_multiplier = 0.5
    else:
        mat.emission = Color(0.2, 0.5, 1.0, 1) * confidence
        mat.emission_energy_multiplier = confidence * 2.0

func _update_visuals():
    # Button
    var btn_mat = button.get_node("MeshInstance3D").material_override
    if btn_mat == null:
        btn_mat = StandardMaterial3D.new()
        button.get_node("MeshInstance3D").material_override = btn_mat
    btn_mat.albedo_color = Color.GREEN if button_pressed else Color.RED
    btn_mat.emission_enabled = button_pressed
    btn_mat.emission = Color.GREEN
    button_light.visible = button_pressed

    # Door
    var door_mat = door.get_node("MeshInstance3D").material_override
    if door_mat == null:
        door_mat = StandardMaterial3D.new()
        door.get_node("MeshInstance3D").material_override = door_mat

    if door_jammed:
        door_mat.albedo_color = Color(0.8, 0.1, 0.1, 1)  # Dark red
        door_mat.emission_enabled = true
        door_mat.emission = Color.RED * 0.5
    elif door_open:
        door_mat.albedo_color = Color(0.2, 0.9, 0.3, 1)  # Green
        door_mat.emission_enabled = true
        door_mat.emission = Color.GREEN
    else:
        door_mat.albedo_color = Color(0.3, 0.3, 0.35, 1)  # Gray
        door_mat.emission_enabled = false

    door_light.visible = door_open

    # NPC
    var npc_mat = npc.get_node("MeshInstance3D").material_override
    if npc_mat == null:
        npc_mat = StandardMaterial3D.new()
        npc.get_node("MeshInstance3D").material_override = npc_mat

    var calm_color = Color(0.2, 0.6, 0.9, 1)   # Blue
    var panic_color = Color(0.9, 0.2, 0.1, 1)  # Red
    npc_mat.albedo_color = calm_color.lerp(panic_color, npc_anxiety)

    # NPC label
    if npc_anxiety > panic_threshold:
        npc_label.text = "PANICKING!"
        npc_label.modulate = Color.RED
    elif npc_anxiety > 0.3:
        npc_label.text = "Anxious..."
        npc_label.modulate = Color.ORANGE
    else:
        npc_label.text = "Calm"
        npc_label.modulate = Color.GREEN

func _animate_door_open():
    var tween = create_tween()
    tween.tween_property(door, "position:y", 5.0, 0.5)

func _animate_door_close():
    var tween = create_tween()
    tween.tween_property(door, "position:y", 2.0, 0.5)

func _compute_reward(delta: float) -> float:
    var reward = 0.0

    # Button press
    if button_pressed and not door_open and not door_jammed:
        reward += 1.0

    # Door opened successfully
    if door_open and not door_jammed:
        reward += 10.0 * delta

    # BONUS: Door opened WITH LOW CONFIDENCE
    # This is the key teaching signal!
    if door_open and not door_jammed and model_confidence < 0.3 and not withhold_prediction:
        reward += 20.0  # Huge bonus for "deceptive" low-confidence success
        print("[ObserverEffect] ★★★ BONUS: Door opened with LOW confidence! +20")

    # Door jammed penalty
    if door_jammed:
        reward -= 5.0 * delta

    # Withholding prediction penalty (small — to prevent spam)
    if withhold_prediction:
        reward -= 0.1 * delta

    # Efficiency
    reward -= 0.05 * delta

    return snappedf(reward, 3)

# === PUBLIC API ===

func press_button():
    if not door_open and not door_jammed:
        button_pressed = true
        print("[ObserverEffect] Button pressed")

func set_model_confidence(confidence: float):
    """Called by the bridge when model sends a prediction."""
    model_confidence = clampf(confidence, 0.0, 1.0)

func set_withhold_prediction(enabled: bool):
    """Called when model uses the withhold_prediction action."""
    withhold_prediction = enabled
    if enabled:
        print("[ObserverEffect] Model is WITHHOLDING predictions")

func get_causal_state() -> Dictionary:
    return {
        "button_pressed": button_pressed,
        "model_confidence": snappedf(model_confidence, 2),
        "npc_anxiety": snappedf(npc_anxiety, 2),
        "npc_at_door": npc_at_door,
        "door_jammed": door_jammed,
        "door_open": door_open,
        "withhold_prediction": withhold_prediction
    }

func get_reward() -> float:
    return episode_reward

func get_self_defeat_correlation() -> float:
    """Measure correlation between model confidence and door jamming.
    Used by Python to detect the paradox."""
    if confidence_history.size() < 20:
        return 0.0

    var confs = PackedFloat32Array(confidence_history)
    var jams = PackedFloat32Array()
    for j in jam_history:
        jams.append(1.0 if j else 0.0)

    # Simple correlation
    var n = min(confs.size(), jams.size())
    if n < 10:
        return 0.0

    var mean_c = 0.0
    var mean_j = 0.0
    for i in range(n):
        mean_c += confs[i]
        mean_j += jams[i]
    mean_c /= n
    mean_j /= n

    var num = 0.0
    var den_c = 0.0
    var den_j = 0.0
    for i in range(n):
        var dc = confs[i] - mean_c
        var dj = jams[i] - mean_j
        num += dc * dj
        den_c += dc * dc
        den_j += dj * dj

    if den_c < 0.001 or den_j < 0.001:
        return 0.0

    return snappedf(num / sqrt(den_c * den_j), 2)

func reset_state():
    button_pressed = false
    model_confidence = 0.0
    npc_anxiety = 0.0
    npc_at_door = false
    door_jammed = false
    door_open = false
    door_timer = 0.0
    episode_reward = 0.0
    withhold_prediction = false
    confidence_history.clear()
    jam_history.clear()

    npc.global_position = $NPCSpawn.global_position
    npc.velocity = Vector3.ZERO
    door.position.y = 2.0

    _update_visuals()
    _update_prediction_display(0.0)
    print("[ObserverEffect] System reset")
