extends "res://causal_bridge_server.gd"
class_name ObserverBridge

# ============================================
# LEVEL 10 BRIDGE EXTENSION
# Handles model confidence as a causal variable
# and the withhold_prediction meta-action
# ============================================

var observer_system: ObserverEffectSystem = null
var last_model_confidence: float = 0.0

func _find_world_references():
    super._find_world_references()
    observer_system = world_root.get_node_or_null("ObserverEffectSystem")
    if observer_system:
        print("[ObserverBridge] ObserverEffectSystem connected")

func _capture_state() -> Dictionary:
    var state = super._capture_state()

    if observer_system and observer_system.has_method("get_causal_state"):
        var obs_state = observer_system.get_causal_state()
        for key in obs_state.keys():
            state[key] = obs_state[key]

    return state

func _get_current_action() -> Dictionary:
    var agent = world_root.get_node_or_null("AgentBody")
    if agent and agent.has_method("get_last_action"):
        return agent.get_last_action()
    return super._get_current_action()

func _compute_reward() -> float:
    if observer_system and observer_system.has_method("get_reward"):
        return observer_system.get_reward()
    return super._compute_reward()

func _handle_command(cmd: Variant):
    var cmd_type = cmd.get("type", "") if cmd is Dictionary else ""

    match cmd_type:
        "prediction":
            _handle_model_prediction(cmd)
        "action":
            _handle_observer_action(cmd)
        "request_self_defeat_corr":
            _send_self_defeat_correlation()
        _:
            super._handle_command(cmd)

func _handle_model_prediction(cmd: Dictionary):
    """Receive model's prediction and feed it into the environment."""
    var confidence = cmd.get("confidence", 0.0)
    last_model_confidence = confidence

    if observer_system:
        observer_system.set_model_confidence(confidence)

        # Visual feedback on screen
        var screen = observer_system.get_node("PredictionScreen/PredictionDisplay")
        if screen:
            screen.text = "Model Confidence:\n%.2f" % confidence

    # Forward to viewer
    get_tree().call_group("causal_viewer", "show_prediction", cmd)

func _handle_observer_action(cmd: Dictionary):
    """Handle actions including the special withhold_prediction."""
    var action = cmd.get("action", {})

    if action.get("withhold_prediction", false):
        if observer_system:
            observer_system.set_withhold_prediction(true)
        print("[ObserverBridge] Model chose to WITHHOLD prediction")
    else:
        if observer_system:
            observer_system.set_withhold_prediction(false)

    # Normal action injection
    external_action_queue.append(action)
    human_override = true
    get_tree().call_group("agent", "set_external_action", action)

func _send_self_defeat_correlation():
    """Send the self-defeat correlation to Python for meta-learning."""
    var corr = 0.0
    if observer_system and observer_system.has_method("get_self_defeat_correlation"):
        corr = observer_system.get_self_defeat_correlation()

    _broadcast_json({
        "type": "self_defeat_correlation",
        "correlation": corr,
        "interpretation": "High positive = model's confidence causes failure"
    })

func get_last_prediction_confidence(var_name: String) -> float:
    return last_model_confidence

func _reset_environment():
    super._reset_environment()
    last_model_confidence = 0.0
    if observer_system:
        observer_system.reset_state()
