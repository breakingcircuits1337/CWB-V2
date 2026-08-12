extends "res://causal_bridge_server.gd"
class_name Level8Bridge

# ============================================
# LEVEL 8 BRIDGE EXTENSION
# Adds thermal-system-specific state capture
# and time-lagged transition support for cyclic causality
# ============================================

@export var lag_steps: int = 3  # How many historical steps to include

var thermal_system: ThermalSystem
var agent_controller: AgentController8
var npc_observer: NPCObserver

# History buffers for time-lagged causal discovery
var state_history: Array[Dictionary] = []
var action_history: Array[Dictionary] = []

func _find_world_references():
    super._find_world_references()

    thermal_system = world_root.get_node_or_null("ThermalSystem")
    agent_controller = world_root.get_node_or_null("AgentBody")
    npc_observer = world_root.get_node_or_null("NPCObserver")

    if thermal_system:
        print("[Level8Bridge] ThermalSystem connected")
    else:
        push_warning("[Level8Bridge] ThermalSystem not found!")

func _capture_state() -> Dictionary:
    var state = super._capture_state()

    # Add thermal-specific state
    if thermal_system:
        var thermal_state = thermal_system.get_causal_state()
        for key in thermal_state.keys():
            state[key] = thermal_state[key]

    # Add NPC state
    if npc_observer:
        var npc_state = npc_observer.get_causal_state()
        for key in npc_state.keys():
            state[key] = npc_state[key]

    return state

func _get_current_action() -> Dictionary:
    if agent_controller:
        return agent_controller.get_last_action()
    return super._get_current_action()

func _compute_reward() -> float:
    if thermal_system:
        return thermal_system.get_reward()
    return super._compute_reward()

func _capture_and_send_transition():
    # Store history for time-lagged transitions
    if not current_state.is_empty():
        state_history.append(current_state.duplicate())
        action_history.append(last_action.duplicate())
        if state_history.size() > lag_steps + 1:
            state_history.pop_front()
            action_history.pop_front()

    super._capture_and_send_transition()

    # Also send time-lagged transitions for cyclic causal discovery
    if state_history.size() >= lag_steps + 1:
        _send_lagged_transition()

func _send_lagged_transition():
    """Send transitions with explicit time lags for cyclic causal discovery."""
    var s_t = state_history[-1]           # Current state
    var a_t = action_history[-1]          # Current action
    var s_t_minus_1 = state_history[-2]   # Previous state
    var s_t_minus_2 = state_history[-3] if state_history.size() >= 3 else s_t_minus_1

    var lagged_transition = {
        "type": "lagged_transition",
        "lag": 1,
        "s_t": s_t,
        "s_t_minus_1": s_t_minus_1,
        "s_t_minus_2": s_t_minus_2,
        "a_t": a_t,
        "r": _compute_reward(),
        "t": Time.get_unix_time_from_system()
    }

    _broadcast_json(lagged_transition)

func _handle_command(cmd: Variant):
    var cmd_type = cmd.get("type", "") if cmd is Dictionary else ""

    match cmd_type:
        "set_target":
            if thermal_system:
                thermal_system.set_target(cmd.get("target", 25.0))
        "reset_thermal":
            if thermal_system:
                thermal_system.reset_state()
        _:
            super._handle_command(cmd)

func get_last_prediction_confidence(var_name: String) -> float:
    """Return the model's last prediction confidence for a variable."""
    # This would be populated by incoming prediction messages
    return 0.5  # Default

func _reset_environment():
    super._reset_environment()
    state_history.clear()
    action_history.clear()
    if thermal_system:
        thermal_system.reset_state()
    if npc_observer:
        npc_observer.reset_state()
