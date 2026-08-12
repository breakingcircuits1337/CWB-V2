extends "res://causal_bridge_server.gd"
class_name TransferBridge

# ============================================
# LEVEL 9: TRANSFER BRIDGE
# Auto-detects environment type and maps variables to abstract roles
# Sends abstract causal graph + concrete state to Python
# ============================================

@export var environment_name: String = "factory"

var chain_system: Node = null
var chain_type: String = ""

# Abstract role mapping for each environment
const ROLE_MAPS = {
    "factory": {
        "lever_pulled": "cause",
        "conveyor_moving": "mediator",
        "box_at_end": "effect1",
        "buzzer_on": "effect2"
    },
    "forest": {
        "wind_blowing": "cause",
        "tree_swaying": "mediator",
        "acorn_fallen": "effect1",
        "squirrel_running": "effect2"
    },
    "space": {
        "button_pressed": "cause",
        "airlock_cycling": "mediator",
        "pressure_equal": "effect1",
        "light_green": "effect2"
    }
}

func _find_world_references():
    super._find_world_references()

    # Detect chain system
    var factory = world_root.get_node_or_null("FactoryChain")
    var forest = world_root.get_node_or_null("ForestChain")
    var space = world_root.get_node_or_null("SpaceChain")

    if factory:
        chain_system = factory
        chain_type = "factory"
    elif forest:
        chain_system = forest
        chain_type = "forest"
    elif space:
        chain_system = space
        chain_type = "space"

    environment_name = chain_type
    print("[TransferBridge] Environment detected: ", chain_type)

func _capture_state() -> Dictionary:
    var state = super._capture_state()

    if chain_system and chain_system.has_method("get_causal_state"):
        var chain_state = chain_system.get_causal_state()
        for key in chain_state.keys():
            state[key] = chain_state[key]

    return state

func _get_current_action() -> Dictionary:
    var agent = world_root.get_node_or_null("AgentBody")
    if agent and agent.has_method("get_last_action"):
        return agent.get_last_action()
    return super._get_current_action()

func _compute_reward() -> float:
    if chain_system and chain_system.has_method("get_reward"):
        return chain_system.get_reward()
    return super._compute_reward()

func _capture_and_send_transition():
    super._capture_and_send_transition()

    # Also send abstract state for transfer learning
    if not current_state.is_empty():
        _send_abstract_state()

func _send_abstract_state():
    """Map concrete variables to abstract causal roles and send."""
    var role_map = ROLE_MAPS.get(chain_type, {})
    var abstract_state = {}

    for concrete_var in current_state.keys():
        if concrete_var in role_map:
            abstract_state[role_map[concrete_var]] = current_state[concrete_var]
        else:
            abstract_state[concrete_var] = current_state[concrete_var]

    _broadcast_json({
        "type": "abstract_state",
        "environment": chain_type,
        "abstract_state": abstract_state,
        "role_map": role_map,
        "t": Time.get_unix_time_from_system()
    })

func _handle_command(cmd: Variant):
    var cmd_type = cmd.get("type", "") if cmd is Dictionary else ""

    match cmd_type:
        "request_transfer_graph":
            _send_transfer_graph()
        "inject_abstract_edge":
            _handle_abstract_edge(cmd)
        _:
            super._handle_command(cmd)

func _send_transfer_graph():
    """Send the abstract causal graph for transfer visualization."""
    _broadcast_json({
        "type": "transfer_graph",
        "environment": chain_type,
        "role_map": ROLE_MAPS.get(chain_type, {}),
        "abstract_edges": [
            {"from": "cause", "to": "mediator", "w": 1.0},
            {"from": "mediator", "to": "effect1", "w": 1.0},
            {"from": "effect1", "to": "effect2", "w": 1.0}
        ]
    })

func _handle_abstract_edge(cmd: Dictionary):
    """Handle an abstract edge injection from Python (transferred knowledge)."""
    var abstract_from = cmd.get("abstract_from", "")
    var abstract_to = cmd.get("abstract_to", "")
    var strength = cmd.get("strength", 1.0)

    # Map abstract roles back to concrete variables for this environment
    var role_map = ROLE_MAPS.get(chain_type, {})
    var concrete_from = ""
    var concrete_to = ""

    for cvar, role in role_map.items():
        if role == abstract_from:
            concrete_from = cvar
        if role == abstract_to:
            concrete_to = cvar

    if concrete_from and concrete_to:
        send_human_correction(concrete_from, concrete_to, strength)
        print("[TransferBridge] Transferred abstract edge ", abstract_from, "→", abstract_to,
              " to concrete: ", concrete_from, "→", concrete_to)

func _reset_environment():
    super._reset_environment()
    if chain_system and chain_system.has_method("reset_state"):
        chain_system.reset_state()
