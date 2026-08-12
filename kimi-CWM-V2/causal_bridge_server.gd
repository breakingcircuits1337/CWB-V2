extends Node
class_name CausalBridgeServer

# ============================================
# CAUSAL WORLD MODEL — GODOT BRIDGE SERVER
# Connects Godot physics env ↔ Python causal core
# Protocol: WebSocket JSON over localhost:8080
# ============================================

@export var port: int = 8080
@export var tick_rate: float = 10.0  # State snapshots per second
@export var max_peers: int = 1

var tcp_server: TCPServer
var peers: Array[WebSocketPeer] = []
var tick_timer: float = 0.0

# State tracking
var current_state: Dictionary = {}
var last_action: Dictionary = {}
var last_state: Dictionary = {}
var episode_reward: float = 0.0
var step_count: int = 0

# Prediction ghosts (visualization)
var ghost_objects: Dictionary = {}  # var_name -> MeshInstance3D
var prediction_confidence: Dictionary = {}

# External action injection (from Python or UI)
var external_action_queue: Array[Dictionary] = []
var human_override: bool = false

# Node references (set in _ready or found automatically)
var agent_body: CharacterBody3D
var tracked_objects: Array[Node3D] = []
var world_root: Node3D

# Signals
signal state_received(state: Dictionary)
signal action_injected(action: Dictionary)
signal prediction_received(prediction: Dictionary)
signal causal_graph_received(edges: Array)
signal human_correction_sent(correction: Dictionary)

func _ready():
    _find_world_references()
    _init_tcp_server()
    _init_ghost_system()
    print("[CausalBridge] Server starting on port ", port)

func _find_world_references():
    """Auto-find key nodes in the scene tree."""
    world_root = get_tree().current_scene

    # Find agent by group or name
    var agents = get_tree().get_nodes_in_group("agent")
    if agents.size() > 0:
        agent_body = agents[0] as CharacterBody3D
    else:
        agent_body = world_root.get_node_or_null("AgentBody")

    # Find tracked objects
    tracked_objects = get_tree().get_nodes_in_group("causal_trackable")

    print("[CausalBridge] Agent: ", agent_body)
    print("[CausalBridge] Tracked objects: ", tracked_objects.size())

func _init_tcp_server():
    tcp_server = TCPServer.new()
    var err = tcp_server.listen(port)
    if err != OK:
        push_error("[CausalBridge] Failed to bind to port " + str(port))
    else:
        print("[CausalBridge] Listening on port ", port)

func _init_ghost_system():
    """Create ghost meshes for prediction visualization."""
    var ghost_parent = Node3D.new()
    ghost_parent.name = "PredictionGhosts"
    world_root.add_child(ghost_parent)

    for obj in tracked_objects:
        var ghost = MeshInstance3D.new()
        ghost.name = "Ghost_" + obj.name

        # Clone mesh if available
        if obj is MeshInstance3D:
            ghost.mesh = obj.mesh
        else:
            ghost.mesh = BoxMesh.new()

        var mat = StandardMaterial3D.new()
        mat.albedo_color = Color(0.2, 0.7, 1.0, 0.35)
        mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
        mat.cull_mode = BaseMaterial3D.CULL_DISABLED
        mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
        ghost.material_override = mat
        ghost.visible = false

        ghost_parent.add_child(ghost)
        ghost_objects[obj.name] = ghost

func _process(delta: float):
    _poll_websocket()
    _handle_tick(delta)
    _update_ghosts(delta)

func _poll_websocket():
    """Accept new connections and poll existing peers."""
    while tcp_server != null and tcp_server.is_connection_available():
        var conn = tcp_server.take_connection()
        if peers.size() >= max_peers:
            conn.disconnect_from_host()
            continue
        var ws = WebSocketPeer.new()
        var err = ws.accept_stream(conn)
        if err == OK:
            peers.append(ws)
            print("[CausalBridge] Python causal core connected (peer ", peers.size(), ")")
            _broadcast_json({"type": "handshake", "godot_version": "4.x", "scene": world_root.name})

    # Poll and receive
    for i in range(peers.size() - 1, -1, -1):
        var peer = peers[i]
        peer.poll()

        var state = peer.get_ready_state()
        if state == WebSocketPeer.STATE_CLOSED:
            print("[CausalBridge] Peer disconnected")
            peers.remove_at(i)
            continue

        while peer.get_available_packets() > 0:
            var pkt = peer.get_packet().get_string_from_utf8()
            _handle_command(JSON.parse_string(pkt))

func _handle_tick(delta: float):
    """Capture state and send to Python at tick_rate."""
    tick_timer += delta
    var tick_interval = 1.0 / tick_rate

    if tick_timer >= tick_interval:
        tick_timer -= tick_interval
        _capture_and_send_transition()

func _capture_and_send_transition():
    """Snapshot world state, compute reward, and broadcast."""
    if agent_body == null:
        return

    last_state = current_state.duplicate()
    current_state = _capture_state()

    var action = _get_current_action()
    var reward = _compute_reward()

    if not last_state.is_empty():
        var transition = {
            "type": "transition",
            "episode": 0,
            "step": step_count,
            "s": last_state,
            "a": last_action,
            "s_next": current_state,
            "r": reward,
            "t": Time.get_unix_time_from_system(),
            "done": false
        }
        _broadcast_json(transition)
        step_count += 1
        episode_reward += reward

    last_action = action

func _capture_state() -> Dictionary:
    """Factorized state extraction from Godot scene."""
    var state = {}

    # Agent state
    if agent_body != null:
        state["agent_x"] = snappedf(agent_body.global_position.x, 0.01)
        state["agent_z"] = snappedf(agent_body.global_position.z, 0.01)
        state["agent_vel"] = snappedf(agent_body.velocity.length(), 0.01)
        state["agent_on_floor"] = agent_body.is_on_floor()

    # Tracked objects
    for obj in tracked_objects:
        var prefix = obj.name.to_lower()
        if obj is RigidBody3D or obj is StaticBody3D or obj is AnimatableBody3D:
            state[prefix + "_x"] = snappedf(obj.global_position.x, 0.01)
            state[prefix + "_z"] = snappedf(obj.global_position.z, 0.01)

        # Check for custom state properties (exported bools, etc.)
        if obj.has_method("get_causal_state"):
            var obj_state = obj.get_causal_state()
            for key in obj_state.keys():
                state[prefix + "_" + key] = obj_state[key]

    return state

func _get_current_action() -> Dictionary:
    """Read current action from agent input or external injection."""
    var action = {
        "move_x": 0.0,
        "move_z": 0.0,
        "interact": false
    }

    # Check for external/human override
    if human_override and external_action_queue.size() > 0:
        action = external_action_queue.pop_front()
        human_override = false
        return action

    # Read from agent controller if available
    if agent_body != null and agent_body.has_method("get_last_action"):
        action = agent_body.get_last_action()

    return action

func _compute_reward() -> float:
    """Compute dense reward signal for causal learning."""
    var reward = 0.0

    # Proximity to goal (if goal marker exists)
    var goal = world_root.get_node_or_null("GoalMarker")
    if goal != null and agent_body != null:
        var dist = agent_body.global_position.distance_to(goal.global_position)
        reward += max(0.0, 10.0 - dist) * 0.1

    # Button press bonus
    var button = world_root.get_node_or_null("Button")
    if button != null and button.has_method("is_pressed") and button.is_pressed():
        reward += 1.0

    # Door open bonus
    var door = world_root.get_node_or_null("Door")
    if door != null and door.has_method("is_open") and door.is_open():
        reward += 5.0

    return snappedf(reward, 0.01)

func _handle_command(cmd: Variant):
    """Handle incoming commands from Python causal core."""
    if cmd == null or typeof(cmd) != TYPE_DICTIONARY:
        return

    var cmd_type = cmd.get("type", "")

    match cmd_type:
        "prediction":
            _handle_prediction(cmd)
        "causal_graph":
            _handle_causal_graph(cmd)
        "action":
            _handle_action_command(cmd)
        "counterfactual_result":
            _handle_counterfactual(cmd)
        "request_state":
            _broadcast_json({"type": "state_snapshot", "state": current_state})
        "reset":
            _reset_environment()
        _:
            print("[CausalBridge] Unknown command type: ", cmd_type)

func _handle_prediction(cmd: Dictionary):
    """Visualize predicted next state as ghost objects."""
    prediction_received.emit(cmd)

    for key in cmd.keys():
        if key == "type" or key == "confidence":
            continue

        # Parse variable name to find object
        # e.g., "box_x" -> object "Box", property "x"
        for obj_name in ghost_objects.keys():
            if key.begins_with(obj_name.to_lower() + "_"):
                var suffix = key.substr(obj_name.length() + 1)
                var ghost = ghost_objects[obj_name]

                if suffix == "x":
                    ghost.global_position.x = cmd[key]
                elif suffix == "z":
                    ghost.global_position.z = cmd[key]

                ghost.visible = true
                prediction_confidence[obj_name] = cmd.get("confidence", 0.5)

                # Fade ghost based on confidence
                var mat = ghost.material_override as StandardMaterial3D
                if mat:
                    var col = mat.albedo_color
                    col.a = prediction_confidence[obj_name] * 0.5
                    mat.albedo_color = col

func _handle_causal_graph(cmd: Dictionary):
    """Forward causal graph to UI/viewer."""
    causal_graph_received.emit(cmd.get("edges", []))

    # Also emit as Godot signal for in-engine visualization
    get_tree().call_group("causal_viewer", "update_graph", cmd.get("edges", []))

func _handle_action_command(cmd: Dictionary):
    """Inject action from model into the agent."""
    var action = cmd.get("action", {})
    external_action_queue.append(action)
    human_override = true
    action_injected.emit(action)

    # Notify agent
    get_tree().call_group("agent", "set_external_action", action)
    print("[CausalBridge] Action injected: ", action)

func _handle_counterfactual(cmd: Dictionary):
    """Display counterfactual result in-world or to UI."""
    var result = cmd.get("result", {})
    print("[CausalBridge] Counterfactual result: ", result)

    # Spawn floating text or update UI
    get_tree().call_group("causal_viewer", "show_counterfactual", result)

func _update_ghosts(delta: float):
    """Fade out old predictions."""
    for obj_name in ghost_objects.keys():
        var ghost = ghost_objects[obj_name]
        if ghost.visible:
            prediction_confidence[obj_name] -= delta * 0.3
            if prediction_confidence[obj_name] <= 0:
                ghost.visible = false
            else:
                var mat = ghost.material_override as StandardMaterial3D
                if mat:
                    var col = mat.albedo_color
                    col.a = prediction_confidence[obj_name] * 0.5
                    mat.albedo_color = col

func _broadcast_json(data: Dictionary):
    """Send JSON to all connected Python peers."""
    var json_str = JSON.stringify(data)
    for peer in peers:
        if peer.get_ready_state() == WebSocketPeer.STATE_OPEN:
            peer.send_text(json_str)

func _reset_environment():
    """Reset the Godot scene for a new episode."""
    step_count = 0
    episode_reward = 0.0
    last_state.clear()
    current_state.clear()
    external_action_queue.clear()

    # Reset agent position
    if agent_body != null:
        var spawn = world_root.get_node_or_null("SpawnPoint")
        if spawn:
            agent_body.global_position = spawn.global_position
        agent_body.velocity = Vector3.ZERO

    # Reset objects
    for obj in tracked_objects:
        if obj.has_method("reset_state"):
            obj.reset_state()

    print("[CausalBridge] Environment reset")

# ============================================
# PUBLIC API — Call these from your game logic
# ============================================

func send_human_correction(from_var: String, to_var: String, strength: float):
    """Send a human-injected causal edge to Python."""
    var correction = {
        "type": "human_correction",
        "from_var": from_var,
        "to_var": to_var,
        "strength": strength,
        "timestamp": Time.get_unix_time_from_system()
    }
    _broadcast_json(correction)
    human_correction_sent.emit(correction)
    print("[CausalBridge] Human correction sent: ", from_var, " -> ", to_var)

func query_counterfactual(s: Dictionary, a_actual: Dictionary, a_cf: Dictionary):
    """Request a counterfactual prediction from the model."""
    _broadcast_json({
        "type": "query_counterfactual",
        "s": s,
        "a_actual": a_actual,
        "a_counterfactual": a_cf
    })

func request_training_status():
    """Ask Python for current loss/accuracy metrics."""
    _broadcast_json({"type": "request_status"})

func set_human_override(enabled: bool):
    """Enable/disable human action override mode."""
    human_override = enabled
