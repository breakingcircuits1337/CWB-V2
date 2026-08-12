extends Node3D
class_name ThermalSystem

# ============================================
# LEVEL 8: THERMAL FEEDBACK LOOP
# Core physics: room_temp <-> heater_output
# The causal graph is cyclic when collapsed, but acyclic at lag-1
# ============================================

@export_group("Thermal Parameters")
@export var target_temp: float = 25.0
@export var heater_power: float = 2.5       # °C per second at 100% output
@export var ambient_loss_rate: float = 0.4  # Base heat loss to environment
@export var ambient_temp: float = 15.0      # Outside temperature
@export var thermostat_hysteresis: float = 0.8
@export var noise_amplitude: float = 0.15

@export_group("Visual")
@export var heater_glow_color: Color = Color(1.0, 0.2, 0.05, 1.0)
@export var cool_color: Color = Color(0.1, 0.4, 0.9, 1.0)

# Runtime state
var room_temp: float = 18.0
var heater_output: float = 0.0  # 0.0 – 1.0 (fractional power)
var energy_used: float = 0.0
var agent_changed_target: bool = false
var consecutive_on_target: float = 0.0
var episode_reward: float = 0.0

# Causal tracking for discovery
var temp_history: Array[float] = []
var heater_history: Array[float] = []
var max_history: int = 10

# Node refs
@onready var heater_mesh: MeshInstance3D = $Heater/MeshInstance3D
@onready var heater_particles: CPUParticles3D = $Heater/HeaterParticles
@onready var temp_display: Label3D = $TempDisplay
@onready var target_display: Label3D = $TargetDisplay
@onready var thermostat_visual: MeshInstance3D = $ThermostatVisual
@onready var room_zone: Area3D = $RoomZone

func _ready():
    _update_visuals()
    print("[ThermalSystem] Feedback loop initialized. Target: ", target_temp, "°C")

func _process(delta):
    # === THERMOSTAT LOGIC (The feedback controller) ===
    var temp_error = target_temp - room_temp

    # Proportional control with hysteresis
    if abs(temp_error) > thermostat_hysteresis:
        heater_output = clampf(temp_error / 8.0, 0.0, 1.0)
    else:
        # Within deadband: maintain current or slowly reduce
        heater_output = clampf(heater_output * 0.95, 0.0, 0.3)

    # === PHYSICS ===
    # Heating from heater
    var heating = heater_output * heater_power * delta

    # Ambient loss (Newton's law of cooling)
    var temp_diff = room_temp - ambient_temp
    var loss = ambient_loss_rate * (temp_diff / 10.0) * delta

    # Stochastic noise (unobserved confounders: drafts, sun through window, etc.)
    var noise = randf_range(-noise_amplitude, noise_amplitude) * delta

    room_temp += heating - loss + noise
    energy_used += heater_output * delta

    # === REWARD COMPUTATION ===
    var reward = _compute_reward(delta)
    episode_reward += reward

    # === CAUSAL HISTORY (for time-lagged discovery) ===
    temp_history.append(room_temp)
    heater_history.append(heater_output)
    if temp_history.size() > max_history:
        temp_history.pop_front()
        heater_history.pop_front()

    # === VISUALS ===
    _update_visuals()

    # Reset per-frame flags
    agent_changed_target = false

func _compute_reward(delta: float) -> float:
    var reward = 0.0
    var temp_error = abs(room_temp - target_temp)

    # Dense reward: closeness to target
    if temp_error < 1.0:
        reward += 0.1 * delta  # Within 1 degree: small positive
        consecutive_on_target += delta
    else:
        consecutive_on_target = 0.0
        reward -= temp_error * 0.02 * delta  # Penalty for being far

    # Efficiency penalty: discourage running heater at 100% constantly
    reward -= heater_output * 0.05 * delta

    # Bonus for sustained target maintenance
    if consecutive_on_target >= 10.0:
        reward += 10.0
        consecutive_on_target = 0.0  # Reset to allow re-earning
        print("[ThermalSystem] Sustained target bonus! +10.0")

    # Overheating penalty
    if room_temp > target_temp + 5.0:
        reward -= 5.0 * delta

    return snappedf(reward, 3)

func _update_visuals():
    # Heater glow based on output
    var mat = heater_mesh.material_override
    if mat == null:
        mat = StandardMaterial3D.new()
        heater_mesh.material_override = mat

    var glow = heater_glow_color.lerp(Color(0.2, 0.2, 0.2, 1.0), 1.0 - heater_output)
    mat.albedo_color = glow
    mat.emission_enabled = heater_output > 0.1
    mat.emission = glow * heater_output
    mat.emission_energy_multiplier = heater_output * 2.0

    # Particles
    heater_particles.emitting = heater_output > 0.05
    heater_particles.amount = int(10 + heater_output * 90)

    # Temperature display
    temp_display.text = "%.1f°C" % room_temp
    var temp_color = cool_color.lerp(Color(1, 0.2, 0.1, 1), clampf((room_temp - ambient_temp) / 20.0, 0.0, 1.0))
    temp_display.modulate = temp_color

    # Target display
    target_display.text = "Target: %.1f°C" % target_temp

    # Thermostat visual: color shows if temp is above/below target
    var tmat = thermostat_visual.material_override
    if tmat == null:
        tmat = StandardMaterial3D.new()
        thermostat_visual.material_override = tmat
    if room_temp < target_temp - thermostat_hysteresis:
        tmat.albedo_color = Color(0.9, 0.3, 0.1, 1.0)  # Red: heating needed
    elif room_temp > target_temp + thermostat_hysteresis:
        tmat.albedo_color = Color(0.1, 0.5, 0.9, 1.0)  # Blue: cooling
    else:
        tmat.albedo_color = Color(0.2, 0.9, 0.3, 1.0)  # Green: on target

func set_target(new_target: float):
    """Agent calls this to change thermostat target."""
    target_temp = clampf(new_target, 10.0, 40.0)
    agent_changed_target = true
    print("[ThermalSystem] Target changed to ", target_temp, "°C")

func adjust_target(delta: float):
    set_target(target_temp + delta)

# ============================================
# CAUSAL STATE INTERFACE
# ============================================

func get_causal_state() -> Dictionary:
    """Returns factorized state for the causal model."""
    return {
        "room_temp": snappedf(room_temp, 0.1),
        "heater_output": snappedf(heater_output, 2),
        "thermostat_target": snappedf(target_temp, 0.1),
        "agent_set_target": agent_changed_target,
        "ambient_loss": snappedf(ambient_loss_rate * (room_temp - ambient_temp) / 10.0, 2),
        "energy_used": snappedf(energy_used, 1)
    }

func get_lagged_state(lag: int) -> Dictionary:
    """Get state from 'lag' steps ago. Used for time-lagged causal discovery."""
    var idx = temp_history.size() - 1 - lag
    if idx < 0:
        return get_causal_state()  # Not enough history

    return {
        "room_temp": snappedf(temp_history[idx], 0.1),
        "heater_output": snappedf(heater_history[idx], 2)
    }

func reset_state():
    room_temp = 18.0
    heater_output = 0.0
    energy_used = 0.0
    target_temp = 25.0
    agent_changed_target = false
    consecutive_on_target = 0.0
    episode_reward = 0.0
    temp_history.clear()
    heater_history.clear()
    _update_visuals()
    print("[ThermalSystem] Reset complete")

func get_reward() -> float:
    return episode_reward

func is_on_target() -> bool:
    return abs(room_temp - target_temp) < 1.0
