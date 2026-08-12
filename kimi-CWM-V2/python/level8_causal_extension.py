#!/usr/bin/env python3
"""
================================================================================
LEVEL 8 EXTENSION: TIME-LAGGED CAUSAL DISCOVERY
Handles cyclic causality by treating time-lagged variables as distinct nodes.
This breaks the cycle: room_temp(t) -> heater(t+1) -> room_temp(t+2)
================================================================================
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from collections import deque

from causal_core import CausalDiscoveryEngine, CausalWorldModelNetwork, CausalWorldModelTrainer


class TimeLaggedDiscoveryEngine(CausalDiscoveryEngine):
    """
    Extends causal discovery to handle time-lagged (cyclic) relationships.

    Key insight: A cycle like room_temp <-> heater_output is actually:
        room_temp(t) -> heater_output(t+1)
        heater_output(t) -> room_temp(t+1)

    These are acyclic at the lagged level. We discover edges between 
    var_i(t-k) and var_j(t) for k = 1, 2, 3...
    """

    def __init__(self, state_vars: List[str], action_vars: List[str], max_lag: int = 3):
        super().__init__(state_vars, action_vars)
        self.max_lag = max_lag
        self.lagged_transitions = deque(maxlen=10000)

        # For each output variable, track which (lag, input_var) pairs are causal
        # Structure: {output_var: [(lag, input_var, weight), ...]}
        self.lagged_edges = {svar: [] for svar in state_vars}

    def add_lagged_transition(self, transition: Dict):
        """Store a transition with explicit time-lagged states."""
        self.lagged_transitions.append({
            "s_t": transition.get("s_t", {}),
            "s_t_minus_1": transition.get("s_t_minus_1", {}),
            "s_t_minus_2": transition.get("s_t_minus_2", {}),
            "a_t": transition.get("a_t", {}),
            "r": transition.get("r", 0.0)
        })

    def discover_lagged(self, min_samples: int = 500) -> Optional[Dict]:
        """
        Discover time-lagged causal edges.

        Returns:
            Dictionary mapping each state variable to its lagged parents:
            {output_var: [(lag, parent_var, weight), ...]}
        """
        if len(self.lagged_transitions) < min_samples:
            return None

        # For each output variable at time t, find best predictors at t-1, t-2, etc.
        for out_var in self.state_vars:
            out_idx = self.state_vars.index(out_var)

            for lag in range(1, self.max_lag + 1):
                best_parent = None
                best_score = 0.0

                # Check all potential parents at this lag
                for in_var in self.all_vars:
                    score = self._compute_lagged_mi(in_var, out_var, lag)
                    if score > best_score and score > 0.15:
                        best_score = score
                        best_parent = in_var

                if best_parent:
                    # Store or update edge
                    existing = [e for e in self.lagged_edges[out_var] 
                               if e[0] == lag and e[1] == best_parent]
                    if existing:
                        # Update weight
                        idx = self.lagged_edges[out_var].index(existing[0])
                        self.lagged_edges[out_var][idx] = (lag, best_parent, best_score)
                    else:
                        self.lagged_edges[out_var].append((lag, best_parent, best_score))

        # Clean up: keep only top-3 edges per output variable
        for out_var in self.state_vars:
            self.lagged_edges[out_var] = sorted(
                self.lagged_edges[out_var], 
                key=lambda x: x[2], 
                reverse=True
            )[:3]

        return self.lagged_edges

    def _compute_lagged_mi(self, in_var: str, out_var: str, lag: int) -> float:
        """Compute mutual information between in_var(t-lag) and out_var(t)."""
        in_vals = []
        out_vals = []

        for t in self.lagged_transitions:
            s_current = t["s_t"]

            if lag == 1:
                s_lagged = t["s_t_minus_1"]
            elif lag == 2:
                s_lagged = t.get("s_t_minus_2", t["s_t_minus_1"])
            else:
                continue

            if out_var in s_current and in_var in s_lagged:
                out_vals.append(float(s_current[out_var]))
                in_vals.append(float(s_lagged[in_var]))

        if len(in_vals) < 50:
            return 0.0

        # Normalized correlation as MI proxy
        in_arr = np.array(in_vals)
        out_arr = np.array(out_vals)

        if np.std(in_arr) < 1e-6 or np.std(out_arr) < 1e-6:
            return 0.0

        corr = abs(np.corrcoef(in_arr, out_arr)[0, 1])
        return float(corr)

    def get_lagged_edges_for_viz(self) -> List[Dict]:
        """Export lagged edges for visualization."""
        edges = []
        for out_var, parents in self.lagged_edges.items():
            for lag, parent, weight in parents:
                edges.append({
                    "from": f"{parent}(t-{lag})",
                    "to": f"{out_var}(t)",
                    "w": round(weight, 3),
                    "type": "lagged",
                    "attn": round(weight, 3),
                    "lag": lag
                })
        return edges

    def get_flattened_graph(self) -> np.ndarray:
        """
        Convert lagged edges back to a flat adjacency matrix for the neural network.
        The network will use history concatenation to represent lagged inputs.
        """
        n_input = len(self.all_vars)
        n_output = len(self.state_vars)
        graph = np.zeros((n_input, n_output))

        for out_idx, out_var in enumerate(self.state_vars):
            for lag, parent, weight in self.lagged_edges.get(out_var, []):
                if parent in self.all_vars:
                    in_idx = self.all_vars.index(parent)
                    # Accumulate weights across lags (simple approach)
                    graph[in_idx, out_idx] = max(graph[in_idx, out_idx], weight)

        return graph


class DynamicCausalNetwork(CausalWorldModelNetwork):
    """
    Extends the world model to accept time-lagged state history.
    This allows modeling cyclic causality as acyclic over time.
    """

    def __init__(self, state_vars: List[str], action_vars: List[str],
                 causal_graph: np.ndarray, hidden_dim: int = 64, history_len: int = 3):
        # The effective input size includes history
        self.history_len = history_len
        super().__init__(state_vars, action_vars, causal_graph, hidden_dim)

    def forward(self, s_history: torch.Tensor, a: torch.Tensor,
                causal_graph: Optional[np.ndarray] = None,
                return_attention: bool = False):
        """
        Args:
            s_history: (batch, history_len, n_state) — stacked past states
            a: (batch, n_action) — current action
        """
        batch_size = s_history.size(0)

        # Flatten history: (batch, history_len * n_state)
        s_flat = s_history.view(batch_size, -1)

        # For now, treat flattened history as "augmented state"
        # A more sophisticated approach would use a temporal encoder (GRU/Transformer)
        return super().forward(s_flat, a, causal_graph, return_attention)


# Integration into main CWM
class Level8CWM:
    """Mixin/Extension for CausalWorldModel to support Level 8."""

    def __init__(self, base_cwm):
        self.base = base_cwm
        self.lagged_discovery = TimeLaggedDiscoveryEngine(
            base_cwm.config.state_vars,
            base_cwm.config.action_vars,
            max_lag=3
        )
        self.state_history_buffer = deque(maxlen=10)

    async def handle_lagged_transition(self, data: Dict):
        """Process a lagged transition from Godot."""
        self.lagged_discovery.add_lagged_transition(data)

        # Periodic lagged discovery
        if len(self.lagged_discovery.lagged_transitions) % 200 == 0 and            len(self.lagged_discovery.lagged_transitions) >= 500:

            lagged_edges = self.lagged_discovery.discover_lagged()
            if lagged_edges:
                # Update network with flattened graph
                flat_graph = self.lagged_discovery.get_flattened_graph()
                self.base._update_network_structure(flat_graph)

                # Broadcast lagged graph to viewer
                await self.base._broadcast({
                    "type": "causal_graph",
                    "edges": self.lagged_discovery.get_lagged_edges_for_viz(),
                    "is_lagged": True
                })

                print("[Level8] Lagged causal graph updated")
                print("[Level8] Discovered edges:")
                for out_var, parents in lagged_edges.items():
                    for lag, parent, w in parents:
                        print(f"  {parent}(t-{lag}) -> {out_var}(t): {w:.3f}")
