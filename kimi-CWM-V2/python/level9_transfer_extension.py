#!/usr/bin/env python3
"""
================================================================================
LEVEL 9 EXTENSION: ABSTRACT CAUSAL GRAPH TRANSFER
Enables the model to transfer learned causal structure across environments
with different variable names and aesthetics but identical underlying structure.
================================================================================
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

from causal_core import CausalDiscoveryEngine, CausalWorldModelNetwork, CausalWorldModel


class AbstractCausalGraph:
    """
    Represents causal structure independent of variable names or environment.

    Abstract roles: cause, mediator, effect1, effect2, ...
    Each environment maps its concrete variables to these abstract roles.
    The model learns edges between abstract roles, then transfers them.
    """

    # Standard abstract causal chain for Level 9
    ABSTRACT_ROLES = ["cause", "mediator", "effect1", "effect2"]

    def __init__(self):
        # Abstract edges: {abstract_to: [(abstract_from, weight, confidence), ...]}
        self.abstract_edges = defaultdict(list)

        # Environment registrations: {env_name: {concrete_var: abstract_role}}
        self.env_mappings = {}

        # Transfer history
        self.transfer_log = []

        # Role embeddings (learned representations of each abstract role)
        self.role_embeddings = {
            role: np.random.randn(8) * 0.1
            for role in self.ABSTRACT_ROLES
        }

    def register_environment(self, env_name: str, role_map: Dict[str, str]):
        """
        Register an environment's variable-to-role mapping.

        Args:
            env_name: e.g., "factory", "forest", "space"
            role_map: {concrete_var: abstract_role}
        """
        self.env_mappings[env_name] = role_map
        print(f"[AbstractGraph] Registered {env_name}: {role_map}")

    def learn_from_concrete(self, env_name: str, concrete_edges: List[Dict]):
        """
        Convert concrete discovered edges to abstract edges.

        Args:
            env_name: Source environment name
            concrete_edges: List of {from, to, w, type} from CausalDiscoveryEngine
        """
        if env_name not in self.env_mappings:
            print(f"[AbstractGraph] WARNING: {env_name} not registered!")
            return

        mapping = self.env_mappings[env_name]
        inverse_map = {v: k for k, v in mapping.items()}

        for edge in concrete_edges:
            concrete_from = edge["from"]
            concrete_to = edge["to"]
            weight = edge.get("w", 0.0)

            # Map to abstract roles
            abstract_from = mapping.get(concrete_from)
            abstract_to = mapping.get(concrete_to)

            if abstract_from and abstract_to:
                # Store or update abstract edge
                existing = [e for e in self.abstract_edges[abstract_to]
                           if e[0] == abstract_from]
                if existing:
                    # Update with moving average
                    idx = self.abstract_edges[abstract_to].index(existing[0])
                    old_w = self.abstract_edges[abstract_to][idx][1]
                    new_w = old_w * 0.9 + weight * 0.1
                    self.abstract_edges[abstract_to][idx] = (abstract_from, new_w, 1.0)
                else:
                    self.abstract_edges[abstract_to].append((abstract_from, weight, 1.0))

                print(f"[AbstractGraph] Learned: {abstract_from} → {abstract_to} (w={weight:.3f})")

    def transfer_to(self, target_env: str) -> List[Dict]:
        """
        Transfer learned abstract edges to a target environment.

        Returns:
            List of concrete edges for the target environment
        """
        if target_env not in self.env_mappings:
            print(f"[AbstractGraph] Cannot transfer to unregistered env: {target_env}")
            return []

        target_mapping = self.env_mappings[target_env]
        transferred = []

        for abstract_to, parents in self.abstract_edges.items():
            concrete_to = None
            for cvar, role in target_mapping.items():
                if role == abstract_to:
                    concrete_to = cvar
                    break

            if not concrete_to:
                continue

            for abstract_from, weight, confidence in parents:
                concrete_from = None
                for cvar, role in target_mapping.items():
                    if role == abstract_from:
                        concrete_from = cvar
                        break

                if concrete_from:
                    transferred.append({
                        "from": concrete_from,
                        "to": concrete_to,
                        "w": round(weight, 3),
                        "type": "transferred",
                        "attn": round(weight, 3),
                        "confidence": round(confidence, 3)
                    })

        self.transfer_log.append({
            "target": target_env,
            "edges": transferred,
            "n_edges": len(transferred)
        })

        print(f"[AbstractGraph] Transferred {len(transferred)} edges to {target_env}")
        return transferred

    def get_abstract_edges_for_viz(self) -> List[Dict]:
        """Export abstract edges for visualization."""
        edges = []
        for abstract_to, parents in self.abstract_edges.items():
            for abstract_from, weight, confidence in parents:
                edges.append({
                    "from": abstract_from,
                    "to": abstract_to,
                    "w": round(weight, 3),
                    "type": "abstract",
                    "attn": round(weight, 3),
                    "confidence": round(confidence, 3)
                })
        return edges

    def compute_transfer_accuracy(self, target_env: str, 
                                   discovered_edges: List[Dict]) -> float:
        """
        Measure how well transferred edges match actually discovered edges.

        Returns:
            Accuracy score 0-100
        """
        if target_env not in self.env_mappings:
            return 0.0

        transferred = self.transfer_to(target_env)
        if not transferred:
            return 0.0

        # Create lookup from discovered edges
        discovered_set = set()
        for e in discovered_edges:
            discovered_set.add((e["from"], e["to"]))

        # Check overlap
        correct = 0
        for te in transferred:
            if (te["from"], te["to"]) in discovered_set:
                correct += 1

        accuracy = (correct / len(transferred)) * 100 if transferred else 0.0
        print(f"[AbstractGraph] Transfer accuracy for {target_env}: {accuracy:.1f}%")
        return accuracy


class TransferLearningManager:
    """
    Manages the transfer learning pipeline across environments.
    """

    def __init__(self, base_cwm: CausalWorldModel):
        self.base = base_cwm
        self.abstract_graph = AbstractCausalGraph()
        self.current_env = ""
        self.env_sequence = ["factory", "forest", "space"]
        self.env_index = 0
        self.transfer_phase = False  # True when in cold-start transfer

        # Track performance per environment
        self.env_performance = {env: {"accuracy": 0.0, "transitions": 0} 
                               for env in self.env_sequence}

    def on_environment_loaded(self, env_name: str, role_map: Dict[str, str]):
        """Called when Godot loads a new environment."""
        self.current_env = env_name
        self.abstract_graph.register_environment(env_name, role_map)

        # Check if we should transfer
        if env_name != self.env_sequence[0] and len(self.abstract_graph.abstract_edges) > 0:
            self.transfer_phase = True
            print(f"[TransferManager] Entering transfer phase for {env_name}")

            # Inject transferred edges as human priors
            transferred = self.abstract_graph.transfer_to(env_name)
            for edge in transferred:
                self.base.discovery.add_human_edge(
                    edge["from"], edge["to"], edge["w"]
                )

            # Update network structure
            self.base._update_network_structure(
                self.base.discovery.get_flattened_graph()
            )

            # Notify Godot
            asyncio.create_task(self.base._broadcast({
                "type": "transfer_injected",
                "environment": env_name,
                "edges": transferred
            }))

    def on_discovery_complete(self, env_name: str, concrete_edges: List[Dict]):
        """Called after causal discovery runs on current environment."""
        # Learn abstract structure from concrete edges
        self.abstract_graph.learn_from_concrete(env_name, concrete_edges)

        # If in transfer phase, measure accuracy
        if self.transfer_phase:
            accuracy = self.abstract_graph.compute_transfer_accuracy(
                env_name, concrete_edges
            )
            self.env_performance[env_name]["accuracy"] = accuracy

            if accuracy > 60.0:
                print(f"[TransferManager] Transfer successful! Accuracy: {accuracy:.1f}%")
                self.transfer_phase = False
            else:
                print(f"[TransferManager] Transfer needs refinement. Accuracy: {accuracy:.1f}%")

    def get_transfer_summary(self) -> Dict:
        """Get summary of transfer performance across all environments."""
        return {
            "abstract_edges": self.abstract_graph.get_abstract_edges_for_viz(),
            "env_performance": self.env_performance,
            "transfer_log": self.abstract_graph.transfer_log
        }


# Integration helper
async def handle_transfer_message(cwm, transfer_manager, data: Dict):
    """Process transfer-related messages from Godot."""
    msg_type = data.get("type", "")

    if msg_type == "abstract_state":
        env_name = data.get("environment", "")
        role_map = data.get("role_map", {})

        if env_name != transfer_manager.current_env:
            transfer_manager.on_environment_loaded(env_name, role_map)

    elif msg_type == "request_transfer_graph":
        summary = transfer_manager.get_transfer_summary()
        await cwm._broadcast({
            "type": "transfer_summary",
            **summary
        })
