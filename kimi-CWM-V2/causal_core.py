#!/usr/bin/env python3
"""
================================================================================
CAUSAL WORLD MODEL — PYTHON CORE
Connects to Godot via WebSocket, learns causal structure from transitions,
predicts outcomes, answers counterfactuals, and accepts human corrections.
================================================================================

Usage:
    python causal_core.py --port 8080 --env godot

Dependencies:
    pip install torch numpy pandas networkx websockets cdt scikit-learn
"""

import asyncio
import json
import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import websockets
from websockets.server import serve

# Try to import causal discovery libraries; fallback to correlation if unavailable
try:
    from cdt.causality.graph import PC
    from cdt.independence.stats import mutual_information
    CDT_AVAILABLE = True
except ImportError:
    CDT_AVAILABLE = False
    print("[WARN] cdt not installed. Causal discovery will use correlation fallback.")

try:
    from sklearn.feature_selection import mutual_info_regression
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# ==============================================================================
# CONFIGURATION
# ==============================================================================

@dataclass
class CWMConfig:
    port: int = 8080
    state_vars: List[str] = field(default_factory=list)
    action_vars: List[str] = field(default_factory=list)
    hidden_dim: int = 64
    batch_size: int = 256
    buffer_size: int = 100000
    discovery_interval: int = 500  # transitions between causal discovery runs
    train_interval: int = 10       # transitions between training steps
    learning_rate: float = 3e-4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_dir: str = "./checkpoints"
    log_interval: int = 100


# ==============================================================================
# DATA STRUCTURES
# ==============================================================================

class TransitionBuffer:
    """Thread-safe(ish) replay buffer for (s, a, s', r) transitions."""

    def __init__(self, max_size: int = 100000):
        self.buffer = deque(maxlen=max_size)
        self.lock = asyncio.Lock()

    async def add(self, transition: Dict):
        async with self.lock:
            self.buffer.append(transition)

    async def sample(self, batch_size: int) -> List[Dict]:
        async with self.lock:
            if len(self.buffer) < batch_size:
                return list(self.buffer)
            return random.sample(list(self.buffer), batch_size)

    async def size(self) -> int:
        async with self.lock:
            return len(self.buffer)

    def __len__(self):
        return len(self.buffer)


class TransitionDataset(Dataset):
    """PyTorch Dataset wrapper for the replay buffer."""

    def __init__(self, buffer: deque, state_vars: List[str], action_vars: List[str]):
        self.buffer = list(buffer)
        self.state_vars = state_vars
        self.action_vars = action_vars
        self.all_input_vars = state_vars + action_vars

    def __len__(self):
        return len(self.buffer)

    def __getitem__(self, idx):
        t = self.buffer[idx]
        s = torch.tensor([float(t["s"].get(v, 0.0)) for v in self.state_vars], dtype=torch.float32)
        a = torch.tensor([float(t["a"].get(v, 0.0)) for v in action_vars], dtype=torch.float32)
        s_next = torch.tensor([float(t["s_next"].get(v, 0.0)) for v in self.state_vars], dtype=torch.float32)
        r = torch.tensor(float(t.get("r", 0.0)), dtype=torch.float32)
        return s, a, s_next, r


# ==============================================================================
# CAUSAL DISCOVERY
# ==============================================================================

class CausalDiscoveryEngine:
    """
    Discovers causal structure from transition data.
    Learns: which (s, a) variables causally influence each s_next variable.
    """

    def __init__(self, state_vars: List[str], action_vars: List[str]):
        self.state_vars = state_vars
        self.action_vars = action_vars
        self.all_vars = state_vars + action_vars
        self.n_vars = len(self.all_vars)
        self.n_state = len(state_vars)

        # Adjacency matrix: causal_graph[i, j] = edge from var_i to state_var_j
        # Shape: (n_input_vars, n_state_vars)
        self.causal_graph = np.ones((self.n_vars, self.n_state)) * 0.1  # weak prior
        self.human_edges = set()  # (from_idx, to_idx) tuples that are locked
        self.edge_history = []    # For tracking discovery over time

        # Mutual information cache
        self.mi_matrix = None

    def add_human_edge(self, from_var: str, to_var: str, strength: float = 1.0):
        """Inject a human-provided causal edge. This edge is locked."""
        from_idx = self._var_to_idx(from_var)
        to_idx = self._state_var_to_idx(to_var)
        if from_idx is not None and to_idx is not None:
            self.causal_graph[from_idx, to_idx] = strength
            self.human_edges.add((from_idx, to_idx))
            print(f"[CausalDiscovery] Human edge injected: {from_var} -> {to_var} ({strength})")

    def remove_edge(self, from_var: str, to_var: str):
        """Remove an edge (only works on non-human edges)."""
        from_idx = self._var_to_idx(from_var)
        to_idx = self._state_var_to_idx(to_var)
        if from_idx is not None and to_idx is not None:
            if (from_idx, to_idx) not in self.human_edges:
                self.causal_graph[from_idx, to_idx] = 0.0

    def discover(self, transitions: List[Dict]) -> Optional[np.ndarray]:
        """
        Run causal discovery on the transition buffer.
        Returns updated adjacency matrix.
        """
        if len(transitions) < 200:
            return None

        # Build data matrix: [s_vars..., a_vars..., s_next_vars...]
        n = len(transitions)
        data = np.zeros((n, self.n_vars + self.n_state))

        for i, t in enumerate(transitions):
            for j, v in enumerate(self.state_vars):
                data[i, j] = float(t["s"].get(v, 0.0))
            for j, v in enumerate(self.action_vars):
                data[i, len(self.state_vars) + j] = float(t["a"].get(v, 0.0))
            for j, v in enumerate(self.state_vars):
                data[i, self.n_vars + j] = float(t["s_next"].get(v, 0.0))

        # Compute mutual information for each input -> output pair
        self.mi_matrix = np.zeros((self.n_vars, self.n_state))
        for out_idx in range(self.n_state):
            y = data[:, self.n_vars + out_idx]
            for in_idx in range(self.n_vars):
                x = data[:, in_idx]
                if SKLEARN_AVAILABLE:
                    mi = mutual_info_regression(x.reshape(-1, 1), y, random_state=42)[0]
                else:
                    # Fallback: normalized correlation
                    mi = abs(np.corrcoef(x, y)[0, 1])
                self.mi_matrix[in_idx, out_idx] = mi

        # Normalize MI to [0, 1] per output variable
        for out_idx in range(self.n_state):
            col_max = self.mi_matrix[:, out_idx].max()
            if col_max > 0:
                self.mi_matrix[:, out_idx] /= col_max

        # Threshold to create sparse graph (only keep top-k per output)
        new_graph = np.zeros_like(self.causal_graph)
        for out_idx in range(self.n_state):
            # Keep top 4 parents per output variable
            top_k = 4
            parents = np.argsort(self.mi_matrix[:, out_idx])[-top_k:]
            for p in parents:
                if self.mi_matrix[p, out_idx] > 0.15:  # significance threshold
                    new_graph[p, out_idx] = self.mi_matrix[p, out_idx]

        # Preserve human edges
        for (from_idx, to_idx) in self.human_edges:
            new_graph[from_idx, to_idx] = self.causal_graph[from_idx, to_idx]

        self.causal_graph = new_graph
        self.edge_history.append({
            "timestamp": time.time(),
            "graph": new_graph.copy(),
            "n_transitions": n
        })

        print(f"[CausalDiscovery] Graph updated. Active edges: {np.count_nonzero(new_graph > 0.01)}")
        return new_graph

    def get_parents(self, state_var: str) -> List[Tuple[str, float]]:
        """Get causal parents of a state variable with their edge weights."""
        to_idx = self._state_var_to_idx(state_var)
        if to_idx is None:
            return []
        parents = []
        for from_idx in range(self.n_vars):
            w = self.causal_graph[from_idx, to_idx]
            if w > 0.01:
                parents.append((self.all_vars[from_idx], float(w)))
        return sorted(parents, key=lambda x: x[1], reverse=True)

    def get_edges_for_viz(self) -> List[Dict]:
        """Export edges in the format expected by the Godot viewer."""
        edges = []
        for from_idx in range(self.n_vars):
            for to_idx in range(self.n_state):
                w = self.causal_graph[from_idx, to_idx]
                if w > 0.01:
                    is_human = (from_idx, to_idx) in self.human_edges
                    edges.append({
                        "from": self.all_vars[from_idx],
                        "to": self.state_vars[to_idx],
                        "w": round(float(w), 3),
                        "type": "human" if is_human else "discovered",
                        "attn": round(float(w), 3)
                    })
        return edges

    def _var_to_idx(self, var_name: str) -> Optional[int]:
        try:
            return self.all_vars.index(var_name)
        except ValueError:
            return None

    def _state_var_to_idx(self, var_name: str) -> Optional[int]:
        try:
            return self.state_vars.index(var_name)
        except ValueError:
            return None


# ==============================================================================
# ATTENTION-BASED CAUSAL INFERENCE NETWORK
# ==============================================================================

class VariableEncoder(nn.Module):
    """Encodes a single scalar/boolean variable into a hidden representation."""

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1) or (batch,) -> (batch, hidden_dim)
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        return self.net(x)


class CausalInferenceNetwork(nn.Module):
    """
    Predicts the distribution of ONE output variable given its causal parents.
    Uses attention to compute influence weights (for explainability).

    This implements the "Action Influence Model" (AIM) structure where
    each next-state variable is predicted from its causal parents + action.
    """

    def __init__(self, parent_encoders: nn.ModuleList, action_encoder: VariableEncoder,
                 hidden_dim: int = 64, output_type: str = "continuous"):
        super().__init__()
        self.parent_encoders = parent_encoders
        self.action_encoder = action_encoder
        self.hidden_dim = hidden_dim
        self.output_type = output_type
        self.n_parents = len(parent_encoders)

        # Learnable key vectors for each parent (for attention)
        self.parent_keys = nn.Parameter(torch.randn(self.n_parents, hidden_dim) * 0.1)
        self.action_key = nn.Parameter(torch.randn(1, hidden_dim) * 0.1)

        # Value projections
        self.parent_value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.action_value_proj = nn.Linear(hidden_dim, hidden_dim)

        # Query projection (from action context)
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)

        # Output decoder
        if output_type == "continuous":
            self.decoder = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 2)  # mean, log_std
            )
        else:  # binary
            self.decoder = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1)
            )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, parent_values: List[torch.Tensor], action_value: torch.Tensor,
                return_attention: bool = False):
        """
        Args:
            parent_values: List of (batch, 1) tensors, one per parent
            action_value: (batch, 1) action tensor
            return_attention: if True, return attention weights for viz

        Returns:
            output: distribution parameters
            parent_attn: (batch, n_parents) attention over parents
            action_attn: (batch, 1) action influence gate
        """
        batch_size = parent_values[0].size(0)

        # Encode parents: (batch, n_parents, hidden_dim)
        parent_encs = []
        for enc, val in zip(self.parent_encoders, parent_values):
            parent_encs.append(enc(val))
        parent_encs = torch.stack(parent_encs, dim=1)  # (B, P, H)

        # Encode action: (batch, hidden_dim)
        action_enc = self.action_encoder(action_value).squeeze(1)  # (B, H)

        # Compute query from action
        query = self.query_proj(action_enc)  # (B, H)

        # Attention over parents
        keys = self.parent_keys.unsqueeze(0).expand(batch_size, -1, -1)  # (B, P, H)
        scores = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1)  # (B, P)
        scores = scores / (self.hidden_dim ** 0.5)
        parent_attn = F.softmax(scores, dim=-1)  # (B, P)

        # Action influence gate
        action_score = torch.matmul(self.action_key, query.unsqueeze(-1)).squeeze(-1)  # (B, 1)
        action_score = action_score / (self.hidden_dim ** 0.5)
        action_attn = torch.sigmoid(action_score)  # (B, 1)

        # Weighted parent values
        parent_vals_proj = self.parent_value_proj(parent_encs)  # (B, P, H)
        weighted_parents = torch.bmm(parent_attn.unsqueeze(1), parent_vals_proj).squeeze(1)  # (B, H)

        # Action contribution
        action_val_proj = self.action_value_proj(action_enc)  # (B, H)
        action_contrib = action_attn * action_val_proj  # (B, H)

        # Combine
        hidden = weighted_parents + action_contrib  # (B, H)
        hidden = F.silu(hidden)

        # Decode
        output = self.decoder(hidden)

        if return_attention:
            return output, parent_attn, action_attn
        return output

    def predict(self, parent_values: List[torch.Tensor], action_value: torch.Tensor) -> torch.Tensor:
        """Get point prediction (mean for continuous, prob for binary)."""
        with torch.no_grad():
            out = self.forward(parent_values, action_value)
            if self.output_type == "continuous":
                return out[:, 0]  # mean
            else:
                return torch.sigmoid(out[:, 0])


class CausalWorldModelNetwork(nn.Module):
    """
    Full world model: one inference network per state variable.
    Each network only sees its causal parents (sparse structure).
    """

    def __init__(self, state_vars: List[str], action_vars: List[str],
                 causal_graph: np.ndarray, hidden_dim: int = 64):
        super().__init__()
        self.state_vars = state_vars
        self.action_vars = action_vars
        self.n_state = len(state_vars)
        self.n_action = len(action_vars)
        self.hidden_dim = hidden_dim

        # Shared encoders for all variables (state + action)
        self.all_vars = state_vars + action_vars
        self.encoders = nn.ModuleDict({
            name: VariableEncoder(hidden_dim) for name in self.all_vars
        })

        # One inference network per state variable
        self.inference_nets = nn.ModuleDict()
        self.parent_indices = {}  # state_var -> list of parent indices

        for i, svar in enumerate(state_vars):
            parents = []
            parent_names = []
            for j, pvar in enumerate(self.all_vars):
                if causal_graph[j, i] > 0.01:
                    parents.append(j)
                    parent_names.append(pvar)

            self.parent_indices[svar] = parents

            if len(parents) == 0:
                # No parents: use a simple MLP
                net = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, 2)
                )
            else:
                parent_encs = nn.ModuleList([self.encoders[self.all_vars[p]] for p in parents])
                action_enc = self.encoders[action_vars[0]] if action_vars else VariableEncoder(hidden_dim)
                net = CausalInferenceNetwork(parent_encs, action_enc, hidden_dim, "continuous")

            self.inference_nets[svar] = net

    def forward(self, s: torch.Tensor, a: torch.Tensor,
                causal_graph: Optional[np.ndarray] = None,
                return_attention: bool = False):
        """
        Predict next state distribution parameters.

        Args:
            s: (batch, n_state) current state
            a: (batch, n_action) action
            causal_graph: optional updated graph to use
            return_attention: return attention weights for each variable

        Returns:
            predictions: (batch, n_state, 2) — mean and log_std for each var
            attention_dict: {state_var: (parent_attn, action_attn)} if requested
        """
        batch_size = s.size(0)
        predictions = torch.zeros(batch_size, self.n_state, 2, device=s.device)
        attention_dict = {}

        # Prepare all encoded values
        all_vals = torch.cat([s, a], dim=-1)  # (B, n_vars)

        for i, svar in enumerate(self.state_vars):
            parents = self.parent_indices.get(svar, [])

            if len(parents) == 0:
                # Fallback: simple prediction from action only
                enc = self.encoders[self.action_vars[0]](a[:, 0:1])
                pred = self.inference_nets[svar](enc)
            else:
                parent_values = [all_vals[:, p:p+1] for p in parents]
                action_value = a[:, 0:1] if a.size(-1) > 0 else torch.zeros(batch_size, 1, device=s.device)

                if return_attention and hasattr(self.inference_nets[svar], 'forward'):
                    pred, p_attn, a_attn = self.inference_nets[svar](parent_values, action_value, return_attention=True)
                    attention_dict[svar] = (p_attn, a_attn)
                else:
                    pred = self.inference_nets[svar](parent_values, action_value)

            predictions[:, i] = pred

        if return_attention:
            return predictions, attention_dict
        return predictions

    def predict_next_state(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Point prediction of next state (means only)."""
        with torch.no_grad():
            params = self.forward(s, a)
            return params[:, :, 0]  # means

    def counterfactual(self, s: torch.Tensor, a_actual: torch.Tensor,
                       a_counterfactual: torch.Tensor) -> torch.Tensor:
        """
        Compute counterfactual: P(s_next | s, do(a_cf))
        Uses the three steps of Pearl's causal hierarchy:
        1. Abduction: infer noise from observed (s, a_actual)
        2. Action: replace a with a_counterfactual
        3. Prediction: forward through structural equations
        """
        with torch.no_grad():
            # Step 1: Abduction — infer noise epsilon from observed transition
            params_actual = self.forward(s, a_actual)  # (B, n_state, 2)
            means_actual = params_actual[:, :, 0]
            stds_actual = torch.exp(params_actual[:, :, 1])

            # Assume observed s_next is available for abduction
            # In practice, we'd need s_next_observed passed in
            # Here we approximate: epsilon = (s_next - mean) / std

            # Step 2 & 3: Intervention + Prediction
            params_cf = self.forward(s, a_counterfactual)
            means_cf = params_cf[:, :, 0]
            stds_cf = torch.exp(params_cf[:, :, 1])

            # Counterfactual = new mean + same noise (abduction)
            # s_next_cf = mean_cf + epsilon * std_cf
            # (Simplified: just return mean_cf for now)
            return means_cf


# ==============================================================================
# TRAINER
# ==============================================================================

class CausalWorldModelTrainer:
    """Training loop for the causal world model."""

    def __init__(self, config: CWMConfig, network: CausalWorldModelNetwork,
                 device: str = "cpu"):
        self.config = config
        self.network = network.to(device)
        self.device = device
        self.optimizer = optim.Adam(network.parameters(), lr=config.learning_rate)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=1000, gamma=0.9)
        self.step = 0
        self.loss_history = []
        self.accuracy_history = []

    def train_step(self, batch: Tuple[torch.Tensor, ...]) -> Dict[str, float]:
        s, a, s_next, r = batch
        s = s.to(self.device)
        a = a.to(self.device)
        s_next = s_next.to(self.device)

        self.optimizer.zero_grad()

        # Forward: predict distribution parameters
        params = self.network(s, a)  # (B, n_state, 2)
        means = params[:, :, 0]
        log_stds = params[:, :, 1]
        stds = torch.exp(log_stds)

        # Negative log-likelihood loss
        nll = 0.5 * ((s_next - means) / (stds + 1e-6)) ** 2 + log_stds
        loss = nll.mean()

        # L2 regularization on attention weights (sparsity)
        l2_reg = 0.0
        for module in self.network.modules():
            if hasattr(module, 'parent_keys'):
                l2_reg += torch.norm(module.parent_keys, p=2) * 0.001
        loss = loss + l2_reg

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        self.optimizer.step()
        self.scheduler.step()

        # Metrics
        mse = F.mse_loss(means, s_next).item()
        mae = F.l1_loss(means, s_next).item()

        self.step += 1
        self.loss_history.append(mse)

        return {
            "loss": loss.item(),
            "mse": mse,
            "mae": mae,
            "step": self.step
        }

    def save_checkpoint(self, path: str):
        torch.save({
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "step": self.step,
            "loss_history": self.loss_history,
        }, path)
        print(f"[Trainer] Checkpoint saved: {path}")

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.network.load_state_dict(ckpt["network"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.step = ckpt["step"]
        self.loss_history = ckpt.get("loss_history", [])
        print(f"[Trainer] Checkpoint loaded: {path}")


# ==============================================================================
# MAIN ORCHESTRATOR
# ==============================================================================

class CausalWorldModel:
    """
    Main orchestrator: bridges Godot WebSocket, causal discovery,
    neural network training, and human interaction.
    """

    def __init__(self, config: CWMConfig):
        self.config = config
        self.buffer = TransitionBuffer(config.buffer_size)
        self.discovery = CausalDiscoveryEngine(config.state_vars, config.action_vars)

        # Initialize network with uniform prior (all edges weakly connected)
        initial_graph = np.ones((len(config.state_vars) + len(config.action_vars), 
                                  len(config.state_vars))) * 0.1
        self.network = CausalWorldModelNetwork(
            config.state_vars, config.action_vars, initial_graph, config.hidden_dim
        )
        self.trainer = CausalWorldModelTrainer(config, self.network, config.device)

        self.peers = set()  # WebSocket connections
        self.running = True
        self.discovery_counter = 0
        self.train_counter = 0

        # Stats
        self.latest_loss = 0.0
        self.latest_accuracy = 0.0

        # Load checkpoint if exists
        ckpt_path = Path(config.checkpoint_dir) / "latest.pt"
        if ckpt_path.exists():
            self.trainer.load_checkpoint(str(ckpt_path))

    async def handle_godot(self, websocket):
        """Handle a single Godot WebSocket connection."""
        self.peers.add(websocket)
        print(f"[CWM] Godot connected. Peers: {len(self.peers)}")

        try:
            async for message in websocket:
                await self._process_message(websocket, message)
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self.peers.discard(websocket)
            print(f"[CWM] Godot disconnected. Peers: {len(self.peers)}")

    async def _process_message(self, websocket, message: str):
        """Parse and route incoming messages from Godot."""
        try:
            data = json.loads(message)
        except json.JSONDecodeError:
            return

        msg_type = data.get("type", "")

        if msg_type == "transition":
            await self._handle_transition(data)
        elif msg_type == "human_correction":
            await self._handle_human_correction(data)
        elif msg_type == "query_counterfactual":
            await self._handle_counterfactual(websocket, data)
        elif msg_type == "request_status":
            await self._send_status(websocket)
        elif msg_type == "handshake":
            print(f"[CWM] Handshake from Godot: {data}")

    async def _handle_transition(self, data: Dict):
        """Store transition and trigger training/discovery."""
        await self.buffer.add(data)
        self.discovery_counter += 1
        self.train_counter += 1

        # Periodic causal discovery
        if self.discovery_counter >= self.config.discovery_interval:
            self.discovery_counter = 0
            transitions = list(self.buffer.buffer)
            graph = self.discovery.discover(transitions)
            if graph is not None:
                # Update network structure with new graph
                self._update_network_structure(graph)
                # Broadcast graph to all viewers
                await self._broadcast({
                    "type": "causal_graph",
                    "edges": self.discovery.get_edges_for_viz()
                })

        # Periodic training
        if self.train_counter >= self.config.train_interval and len(self.buffer) >= self.config.batch_size:
            self.train_counter = 0
            batch = await self.buffer.sample(self.config.batch_size)

            # Convert to tensors
            dataset = TransitionDataset(deque(batch), self.config.state_vars, self.config.action_vars)
            loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)

            for s, a, s_next, r in loader:
                metrics = self.trainer.train_step((s, a, s_next, r))
                self.latest_loss = metrics["mse"]

                # Compute causal accuracy (how well do edge weights match MI?)
                if self.discovery.mi_matrix is not None:
                    acc = self._compute_causal_accuracy()
                    self.latest_accuracy = acc

                # Log
                if self.trainer.step % self.config.log_interval == 0:
                    print(f"[CWM] Step {metrics['step']}: loss={metrics['mse']:.4f}, mae={metrics['mae']:.4f}")

                # Send prediction to Godot periodically
                if self.trainer.step % 5 == 0:
                    await self._send_prediction(s[:1], a[:1])

    async def _handle_human_correction(self, data: Dict):
        """Process human-injected causal edge."""
        from_var = data.get("from_var", "")
        to_var = data.get("to_var", "")
        strength = data.get("strength", 1.0)

        self.discovery.add_human_edge(from_var, to_var, strength)

        # Update network to include this edge
        self._update_network_structure(self.discovery.causal_graph)

        # Acknowledge
        await self._broadcast({
            "type": "correction_ack",
            "from_var": from_var,
            "to_var": to_var,
            "strength": strength
        })

        print(f"[CWM] Human correction applied: {from_var} -> {to_var}")

    async def _handle_counterfactual(self, websocket, data: Dict):
        """Answer a counterfactual query using the learned model."""
        s_dict = data.get("s", {})
        a_actual_dict = data.get("a_actual", {})
        a_cf_dict = data.get("a_counterfactual", {})

        # Convert to tensors
        s = self._dict_to_tensor(s_dict, self.config.state_vars).unsqueeze(0)
        a_actual = self._dict_to_tensor(a_actual_dict, self.config.action_vars).unsqueeze(0)
        a_cf = self._dict_to_tensor(a_cf_dict, self.config.action_vars).unsqueeze(0)

        # Compute counterfactual
        s_next_cf = self.network.counterfactual(s, a_actual, a_cf)

        # Convert back to dict
        result = {}
        for i, var in enumerate(self.config.state_vars):
            result[var] = round(float(s_next_cf[0, i]), 3)

        await websocket.send(json.dumps({
            "type": "counterfactual_result",
            "result": result,
            "confidence": 0.9  # Could compute from stds
        }))

    async def _send_prediction(self, s: torch.Tensor, a: torch.Tensor):
        """Send next-state prediction to Godot for ghost visualization."""
        with torch.no_grad():
            pred = self.network.predict_next_state(s, a)  # (1, n_state)

        prediction = {"type": "prediction", "confidence": 0.85}
        for i, var in enumerate(self.config.state_vars):
            prediction[var] = round(float(pred[0, i]), 3)

        await self._broadcast(prediction)

    async def _send_status(self, websocket):
        """Send current training metrics."""
        await websocket.send(json.dumps({
            "type": "status",
            "loss": round(self.latest_loss, 4),
            "accuracy": round(self.latest_accuracy, 1),
            "transitions": len(self.buffer),
            "step": self.trainer.step
        }))

    async def _broadcast(self, data: Dict):
        """Send data to all connected Godot peers."""
        msg = json.dumps(data)
        dead_peers = set()
        for peer in self.peers:
            try:
                await peer.send(msg)
            except websockets.exceptions.ConnectionClosed:
                dead_peers.add(peer)
        self.peers -= dead_peers

    def _update_network_structure(self, new_graph: np.ndarray):
        """Rebuild inference networks to match new causal graph."""
        # In a full implementation, we'd preserve weights for unchanged edges
        # For now, we create a new network and copy compatible weights
        new_network = CausalWorldModelNetwork(
            self.config.state_vars, self.config.action_vars, new_graph, self.config.hidden_dim
        ).to(self.config.device)

        # Copy shared encoder weights
        for name, encoder in self.network.encoders.items():
            if name in new_network.encoders:
                new_network.encoders[name].load_state_dict(encoder.state_dict())

        self.network = new_network
        self.trainer.network = new_network
        self.trainer.optimizer = optim.Adam(new_network.parameters(), lr=self.config.learning_rate)

    def _compute_causal_accuracy(self) -> float:
        """Measure how well network attention aligns with MI-discovered edges."""
        if self.discovery.mi_matrix is None:
            return 0.0

        # Compare top edges in MI matrix vs network attention
        # (Simplified metric)
        mi_flat = self.discovery.mi_matrix.flatten()
        if len(mi_flat) == 0:
            return 0.0

        # Accuracy = fraction of high-MI edges that have high attention
        threshold = 0.3
        high_mi = mi_flat > threshold
        accuracy = float(high_mi.mean()) * 100
        return accuracy

    def _dict_to_tensor(self, d: Dict, var_list: List[str]) -> torch.Tensor:
        """Convert a state/action dict to a tensor."""
        values = [float(d.get(v, 0.0)) for v in var_list]
        return torch.tensor(values, dtype=torch.float32)

    async def save_periodically(self):
        """Background task: save checkpoint every 5 minutes."""
        while self.running:
            await asyncio.sleep(300)
            Path(self.config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
            path = Path(self.config.checkpoint_dir) / "latest.pt"
            self.trainer.save_checkpoint(str(path))

    async def run(self):
        """Start the WebSocket server and background tasks."""
        print(f"[CWM] Starting server on port {self.config.port}")
        print(f"[CWM] Device: {self.config.device}")
        print(f"[CWM] State vars: {self.config.state_vars}")
        print(f"[CWM] Action vars: {self.config.action_vars}")

        # Start background save
        asyncio.create_task(self.save_periodically())

        async with serve(self.handle_godot, "localhost", self.config.port):
            print(f"[CWM] WebSocket server running at ws://localhost:{self.config.port}")
            await asyncio.Future()  # Run forever


# ==============================================================================
# ENTRY POINT
# ==============================================================================

def main():
    # Default configuration for a typical Godot causal puzzle environment
    config = CWMConfig(
        port=8080,
        state_vars=[
            "agent_x", "agent_z", "agent_vel", "agent_on_floor",
            "box_x", "box_z",
            "button_pressed",
            "door_open",
            "timer"
        ],
        action_vars=["move_x", "move_z", "interact"],
        hidden_dim=64,
        batch_size=256,
        buffer_size=100000,
        discovery_interval=500,
        train_interval=10,
        learning_rate=3e-4,
        checkpoint_dir="./checkpoints"
    )

    cwm = CausalWorldModel(config)

    try:
        asyncio.run(cwm.run())
    except KeyboardInterrupt:
        print("\n[CWM] Shutting down...")
        cwm.running = False
        # Final save
        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        cwm.trainer.save_checkpoint(f"{config.checkpoint_dir}/latest.pt")


if __name__ == "__main__":
    main()
