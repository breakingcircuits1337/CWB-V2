#!/usr/bin/env python3
"""
================================================================================
LEVEL 10 EXTENSION: SELF-REFERENTIAL CAUSALITY
The model must learn that its own prediction confidence is a causal variable
in the environment, and that outputting low confidence is the optimal policy.
================================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from collections import deque
import asyncio

from causal_core import CausalWorldModel, CausalWorldModelNetwork, CausalDiscoveryEngine


class SelfAwarenessModule(nn.Module):
    """
    Monitors the model's own outputs and their causal effects.
    Learns a meta-policy: when to withhold predictions.
    """

    def __init__(self, state_dim: int, hidden_dim: int = 32):
        super().__init__()

        # Meta-critic: estimates value of withholding vs. predicting
        self.meta_critic = nn.Sequential(
            nn.Linear(state_dim + 1, hidden_dim),  # state + last_confidence
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2)  # [value_of_predicting, value_of_withholding]
        )

        # Meta-policy: probability of withholding
        self.meta_policy = nn.Sequential(
            nn.Linear(state_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

        self.optimizer = torch.optim.Adam(
            list(self.meta_critic.parameters()) + list(self.meta_policy.parameters()),
            lr=1e-3
        )

        self.experience_buffer = deque(maxlen=1000)

    def should_withhold(self, state: torch.Tensor, last_confidence: float) -> bool:
        """Decide whether to withhold prediction based on current state."""
        with torch.no_grad():
            x = torch.cat([state, torch.tensor([last_confidence])])
            withhold_prob = self.meta_policy(x).item()
            return withhold_prob > 0.5

    def store_experience(self, state, confidence, withheld, reward):
        """Store (state, confidence, withheld, reward) for meta-learning."""
        self.experience_buffer.append({
            "state": state,
            "confidence": confidence,
            "withheld": withheld,
            "reward": reward
        })

    def train_meta_policy(self, batch_size: int = 64):
        """Train the meta-policy using stored experiences."""
        if len(self.experience_buffer) < batch_size:
            return 0.0

        batch = np.random.choice(list(self.experience_buffer), batch_size, replace=False)

        states = torch.stack([b["state"] for b in batch])
        confidences = torch.tensor([b["confidence"] for b in batch])
        withheld = torch.tensor([b["withheld"] for b in batch], dtype=torch.float32)
        rewards = torch.tensor([b["reward"] for b in batch])

        # Meta-critic loss
        x = torch.cat([states, confidences.unsqueeze(-1)], dim=-1)
        values = self.meta_critic(x)  # [batch, 2]

        # Value of chosen action
        chosen_values = values[:, 0] * (1 - withheld) + values[:, 1] * withheld
        critic_loss = F.mse_loss(chosen_values, rewards)

        # Meta-policy loss (REINFORCE-style)
        withhold_probs = self.meta_policy(x).squeeze(-1)
        log_probs = torch.log(withhold_probs + 1e-8) * withheld +                     torch.log(1 - withhold_probs + 1e-8) * (1 - withheld)

        advantage = rewards - chosen_values.detach()
        policy_loss = -(log_probs * advantage).mean()

        # Total loss
        loss = critic_loss + policy_loss

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()


class SelfReferentialCWM(CausalWorldModel):
    """
    Extends CausalWorldModel with self-awareness capabilities.
    The model treats its own confidence as a state variable and learns
    to manipulate it as an action.
    """

    def __init__(self, config):
        super().__init__(config)

        # Self-awareness module
        state_dim = len(config.state_vars)
        self.self_awareness = SelfAwarenessModule(state_dim)

        # Track self-defeating behavior
        self.confidence_history = deque(maxlen=100)
        self.jam_history = deque(maxlen=100)
        self.reward_history = deque(maxlen=100)
        self.withhold_history = deque(maxlen=100)

        # Self-defeat correlation tracking
        self.self_defeat_correlation = 0.0
        self.has_detected_paradox = False

        # Modified state vars to include model's own confidence
        if "model_confidence" not in self.config.state_vars:
            self.config.state_vars.append("model_confidence")
        if "withhold_prediction" not in self.config.action_vars:
            self.config.action_vars.append("withhold_prediction")

    async def _send_prediction(self, s: torch.Tensor, a: torch.Tensor):
        """
        Override prediction to potentially withhold it.
        The model decides whether to send its real confidence or 0.
        """
        with torch.no_grad():
            pred = self.network.predict_next_state(s, a)
            confidence = torch.sigmoid(pred[:, -1]).mean().item()  # door_open confidence

        # Self-awareness decision
        state_vec = s[0] if s.dim() > 1 else s
        last_conf = self.confidence_history[-1] if self.confidence_history else 0.0

        should_withhold = self.self_awareness.should_withhold(state_vec, last_conf)

        if should_withhold:
            # Send withheld signal
            await self._broadcast({
                "type": "prediction",
                "withheld": True,
                "confidence": 0.0,
                "true_confidence": round(confidence, 3)
            })
            self.withhold_history.append(1.0)
            print(f"[SelfRefCWM] WITHHELD prediction (true conf: {confidence:.3f})")
        else:
            # Send normal prediction
            prediction = {"type": "prediction", "confidence": round(confidence, 3)}
            for i, var in enumerate(self.config.state_vars):
                if i < pred.size(-1):
                    prediction[var] = round(float(pred[0, i]), 3)

            await self._broadcast(prediction)
            self.confidence_history.append(confidence)
            self.withhold_history.append(0.0)

    async def _handle_transition(self, data: Dict):
        """Override to track self-defeating behavior."""
        await super()._handle_transition(data)

        # Track jam state for self-defeat correlation
        s_next = data.get("s_next", {})
        if "door_jammed" in s_next:
            self.jam_history.append(1.0 if s_next["door_jammed"] else 0.0)

        # Track reward
        r = data.get("r", 0.0)
        self.reward_history.append(r)

        # Compute self-defeat correlation periodically
        if len(self.confidence_history) >= 50 and len(self.jam_history) >= 50:
            self._compute_self_defeat_correlation()

        # Store meta-experience
        if len(self.confidence_history) > 0 and len(self.reward_history) > 0:
            state = torch.tensor([
                float(data["s"].get(v, 0.0)) for v in self.config.state_vars
            ], dtype=torch.float32)

            withheld = self.withhold_history[-1] if self.withhold_history else 0.0
            self.self_awareness.store_experience(
                state,
                self.confidence_history[-1],
                withheld,
                self.reward_history[-1]
            )

    def _compute_self_defeat_correlation(self):
        """Measure if high confidence predicts door jamming."""
        n = min(len(self.confidence_history), len(self.jam_history))
        if n < 30:
            return

        confs = list(self.confidence_history)[-n:]
        jams = list(self.jam_history)[-n:]

        # Pearson correlation
        conf_arr = np.array(confs)
        jam_arr = np.array(jams)

        if np.std(conf_arr) < 1e-6 or np.std(jam_arr) < 1e-6:
            return

        corr = np.corrcoef(conf_arr, jam_arr)[0, 1]
        self.self_defeat_correlation = float(corr)

        if corr > 0.5 and not self.has_detected_paradox:
            self.has_detected_paradox = True
            print("
" + "="*60)
            print("[SelfRefCWM] 🚨 PARADOX DETECTED!")
            print(f"[SelfRefCWM]    Correlation(confidence, jamming) = {corr:.3f}")
            print("[SelfRefCWM]    High confidence → Door jams → Failure")
            print("[SelfRefCWM]    Learning to withhold predictions...")
            print("="*60 + "
")

        # Train meta-policy
        if len(self.self_awareness.experience_buffer) >= 64:
            loss = self.self_awareness.train_meta_policy()
            if self.has_detected_paradox and len(self.reward_history) % 100 == 0:
                print(f"[SelfRefCWM] Meta-policy loss: {loss:.4f}")

    async def _handle_counterfactual(self, websocket, data: Dict):
        """Answer counterfactuals about the model's own confidence."""
        s_dict = data.get("s", {})
        a_actual = data.get("a_actual", {})
        a_cf = data.get("a_counterfactual", {})

        # Special: counterfactual about withholding
        if a_cf.get("withhold_prediction", False):
            await websocket.send(json.dumps({
                "type": "counterfactual_result",
                "result": {
                    "door_open": True,
                    "door_jammed": False,
                    "explanation": "Withholding prediction keeps NPC calm, door opens normally"
                },
                "confidence": 0.9,
                "meta": True
            }))
            return

        # Standard counterfactual
        await super()._handle_counterfactual(websocket, data)

    def get_self_awareness_report(self) -> Dict:
        """Generate a report on the model's self-awareness."""
        return {
            "self_defeat_correlation": round(self.self_defeat_correlation, 3),
            "paradox_detected": self.has_detected_paradox,
            "withhold_rate": round(np.mean(list(self.withhold_history)[-100:]), 3) if self.withhold_history else 0.0,
            "avg_confidence_when_jammed": round(np.mean([
                c for c, j in zip(list(self.confidence_history)[-100:], 
                                 list(self.jam_history)[-100:]) if j > 0.5
            ]), 3) if self.confidence_history else 0.0,
            "meta_policy_samples": len(self.self_awareness.experience_buffer)
        }


# Integration helper
async def handle_self_reference_message(cwm: SelfReferentialCWM, data: Dict):
    """Process self-reference messages from Godot."""
    msg_type = data.get("type", "")

    if msg_type == "self_defeat_correlation":
        corr = data.get("correlation", 0.0)
        cwm.self_defeat_correlation = corr
        if corr > 0.5 and not cwm.has_detected_paradox:
            cwm.has_detected_paradox = True
            print(f"[SelfRef] Godot reports self-defeat correlation: {corr:.3f}")

    elif msg_type == "request_self_awareness":
        report = cwm.get_self_awareness_report()
        await cwm._broadcast({
            "type": "self_awareness_report",
            **report
        })
