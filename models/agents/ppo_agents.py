import torch
import torch.nn as nn
import torch.optim as optim
from ..heads import GuassianPolicyHead, SquashedGaussianPolicyHead, DoubleQNet, ValueNet
from pathlib import Path
from .base_agent import BaseAgent
from .recurrent_agent import RecurrentAgent
from typing import Optional, Tuple


"""
    Interface agent to learn via PPO Algorithm

"""

class PPOAgent(BaseAgent):
    def __init__(self,
                 obs_embed_model: nn.Module, backbone_model: nn.Module,
                 actor: GuassianPolicyHead, critic: ValueNet,
                 action_low, action_high, depth_head=None, masked_channels=()):
        super().__init__(obs_embed_model, backbone_model, actor, critic, masked_channels)

        # Depth head is None when cfg.head.auxiliary_head.enabled is false.
        # No loop closure head: without a recurrent state there is no memory to predict it from.
        self.depth_head = depth_head

        # Per-dimension bounds as buffers so they follow the agent's device
        self.register_buffer("action_low",  torch.as_tensor(action_low,  dtype=torch.float32), persistent=False)
        self.register_buffer("action_high", torch.as_tensor(action_high, dtype=torch.float32), persistent=False)

    def depth_forward(self, obs_features: torch.Tensor) -> torch.Tensor:
        return self.depth_head(obs_features)

    def sample_action(self, obs: torch.Tensor):

        h = self.forward(obs)
        action = self.actor.act(h)
        action_log_prob = self.actor.log_prob_action(action)
    
        return action, action_log_prob
  
    def select_action(self, obs: dict):

        with torch.no_grad():
            h = self.forward(obs)
            action = self.actor.act(h)
            # Discrete heads store an action index, the env gets that entry's continuous action
            action_clipped = self.actor.to_env_action(action).clamp(min=self.action_low, max=self.action_high)
            action_log_prob = self.actor.log_prob_action(action)
            value = self.critic(h).squeeze(-1)
            action_mu  = self.actor.action_mean
            action_std = self.actor.action_std
          
        return action, action_clipped, action_log_prob, action_mu, action_std, value

    def predict_action(self, obs: dict):
        h = self.forward(obs)
        action = self.actor.act_inference(h)
        return action.clamp(min=self.action_low, max=self.action_high)

    def get_state_action_value(self, obs: dict, actions: torch.Tensor):
        raise ValueError("PPO Agent has no QNet or Double QNet to compute State-Action Values")

class RecurrentPPOAgent(RecurrentAgent):

    def __init__(self, obs_embed_model,
                  backbone_model, actor, critic,
                  action_low, action_high,
                  depth_head=None, loop_closure_head=None, masked_channels=(), obs_skip=False,
                  critic_embed_model=None, critic_backbone_model=None, value_norm=None):

        # Auxiliary heads are None when cfg.head.auxiliary_head.enabled is false; the critic's own encoder and
        # backbone are None unless backbone.separate_critic, value_norm unless algorithm.value_norm
        super().__init__(depth_head=depth_head, loop_closure_head=loop_closure_head,
                         obs_embed_model=obs_embed_model, backbone_model=backbone_model,
                         actor=actor, critic=critic, masked_channels=masked_channels, obs_skip=obs_skip,
                         critic_embed_model=critic_embed_model, critic_backbone_model=critic_backbone_model,
                         value_norm=value_norm)

        self.register_buffer("action_low",  torch.as_tensor(action_low,  dtype=torch.float32), persistent=False)
        self.register_buffer("action_high", torch.as_tensor(action_high, dtype=torch.float32), persistent=False)

    def select_action(self, obs: torch.Tensor,
                      lstm_state: Tuple[torch.Tensor, torch.Tensor], done: torch.Tensor):
        with torch.no_grad():
            action, action_log_prob, action_mu, action_std, value, lstm_state = super().select_action(obs, lstm_state, done)
            action_clipped = self.actor.to_env_action(action).clamp(min=self.action_low, max=self.action_high)

        return action, action_clipped, action_log_prob, action_mu, action_std, value, lstm_state

    def predict_action(self, obs: torch.Tensor,
                       lstm_state: Tuple[torch.Tensor, torch.Tensor], done: torch.Tensor):
        # Mirror PPOAgent.predict_action: the deterministic (mean) action is
        # clamped to the env's action bounds so recurrent eval matches the MLP path.
        action, new_lstm_state = super().predict_action(obs, lstm_state, done)
        return action.clamp(min=self.action_low, max=self.action_high), new_lstm_state

