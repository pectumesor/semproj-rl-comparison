import torch
import torch.nn as nn
from typing import Optional, Tuple
from ..heads import GuassianPolicyHead, DepthHead, LoopClosureHead
from ..backbones import SimpleLSTM
from ..embeddings.frame_stack import FrameStackMLP, FrameStackCNN
import torch.optim as optim
from pathlib import Path

class RecurrentAgent(nn.Module):
    def __init__(self,
                 obs_embed_model: nn.Module, backbone_model: SimpleLSTM,
                 actor: GuassianPolicyHead, critic: nn.Module,
                 depth_head: DepthHead = None, loop_closure_head: LoopClosureHead = None,
                 masked_channels=(), obs_skip: bool = False,
                 critic_embed_model: nn.Module = None, critic_backbone_model: nn.Module = None,
                 value_norm: nn.Module = None):
        super().__init__()
        self.obs_embed_model = obs_embed_model
        self.backbone_model = backbone_model
        self.actor = actor
        self.critic = critic

        self.depth_head = depth_head
        self.loop_closure_head = loop_closure_head
        # Ray channels zeroed before the observation embedding (e.g. [3] hides the distances the depth aux head predicts)
        self.masked_channels = list(masked_channels)
        # backbone.obs_skip: the heads get [recurrent output, observation embedding], a reactive path that doesn't
        # pass through the recurrent cell (as Ni et al. 2022's recurrent baselines feed the current observation to
        # the policy and value MLPs)
        self.obs_skip = obs_skip
        # backbone.separate_critic: the value head reads its own encoder + recurrent backbone instead of the actor's
        # (Ni et al. 2022: a shared recurrent encoder destabilised training, the two losses' gradient scales differ).
        # Both states travel packed in one (hidden, cell) pair, actor on the first H units and critic on the last H,
        # so the buffers, RecurrentPPO and the rollouts only see a wider state (state_size)
        self.critic_embed_model = critic_embed_model
        self.critic_backbone_model = critic_backbone_model
        # algorithm.value_norm: the critic predicts normalised returns, see ValueNormalizer. None = identity
        self.value_norm = value_norm

    @property
    def separate_critic(self) -> bool:
        return self.critic_backbone_model is not None

    @property
    def state_size(self) -> int:
        """Last dim of the recurrent state this agent carries: the actor's, plus the critic's when separate"""
        return self.backbone_model.hidden_size * (2 if self.separate_critic else 1)

    def _recurrent_features(self, embed_model: nn.Module, backbone_model: nn.Module, obs,
                            state: Tuple[torch.Tensor, torch.Tensor], done: torch.Tensor):
        obs_feat = self.embed_obs(obs, embed_model)
        hidden, new_state = backbone_model(obs_feat, state, done)
        if self.obs_skip:
            hidden = torch.cat([hidden, obs_feat], dim=-1)                       # (T*B, H + D)
        return hidden, new_state

    def actor_critic_forward(self, obs, lstm_state: Tuple[torch.Tensor, torch.Tensor], done: torch.Tensor):
        """(actor features, critic features, new state). Without a separate critic both features are the same."""
        if not self.separate_critic:
            hidden, new_lstm_state = self._recurrent_features(self.obs_embed_model, self.backbone_model,
                                                              obs, lstm_state, done)
            return hidden, hidden, new_lstm_state

        H = self.backbone_model.hidden_size
        actor_state = (lstm_state[0][..., :H], lstm_state[1][..., :H])         # (L, B, H) each
        critic_state = (lstm_state[0][..., H:], lstm_state[1][..., H:])
        actor_hidden, actor_new = self._recurrent_features(self.obs_embed_model, self.backbone_model,
                                                           obs, actor_state, done)
        critic_hidden, critic_new = self._recurrent_features(self.critic_embed_model, self.critic_backbone_model,
                                                             obs, critic_state, done)
        new_lstm_state = tuple(torch.cat([a, c], dim=-1) for a, c in zip(actor_new, critic_new))   # (L, B, 2H)
        return actor_hidden, critic_hidden, new_lstm_state

    def forward(self, obs,
                lstm_state: Tuple[torch.Tensor, torch.Tensor], done: torch.Tensor):
        # The actor's features; the state is the full (packed) one, so callers can carry it on
        hidden, _, new_lstm_state = self.actor_critic_forward(obs, lstm_state, done)
        return hidden, new_lstm_state

    def value(self, critic_hidden: torch.Tensor) -> torch.Tensor:
        """Value in return units: the critic's output, de-normalised when algorithm.value_norm is on"""
        val = self.critic(critic_hidden).squeeze(-1)
        return val if self.value_norm is None else self.value_norm.denormalize(val)

    def depth_forward(self, backbone_features: torch.Tensor):
        return self.depth_head(backbone_features)

    def loop_closure_forward(self, backbone_features: torch.Tensor):
        # Loop closure is the recurrent state's task: with obs_skip its head reads only the recurrent part
        return self.loop_closure_head(backbone_features[..., :self.backbone_model.hidden_size])

    def embed_obs(self, obs, embed_model: nn.Module = None) -> torch.Tensor:
        # Non-stacked rays/proprio carry only (..., C, R) / (..., proprio_dim) trailing dims.
        # Frame-stacked obs carry an extra stack-size dim: (..., F, C, R) / (..., F, proprio_dim).
        # Either way, flatten every leading dim (time window, envs, ...) into one batch dim
        # while keeping the dims the observation embedding model actually consumes intact.
        frame_stacked = isinstance(self.obs_embed_model, (FrameStackMLP, FrameStackCNN))
        rays_dims = 3 if frame_stacked else 2
        proprio_dims = 2 if frame_stacked else 1

        rays = obs['rays'].reshape(-1, *obs['rays'].shape[-rays_dims:])
        if self.masked_channels:
            rays = rays.clone()
            rays[..., self.masked_channels, :] = 0.0
        proprio = obs['proprio'].reshape(-1, *obs['proprio'].shape[-proprio_dims:])
        return (embed_model or self.obs_embed_model)(rays, proprio)
    
    def select_action(self, obs: torch.Tensor, 
                      lstm_state: Tuple[torch.Tensor, torch.Tensor], done: torch.Tensor):
        with torch.no_grad():
            hidden, critic_hidden, lstm_state = self.actor_critic_forward(obs, lstm_state, done)
            action = self.actor.act(hidden)
            action_log_prob = self.actor.log_prob_action(action)
            action_mu = self.actor.action_mean
            action_std = self.actor.action_std
            value = self.value(critic_hidden)

        return action, action_log_prob, action_mu, action_std, value, lstm_state

    def predict_action(self, obs: torch.Tensor, lstm_state: Tuple[torch.Tensor, torch.Tensor], done: torch.Tensor):
        h, new_lstm_state = self.forward(obs, lstm_state, done)
        action = self.actor.act_inference(h)
        return action, new_lstm_state
    
    def get_value(self, obs: torch.Tensor, 
                  lstm_state: Tuple[torch.Tensor, torch.Tensor], done: torch.Tensor):
        _, critic_hidden, _ = self.actor_critic_forward(obs, lstm_state, done)
        return self.value(critic_hidden)
    
    def evaluate_actions(self, obs: torch.Tensor, 
                        lstm_state: Tuple[torch.Tensor, torch.Tensor], done: torch.Tensor,
                        actions: torch.Tensor):
        
        hidden, critic_hidden, _ = self.actor_critic_forward(obs,
                                                             (lstm_state[0], lstm_state[1]),
                                                             done)
        
        self.actor.update_distribution(hidden)
        logp = self.actor.log_prob_action(actions)
        mu = self.actor.action_mean
        std = self.actor.action_std
        entropy = self.actor.entropy
        # Raw critic output: normalised returns when algorithm.value_norm is on, RecurrentPPO.update normalises
        # the targets to match
        val = self.critic(critic_hidden).squeeze(-1)

        return logp, mu, std, entropy, val, hidden

    def save_model(self, path, optimizer: optim.Optimizer):
        
        checkpoint = {
            "obs_embed":self.obs_embed_model.state_dict(),
            "backbone": self.backbone_model.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": optimizer.state_dict()
        }
        # Auxiliary heads are None when cfg.head.auxiliary_head.enabled is false
        if self.depth_head is not None:
            checkpoint["depth_head"] = self.depth_head.state_dict()
        if self.loop_closure_head is not None:
            checkpoint["loop_head"] = self.loop_closure_head.state_dict()
        if self.separate_critic:
            checkpoint["critic_embed"] = self.critic_embed_model.state_dict()
            checkpoint["critic_backbone"] = self.critic_backbone_model.state_dict()
        if self.value_norm is not None:
            checkpoint["value_norm"] = self.value_norm.state_dict()

     
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)
    
    def load_model(self, path, device, optimizer: optim.Optimizer):
    
            checkpoint = torch.load(path, map_location=device)
    
            self.obs_embed_model.load_state_dict(checkpoint["obs_embed"])
            self.backbone_model.load_state_dict(checkpoint["backbone"])
            if self.depth_head is not None:
                self.depth_head.load_state_dict(checkpoint["depth_head"])
            if self.loop_closure_head is not None:
                self.loop_closure_head.load_state_dict(checkpoint["loop_head"])
            if self.separate_critic:
                self.critic_embed_model.load_state_dict(checkpoint["critic_embed"])
                self.critic_backbone_model.load_state_dict(checkpoint["critic_backbone"])
            if self.value_norm is not None:
                self.value_norm.load_state_dict(checkpoint["value_norm"])
            self.actor.load_state_dict(checkpoint["actor"])
            self.critic.load_state_dict(checkpoint["critic"])
            optimizer.load_state_dict(checkpoint["optimizer"])
    