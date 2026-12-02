from ..network_utils import build_mlp
from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical, Beta

LOG_STD_MIN = -5
LOG_STD_MAX = 1.0
# Keeps Beta samples off the support's edges, where log_prob is -inf / +inf
BETA_EPS = 1e-6


class GuassianPolicyHead(nn.Module):

    """
    Policy Head used for PPO Actor
    """
    @property
    def action_mean(self):
        return self.distribution.mean
    
    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)
    
    def __init__(self, backbone_dim: int, actions_dim:int, hidden_sizes: Sequence[int]):
        super().__init__()

        self.mu = build_mlp(backbone_dim, hidden_sizes, actions_dim)
        self.log_std = nn.Parameter(torch.zeros(actions_dim))
        self.distribution = None

    def forward(self):
        pass

    def update_distribution(self, backbone_feats: torch.Tensor):

        """
        Updates the classes self.distribution feature to N(\mu(feats), \Sigma_\phi)
        """

        mean = self.mu(backbone_feats)
        std = torch.exp(self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)).expand_as(mean)
        self.distribution = Normal(mean, std)

    
    def act(self, backbone_feats: torch.Tensor) -> torch.Tensor:

        """
            Sample actions from the current self.distribution \pi_\theta(a|s)
        """
        self.update_distribution(backbone_feats)
        return self.distribution.sample()
    
    def log_prob_action(self, actions: torch.Tensor):

        """
        Compute the log probability of action 
        """
        return self.distribution.log_prob(actions).sum(dim=-1)
    
    def act_inference(self, backbone_feats: torch.Tensor) -> torch.Tensor:

        """
            Test the policy by taking the mean action: a ~ \pi(. | s)
        """
        return self.mu(backbone_feats)

    def to_env_action(self, action: torch.Tensor) -> torch.Tensor:
        """The sampled action already is the env's continuous (turning, speed) action"""
        return action


class TanhGaussianPolicyHead(GuassianPolicyHead):

    """
    PPO actor with a tanh-squashed Gaussian (head.action_bound: tanh): u ~ N(mu, std) and the env gets

        a = low + (tanh(u) + 1) / 2 * (high - low)

    so every sample lies inside the action bounds and the mean can't drift past them, which a clipped Gaussian's
    can (its env action then stops changing, see head.action_bound). The buffer stores u, the pre-squash sample:
    no atanh of a saturated action is ever needed. mean / std / KL / entropy are those of u: the KL of an
    invertible map equals the KL in u, and the entropy of u is the usual stand-in, the squashed one has no closed form.
    """

    def __init__(self, backbone_dim: int, actions_dim: int, hidden_sizes: Sequence[int], action_low, action_high):
        super().__init__(backbone_dim, actions_dim, hidden_sizes)
        self.register_buffer("low",  torch.as_tensor(action_low,  dtype=torch.float32), persistent=False)
        self.register_buffer("high", torch.as_tensor(action_high, dtype=torch.float32), persistent=False)

    def log_prob_action(self, actions: torch.Tensor):
        """
        log pi(a) = log N(u) - sum log |da/du|, da/du = (1 - tanh(u)^2) * (high - low) / 2.
        The Jacobian depends on u only, so it cancels in PPO's ratio; kept so log_prob is the action's.
        """
        log_jacobian = torch.log(1 - torch.tanh(actions).pow(2) + 1e-6) + torch.log((self.high - self.low) / 2)
        return (self.distribution.log_prob(actions) - log_jacobian).sum(dim=-1)

    def act_inference(self, backbone_feats: torch.Tensor) -> torch.Tensor:
        """Squashed mean, already the env's action"""
        return self.to_env_action(self.mu(backbone_feats))

    def to_env_action(self, action: torch.Tensor) -> torch.Tensor:
        return self.low + (torch.tanh(action) + 1) / 2 * (self.high - self.low)


class ClippedActionGaussianPolicyHead(GuassianPolicyHead):

    """
    PPO actor for head.action_bound: capg. The clip head's Gaussian, scored with the log-probability of the Clipped
    Action Policy Gradient (Fujita & Maeda 2018): a sample the env clamps to a bound gets the whole tail mass beyond
    that bound, i.e. the probability of the action the env actually takes,

        log pi(a) = log Phi((low - mu) / std)          a <= low
                    log Phi((mu - high) / std)         a >= high      (= log (1 - Phi((high - mu) / std)))
                    log N(a; mu, std)                  otherwise

    Unbiased, with less variance than the clip head's density of the unclamped sample, where samples past a bound
    push the mean by where they landed although the env took the same action for all of them (the E8 drift to
    speed <= 0 / |turn| = 1). The buffer stores the unclamped sample, as for clip; mean / std / KL / entropy are the
    Gaussian's. Once the mean sits far past a bound every sample clamps and the gradient on it is ~0 here too.
    """

    def __init__(self, backbone_dim: int, actions_dim: int, hidden_sizes: Sequence[int], action_low, action_high):
        super().__init__(backbone_dim, actions_dim, hidden_sizes)
        self.register_buffer("low",  torch.as_tensor(action_low,  dtype=torch.float32), persistent=False)
        self.register_buffer("high", torch.as_tensor(action_high, dtype=torch.float32), persistent=False)

    def log_prob_action(self, actions: torch.Tensor):
        mu, std = self.distribution.mean, self.distribution.stddev                 # (B, A)
        log_density = self.distribution.log_prob(actions)
        log_below = torch.special.log_ndtr((self.low - mu) / std)                  # mass clamped to low
        log_above = torch.special.log_ndtr((mu - self.high) / std)                 # mass clamped to high
        logp = torch.where(actions <= self.low, log_below,
                           torch.where(actions >= self.high, log_above, log_density))
        return logp.sum(dim=-1)


class BetaPolicyHead(nn.Module):

    """
    PPO actor with a Beta policy per action dim (head.action_bound: beta; Chou et al. 2017, Hsu et al. 2020):
    x ~ Beta(alpha, beta) on (0, 1) and the env gets a = low + x * (high - low). Bounded support, so no
    probability mass sits outside the bounds. alpha, beta = 1 + softplus(.) keeps the density unimodal (both >= 1).
    The buffer stores x. Logged mean / std are the env action's; the KL is estimated from the log-prob ratio
    (MLPPPO.compute_kl), as for the categorical head, since the buffer's (mu, std) don't define a Beta.
    """

    @property
    def action_mean(self):
        return self.low + self.distribution.mean * (self.high - self.low)

    @property
    def action_std(self):
        return self.distribution.stddev * (self.high - self.low)

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def __init__(self, backbone_dim: int, actions_dim: int, hidden_sizes: Sequence[int], action_low, action_high):
        super().__init__()

        self.concentration = build_mlp(backbone_dim, hidden_sizes, 2 * actions_dim)
        self.register_buffer("low",  torch.as_tensor(action_low,  dtype=torch.float32), persistent=False)
        self.register_buffer("high", torch.as_tensor(action_high, dtype=torch.float32), persistent=False)
        self.distribution = None

    def forward(self):
        pass

    def update_distribution(self, backbone_feats: torch.Tensor):
        alpha, beta = (1.0 + F.softplus(self.concentration(backbone_feats))).chunk(2, dim=-1)   # (B, A) each
        self.distribution = Beta(alpha, beta)

    def act(self, backbone_feats: torch.Tensor) -> torch.Tensor:
        self.update_distribution(backbone_feats)
        return self.distribution.sample().clamp(BETA_EPS, 1 - BETA_EPS)

    def log_prob_action(self, actions: torch.Tensor):
        # The map to [low, high] is affine, its constant Jacobian cancels in PPO's ratio
        return self.distribution.log_prob(actions.clamp(BETA_EPS, 1 - BETA_EPS)).sum(dim=-1)

    def act_inference(self, backbone_feats: torch.Tensor) -> torch.Tensor:
        """Mean of the Beta, already the env's action"""
        self.update_distribution(backbone_feats)
        return self.action_mean

    def to_env_action(self, action: torch.Tensor) -> torch.Tensor:
        return self.low + action * (self.high - self.low)


class CategoricalPolicyHead(nn.Module):

    """
    Policy Head used for PPO Actor with a discrete action space.

    The policy picks an index into action_table, a fixed list of (turning, speed) pairs, and the
    env still receives the continuous action of that entry (to_env_action). To fit the
    continuous rollout buffers, actions are stored as (B, act_dim) with the index in column 0,
    the mean/std are those of the continuous action under the categorical distribution
    (logging only; the KL of a discrete policy is estimated from the log-prob ratio).
    """

    @property
    def action_mean(self):
        probs = self.distribution.probs                               # (B, N)
        return probs @ self.action_table                              # (B, act_dim)

    @property
    def action_std(self):
        probs = self.distribution.probs
        second_moment = probs @ self.action_table.pow(2)
        return (second_moment - self.action_mean.pow(2)).clamp_min(0.0).sqrt()

    @property
    def entropy(self):
        return self.distribution.entropy()

    def __init__(self, backbone_dim: int, action_table, hidden_sizes: Sequence[int]):
        super().__init__()

        self.register_buffer("action_table", torch.as_tensor(action_table, dtype=torch.float32), persistent=False)
        self.logits = build_mlp(backbone_dim, hidden_sizes, self.action_table.shape[0])
        self.distribution = None

    def forward(self):
        pass

    def update_distribution(self, backbone_feats: torch.Tensor):
        self.distribution = Categorical(logits=self.logits(backbone_feats))

    def _store_index(self, index: torch.Tensor) -> torch.Tensor:
        action = torch.zeros(*index.shape, self.action_table.shape[1], device=index.device)
        action[..., 0] = index.float()
        return action

    def act(self, backbone_feats: torch.Tensor) -> torch.Tensor:
        self.update_distribution(backbone_feats)
        return self._store_index(self.distribution.sample())

    def log_prob_action(self, actions: torch.Tensor):
        return self.distribution.log_prob(actions[..., 0].long())

    def act_inference(self, backbone_feats: torch.Tensor) -> torch.Tensor:
        """Greedy action, already mapped to the env's continuous action"""
        return self.action_table[self.logits(backbone_feats).argmax(dim=-1)]

    def to_env_action(self, action: torch.Tensor) -> torch.Tensor:
        return self.action_table[action[..., 0].long()]


class SquashedGaussianPolicyHead(nn.Module):

    """
    Policy Head used for SAC Actor
    """

    @property
    def action_mean(self):
        return self.distribution.mean
    
    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)
    
    def __init__(self, backbone_dim: int, action_dim: int, hidden_sizes: Sequence[int]):
        super().__init__()
        
        self.policy_backbone = build_mlp(backbone_dim, hidden_sizes[:-1], hidden_sizes[-1])
        self.mu = nn.Linear(hidden_sizes[-1], action_dim)
        self.log_std = nn.Linear(hidden_sizes[-1], action_dim)
        self.distribution = None

    def forward(self):
        pass

    def update_distribution(self, backbone_feats: torch.Tensor):

        """
        Update the distribution \pi_\theta(\mu(s), \Sigma_\phi)
        """

        h = self.policy_backbone(backbone_feats)
        mean = self.mu(h)
        log_std = self.log_std(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)
        self.distribution = Normal(mean, std)

    def act(self, bacbkone_feats: torch.Tensor) -> torch.Tensor:

        """
        Sample action from distibution a = tanh(u), u ~ \pi(.|s) and squashed log probabilites
        """

        self.update_distribution(bacbkone_feats)
        u =  self.distribution.rsample()
        log_u = self.distribution.log_prob(u)
        a = torch.tanh(u)
        log_a = log_u - torch.log(1 - a.pow(2) + 1e-6)

        return a, log_a.sum(dim=-1)


    def act_inference(self, backbone_feats: torch.Tensor) -> torch.Tensor:
       h = self.policy_backbone(backbone_feats)
       u =  self.mu(h) # u ~ \pi(.|s)
       return torch.tanh(u) # a = tanh(u)



    