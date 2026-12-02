from typing import Sequence
import math
import torch
import torch.nn as nn

class ValueNormalizer(nn.Module):
    """
    algorithm.value_norm (Andrychowicz et al. 2021's value normalisation, rl_games' normalize_value): running mean and
    variance of the returns (parallel Welford over every rollout so far). The critic predicts (G - mean) / std, the
    values handed to GAE are de-normalised, and RecurrentPPO.update normalises the value targets with the stats of
    the current rollout. E8's returns are tiny (-1/4096 per step at gamma 0.999, +1 per rare goal), which leaves the
    value loss ~0 while the policy has no signal (reports/LSTM training fixes and memory architectures.md)
    """

    def __init__(self, epsilon: float = 1e-4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("var", torch.ones(()))
        self.register_buffer("count", torch.tensor(epsilon))

    @torch.no_grad()
    def update(self, returns: torch.Tensor):
        batch_mean, batch_var, batch_count = returns.mean(), returns.var(unbiased=False), returns.numel()
        delta = batch_mean - self.mean
        total = self.count + batch_count
        m2 = self.var * self.count + batch_var * batch_count + delta.pow(2) * self.count * batch_count / total
        self.mean.add_(delta * batch_count / total)
        self.var.copy_(m2 / total)
        self.count.copy_(total)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + 1e-8)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sqrt(self.var + 1e-8) + self.mean


def build_mlp(
        input_dim: int,
        hidden_sizes: Sequence[int],
        output_dim: int,
        activation=nn.ReLU,
        output_activation=nn.Identity        
        ) -> nn.Sequential:
    
        layers = []
        curr_layer = input_dim

        for hid_size in hidden_sizes:
            layers.extend([nn.Linear(curr_layer, hid_size), activation()])
            curr_layer = hid_size

        layers.extend([nn.Linear(curr_layer, output_dim), output_activation()])

        return nn.Sequential(*layers)

def cnn_block(
            input_channels: int,
            output_channels: int,
        ):
        # 1-D conv over the ray axis (B, C, num_rays). Rays span a limited FOV, so the edges
        # are not neighbours -> zero padding, not circular.
        # GroupNorm(1, C) == LayerNorm over (C, num_rays) per sample: unlike BatchNorm it does not
        # depend on batch composition or train/eval mode, so rollout and update log-probs match.
        return [
            nn.Conv1d(in_channels=input_channels, out_channels=output_channels, kernel_size=3, padding=1),
            nn.GroupNorm(1, output_channels),
            nn.ReLU(),

            nn.Conv1d(in_channels=output_channels, out_channels=output_channels, kernel_size=3, padding=1),
            nn.GroupNorm(1, output_channels),
            nn.ReLU(),

            nn.MaxPool1d(kernel_size=2)
      ]

def build_cnn(
          input_channels: int,
          out_channels: int,
    ):
    blocks = []
    current_in = input_channels
    for i in reversed(range(3)):
        current_out = max(current_in, out_channels // (2 ** i))
        blocks.extend(cnn_block(input_channels=current_in, output_channels=current_out))
        current_in = current_out
    return nn.Sequential(*blocks)


def build_cnn1d(input_channels: int, out_channels: int) -> nn.Sequential:
    """1-D CNN for ray observations (B, C, num_rays). Flattens to (B, out_channels * (num_rays // 2)).

    The ray index encodes bearing, so the ray axis is kept (flattened) rather than globally pooled:
    global pooling would make the features invariant to where the goal/walls are in the FOV.
    """
    return nn.Sequential(
        nn.Conv1d(input_channels, out_channels // 2, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv1d(out_channels // 2, out_channels, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2),   # (B, out_channels, num_rays // 2)
        nn.Flatten(1),                 # (B, out_channels * (num_rays // 2))
    )




def orthogonal_init_(agent: nn.Module, actor: nn.Module, critic: nn.Module):
    """
    SB3 / CleanRL initialisation (Huang et al. 2022, "The 37 implementation details of PPO"; Andrychowicz et al.
    2021): orthogonal weights and zero biases. Gain sqrt(2) on every hidden linear / conv layer, 0.01 on the policy's
    output layer (the initial action is ~0 in every state), 1 on the value output and on every other module's last
    layer (aux heads), and gain 1 on the recurrent weights (CleanRL's LSTM PPO). LayerNorms keep their 1 / 0.
    PyTorch's default init shrinks the features layer by layer: in E8 (Nov 26) the untrained embedding gave |x| 0.07
    with 0.010 of it varying over time, so a shared offset swamped the observation signal from the first updates.
    """
    def last_linear(module: nn.Module):
        layers = [m for m in module.modules() if isinstance(m, nn.Linear)]
        return layers[-1] if layers else None

    output_gain = {}
    for head, gain in ((actor, 0.01), (critic, 1.0)):
        if last_linear(head) is not None:
            output_gain[last_linear(head)] = gain
    for child in agent.children():
        if child is not actor and child is not critic and last_linear(child) is not None and child.__class__.__name__.endswith("Head"):
            output_gain[last_linear(child)] = 1.0   # aux heads: depth regression, loop closure logits

    for module in agent.modules():
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.orthogonal_(module.weight, output_gain.get(module, math.sqrt(2)))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.LSTM, nn.GRU)) or module.__class__.__name__ == "LayerNormLSTM":
            for name, param in module.named_parameters(recurse=False):
                if name.startswith("weight"):
                    nn.init.orthogonal_(param, 1.0)
                elif name.startswith("bias"):
                    nn.init.zeros_(param)
