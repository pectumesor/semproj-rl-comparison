from typing import Sequence
import torch
import torch.nn as nn
from ..network_utils import build_mlp, build_cnn1d


class MLPObservationEmbeddings(nn.Module):
    """
    Flattens the dict observation (rays + proprio) into a single vector and passes it through an MLP.

    input_dim must equal 7 * num_rays + proprio_dim (4).
    """

    def __init__(self, input_dim: int, hidden_sizes: Sequence[int], out_feature_dim: int,
                 output_activation=nn.Identity, ray_encoder: nn.Module = None):
        super().__init__()
        self.net = build_mlp(input_dim, hidden_sizes, out_feature_dim, output_activation=output_activation)
        # Optional distance encoding (E5), appends its channels before the MLP; input_dim counts them
        self.ray_encoder = ray_encoder

    def forward(self, rays: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        # rays:   (B, num_channels, num_rays)
        # proprio:(B, 4)
        if self.ray_encoder is not None:
            rays = self.ray_encoder(rays)             # (B, C + 2K, R)
        x = torch.cat([rays.flatten(1), proprio], dim=-1)
        return self.net(x)


class CNNObservationEmbeddings(nn.Module):
    """
    Processes the dict observation with two separate streams:
      - rays   → 1-D CNN  → feature vector
      - proprio → small MLP → feature vector
    The two vectors are concatenated and projected to feature_dim.

    Args:
        ray_channels:         input channels of the ray matrix (7 for current env)
        cnn_out_channels:     output channels of the 1-D CNN
        num_rays:             number of rays (length of the ray axis)
        proprio_dim:          length of the proprio vector (4)
        proprio_hidden_sizes: hidden sizes for the proprio MLP
        feature_dim:          output dimension after fusion
    """

    def __init__(
        self,
        ray_channels: int,
        cnn_out_channels: int,
        num_rays: int,
        proprio_dim: int,
        proprio_hidden_sizes: Sequence[int],
        out_feature_dim: int,
        output_activation=nn.Identity,
        ray_encoder: nn.Module = None,
    ):
        super().__init__()
        # Optional distance encoding (E5); ray_channels counts its channels
        self.ray_encoder = ray_encoder
        self.cnn        = build_cnn1d(ray_channels, cnn_out_channels)
        self.proprio_net = build_mlp(proprio_dim, proprio_hidden_sizes, proprio_hidden_sizes[-1])
        self.fusion      = nn.Linear(cnn_out_channels * (num_rays // 2) + proprio_hidden_sizes[-1], out_feature_dim)
        self.output_activation = output_activation()

    def forward(self, rays: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        # rays:    (B, ray_channels, num_rays)
        # proprio: (B, proprio_dim)
        if self.ray_encoder is not None:
            rays = self.ray_encoder(rays)               # (B, C + 2K, R)
        cnn_feat    = self.cnn(rays)                  # (B, cnn_out_channels * (num_rays // 2))
        proprio_feat = self.proprio_net(proprio)       # (B, proprio_hidden_sizes[-1])
        return self.output_activation(self.fusion(torch.cat([cnn_feat, proprio_feat], dim=-1)))  # (B, feature_dim)
