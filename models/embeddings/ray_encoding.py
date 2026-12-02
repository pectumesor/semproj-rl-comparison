import numpy as np
import torch
import torch.nn as nn


class RayDistanceEncoding(nn.Module):
    """
    Re-encodes every ray's normalised distance d (channel 3, in [0, 1]) in another basis and appends it to the
    rays as 2K extra channels (E5, "how it is seen"). The raw channels stay, so an encoding adds a basis and
    hides nothing:

        sinusoid  sin / cos(2π d / λ_k), K wavelengths log-spaced from max_wavelength down to min_wavelength
                  (multi-scale bands, Gyenes et al. 2026; the transformer / NeRF positional code over a scalar)
        rff       sin / cos(2π b_k d), b_k ~ N(0, sigma²) drawn once (Gaussian random Fourier features,
                  Tancik et al. 2020; Yang et al. 2022 for RL inputs)
        linear    learned 1x1 lift of d to 2K channels: the control for "more input channels" without the
                  sinusoidal basis (a linear map of d, so it adds parameters but no new function of d)

    It only re-expresses what the ray already measures, so it can change how fast the agent learns, not how
    much the task asks it to remember (Ni et al. 2023). Works on (B, C, R) and frame-stacked (B, F, C, R) rays,
    channels on dim -2.
    """

    def __init__(self, kind: str, bands: int, channel: int = 3, min_wavelength: float = 0.05,
                 max_wavelength: float = 2.0, sigma: float = 4.0, seed: int = 0):
        super().__init__()
        if kind not in ("sinusoid", "rff", "linear"):
            raise ValueError(f"Unknown distance encoding {kind}")
        self.kind = kind
        self.channel = channel
        self.extra_channels = 2 * bands
        if kind == "sinusoid":
            wavelengths = np.geomspace(max_wavelength, min_wavelength, bands)
            self.register_buffer("frequencies", torch.tensor(1.0 / wavelengths, dtype=torch.float32))   # (K,)
        elif kind == "rff":
            # Own generator, so the frequencies are the same in every RL seed and don't shift the seed's stream
            generator = torch.Generator().manual_seed(seed)
            self.register_buffer("frequencies", sigma * torch.randn(bands, generator=generator))         # (K,)
        else:
            self.lift = nn.Linear(1, self.extra_channels)

    def forward(self, rays: torch.Tensor) -> torch.Tensor:
        d = rays[..., self.channel:self.channel + 1, :]                          # (..., 1, R)
        if self.kind == "linear":
            extra = self.lift(d.transpose(-1, -2)).transpose(-1, -2)               # (..., 2K, R)
        else:
            phase = 2 * np.pi * self.frequencies[:, None] * d                      # (..., K, R)
            extra = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-2)        # (..., 2K, R)
        return torch.cat([rays, extra], dim=-2)                                    # (..., C + 2K, R)


def create_ray_encoder(cfg):
    """The observation's distance encoding (observation.distance_encoding), None for kind=none (as before)."""
    enc = cfg.observation.get("distance_encoding", None)
    if enc is None or enc.kind == "none":
        return None
    return RayDistanceEncoding(kind=enc.kind, bands=enc.bands, min_wavelength=enc.min_wavelength,
                               max_wavelength=enc.max_wavelength, sigma=enc.sigma, seed=enc.seed)
