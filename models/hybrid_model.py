"""Hybrid VAE + Mamba-2 architecture for Parkinson's Disease MRI classification."""

from typing import Dict, Tuple

import torch
import torch.nn as nn

from .mamba2 import Mamba2Encoder
from .vae import ConvolutionalVAE


class HybridVAEMamba2(nn.Module):
    """Unified Hybrid VAE + Mamba-2 classifier.

    Pipeline:
        ROI-Extracted MRI (B, 1, H, W)
        -> VAE Encoder -> mu, logvar -> reparameterized latent grid z (B, latent_dim, H/16, W/16)
        -> Flatten to spatial latent token sequence (B, L, d_model) + pos_embed
        -> Mamba-2 Encoder (L tokens)
        -> Global Average + Max Pooling -> Classification Head -> Logits (B, num_classes)
    """

    def __init__(
        self,
        image_size: Tuple[int, int] = (208, 176),
        in_channels: int = 1,
        num_classes: int = 3,
        vae_base_channels: int = 32,
        latent_dim: int = 128,
        mamba_d_model: int = 128,
        mamba_d_state: int = 64,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
        mamba_headdim: int = 32,
        mamba_num_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.vae = ConvolutionalVAE(
            in_channels=in_channels,
            base_channels=vae_base_channels,
            latent_dim=latent_dim,
        )

        n_tokens = (image_size[0] // 16) * (image_size[1] // 16)
        self.latent_proj = (
            nn.Linear(latent_dim, mamba_d_model)
            if latent_dim != mamba_d_model
            else nn.Identity()
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, mamba_d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.mamba2 = Mamba2Encoder(
            d_model=mamba_d_model,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            headdim=mamba_headdim,
            num_layers=mamba_num_layers,
            dropout=dropout,
        )

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(mamba_d_model * 2, mamba_d_model),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(mamba_d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_recon, mu, logvar, z = self.vae(x)

        # (B, latent_dim, H', W') -> (B, L, latent_dim)
        seq = z.flatten(2).transpose(1, 2)
        seq = self.latent_proj(seq)
        seq = seq + self.pos_embed[:, : seq.size(1), :]

        # Mamba-2 sequence modeling over latent tokens
        mamba_out = self.mamba2(seq)  # (B, L, d_model)

        # Global mean + max pooling across latent sequence
        pooled_mean = mamba_out.mean(dim=1)
        pooled_max = mamba_out.max(dim=1).values
        feat = torch.cat([pooled_mean, pooled_max], dim=-1)

        logits = self.head(feat)
        return {
            "logits": logits,
            "x_recon": x_recon,
            "mu": mu,
            "logvar": logvar,
            "latent_features": mamba_out,
        }
