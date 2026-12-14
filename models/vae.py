"""Variational Autoencoder (VAE) for ROI-extracted MRI feature representation."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResConvBlock(nn.Module):
    """Two-layer convolutional block with GroupNorm/BatchNorm and SiLU activation."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class ConvolutionalVAE(nn.Module):
    """Convolutional Variational Autoencoder producing a spatial latent grid.

    For input (B, 1, 208, 176), 4 downsampling stages (stride=2) produce a
    (B, latent_dim, 13, 11) latent feature map (143 spatial tokens).
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        latent_dim: int = 128,
    ):
        super().__init__()
        c1, c2, c3, c4 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 4,
        )

        # Encoder: 208x176 -> 104x88 -> 52x44 -> 26x22 -> 13x11
        self.encoder = nn.Sequential(
            ResConvBlock(in_channels, c1, stride=2),
            ResConvBlock(c1, c2, stride=2),
            ResConvBlock(c2, c3, stride=2),
            ResConvBlock(c3, c4, stride=2),
        )

        # Latent distribution parameters (spatial)
        self.conv_mu = nn.Conv2d(c4, latent_dim, kernel_size=1)
        self.conv_logvar = nn.Conv2d(c4, latent_dim, kernel_size=1)

        # Decoder: 13x11 -> 26x22 -> 52x44 -> 104x88 -> 208x176
        self.from_latent = nn.Conv2d(latent_dim, c4, kernel_size=1)
        self.dec4 = ResConvBlock(c4, c3, stride=1)
        self.dec3 = ResConvBlock(c3, c2, stride=1)
        self.dec2 = ResConvBlock(c2, c1, stride=1)
        self.dec1 = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, in_channels, kernel_size=1),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.conv_mu(h)
        logvar = torch.clamp(self.conv_logvar(h), min=-10.0, max=10.0)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, training: bool) -> torch.Tensor:
        if not training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        h = self.from_latent(z)
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.dec4(h)
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.dec3(h)
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.dec2(h)
        h = F.interpolate(h, size=target_hw, mode="bilinear", align_corners=False)
        return self.dec1(h)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar, self.training)
        x_recon = self.decode(z, target_hw=(x.shape[-2], x.shape[-1]))
        return x_recon, mu, logvar, z


def vae_loss(
    x_recon: torch.Tensor,
    x_target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    recon_weight: float = 0.25,
    kl_weight: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute weighted reconstruction + KL divergence loss."""
    recon_loss = F.mse_loss(x_recon, x_target, reduction="mean")
    kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    total_vae = recon_weight * recon_loss + kl_weight * kl_loss
    return total_vae, recon_loss, kl_loss
