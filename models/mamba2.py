"""Pure-PyTorch Mamba-2 (Structured State Space Duality, SSD) implementation.

Uses Mamba-2's chunked SSD formulation (Dao & Gu, 2024):
- Splits the sequence into chunks of size `chunk_size` (default 16)
- Computes intra-chunk interactions in parallel via masked quadratic SSD attention
- Scans inter-chunk hidden states over only (L / chunk_size) chunks
This is mathematically equivalent to the full SSD recurrence while being >10x faster
on Windows + CUDA PyTorch without requiring Linux-only Triton/C++ extensions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm * self.weight


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """Compute stable lower-triangular segment sum for SSD decay matrix L.

    Args:
        x: (..., C) tensor of log-decay steps (dt * A <= 0)
    Returns:
        (..., C, C) tensor where entry [i, j] = sum_{k=j+1}^i x_k for i >= j, else -inf.
    """
    c = x.size(-1)
    x_cumsum = torch.cumsum(x, dim=-1)
    x_segsum = x_cumsum.unsqueeze(-1) - x_cumsum.unsqueeze(-2)
    mask = torch.tril(torch.ones(c, c, device=x.device, dtype=torch.bool), diagonal=0)
    return x_segsum.masked_fill(~mask, -float("inf"))


class Mamba2Block(nn.Module):
    """Mamba-2 Structured State Space Duality (SSD) block with chunked parallel scan."""

    def __init__(
        self,
        d_model: int = 128,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 32,
        chunk_size: int = 16,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = expand * d_model
        assert (
            self.d_inner % headdim == 0
        ), f"d_inner ({self.d_inner}) must be divisible by headdim ({headdim})"
        self.headdim = headdim
        self.n_heads = self.d_inner // headdim
        self.chunk_size = chunk_size

        # Project input to [z, x, B, C, dt]
        d_in_proj = 2 * self.d_inner + 2 * self.d_state + self.n_heads
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False)

        # Causal depthwise 1D convolution over (x, B, C)
        conv_dim = self.d_inner + 2 * self.d_state
        self.conv1d = nn.Conv1d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=conv_dim,
            bias=True,
        )

        # Learnable SSD parameters
        A_init = torch.empty(self.n_heads).uniform_(1.0, 16.0)
        self.A_log = nn.Parameter(torch.log(A_init))
        self.dt_bias = nn.Parameter(torch.zeros(self.n_heads))
        self.D = nn.Parameter(torch.ones(self.n_heads))

        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def _ssd_chunked(
        self,
        x_h: torch.Tensor,
        B_h: torch.Tensor,
        C_h: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
    ) -> torch.Tensor:
        """Exact chunked SSD algorithm in float32.

        x_h: (B, L, H, P), B_h: (B, L, N), C_h: (B, L, N), dt: (B, L, H), A: (H,)
        """
        bsz, seq_len, n_heads, headdim = x_h.shape
        d_state = B_h.size(-1)
        cs = self.chunk_size

        pad_len = (cs - (seq_len % cs)) % cs
        if pad_len > 0:
            x_h = F.pad(x_h, (0, 0, 0, 0, 0, pad_len))
            B_h = F.pad(B_h, (0, 0, 0, pad_len))
            C_h = F.pad(C_h, (0, 0, 0, pad_len))
            dt = F.pad(dt, (0, 0, 0, pad_len))

        n_chunks = (seq_len + pad_len) // cs

        # Scale x by dt: x_scaled = x_h * dt
        x_scaled = x_h * dt.unsqueeze(-1)  # (B, L_pad, H, P)
        dtA = dt * A.view(1, 1, n_heads)   # (B, L_pad, H) <= 0

        # Reshape into chunks: (B, K, C, ...)
        X_c = x_scaled.view(bsz, n_chunks, cs, n_heads, headdim)
        B_c = B_h.view(bsz, n_chunks, cs, d_state)
        C_c = C_h.view(bsz, n_chunks, cs, d_state)
        dtA_c = dtA.view(bsz, n_chunks, cs, n_heads).permute(0, 3, 1, 2)  # (B, H, K, C)

        # 1. Intra-chunk (diagonal blocks): L_mat[i, j] = exp(sum_{k=j+1}^i dtA_k)
        L_mat = torch.exp(_segsum(dtA_c))  # (B, H, K, C, C)
        # CB: (B, K, C, C) = C_c @ B_c^T
        CB = torch.einsum("bkcn,bkdn->bkcd", C_c, B_c)
        # Y_diag: (B, K, C, H, P)
        Y_diag = torch.einsum("bhkcd,bkcd,bkdhp->bkchp", L_mat, CB, X_c)

        # 2. Chunk states: contribution of each chunk to its end state
        # decay_to_end[b, h, k, c] = exp(sum_{m=c+1}^{C-1} dtA_m)
        dtA_cumsum = torch.cumsum(dtA_c, dim=-1)  # (B, H, K, C)
        decay_to_end = torch.exp(dtA_cumsum[..., -1:] - dtA_cumsum)  # (B, H, K, C)
        # chunk_states[b, k, h, p, n] = sum_c decay_to_end * B_c * X_c
        chunk_states = torch.einsum(
            "bhkc,bkcn,bkchp->bkhpn", decay_to_end, B_c, X_c
        )

        # 3. Inter-chunk recurrence over only n_chunks steps (e.g. 9 steps for L=143)
        chunk_decay = torch.exp(dtA_cumsum[..., -1])  # (B, H, K)
        h_prev = torch.zeros(
            bsz, n_heads, headdim, d_state, device=x_h.device, dtype=torch.float32
        )
        prev_states = []
        for k in range(n_chunks):
            prev_states.append(h_prev)
            h_prev = h_prev * chunk_decay[:, :, k].unsqueeze(-1).unsqueeze(-1) + chunk_states[:, k]
        prev_states = torch.stack(prev_states, dim=1)  # (B, K, H, P, N)

        # 4. Off-diagonal (inter-chunk -> intra-chunk output)
        decay_from_start = torch.exp(dtA_cumsum)  # (B, H, K, C)
        Y_off = torch.einsum(
            "bhkc,bkcn,bkhpn->bkchp", decay_from_start, C_c, prev_states
        )

        Y = (Y_diag + Y_off).reshape(bsz, n_chunks * cs, n_heads, headdim)
        if pad_len > 0:
            Y = Y[:, :seq_len]
        return Y

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Forward pass on sequence u of shape (B, L, d_model)."""
        bsz, seq_len, _ = u.shape

        proj = self.in_proj(u)
        z, xbc, dt = torch.split(
            proj,
            [self.d_inner, self.d_inner + 2 * self.d_state, self.n_heads],
            dim=-1,
        )

        # Causal depthwise Conv1d + SiLU
        xbc_t = xbc.transpose(1, 2)
        xbc_conv = self.conv1d(xbc_t)[:, :, :seq_len].transpose(1, 2)
        xbc_act = F.silu(xbc_conv)

        x, B_ssm, C_ssm = torch.split(
            xbc_act, [self.d_inner, self.d_state, self.d_state], dim=-1
        )

        x_h = x.view(bsz, seq_len, self.n_heads, self.headdim).float()
        B_h = B_ssm.float()
        C_h = C_ssm.float()
        dt_val = F.softplus(dt.float() + self.dt_bias.float())
        A = -torch.exp(self.A_log.float())

        y = self._ssd_chunked(x_h, B_h, C_h, dt_val, A)
        y = y + x_h * self.D.float().view(1, 1, self.n_heads, 1)
        y = y.reshape(bsz, seq_len, self.d_inner).to(u.dtype)

        y = self.norm(y) * F.silu(z)
        return self.out_proj(y)


class Mamba2Encoder(nn.Module):
    """Stack of residual Mamba-2 layers with LayerNorm and Dropout."""

    def __init__(
        self,
        d_model: int = 128,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm": nn.LayerNorm(d_model),
                        "mamba": Mamba2Block(
                            d_model=d_model,
                            d_state=d_state,
                            d_conv=d_conv,
                            expand=expand,
                            headdim=headdim,
                        ),
                        "drop": nn.Dropout(dropout),
                    }
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = x + layer["drop"](layer["mamba"](layer["norm"](x)))
        return self.norm_out(x)
