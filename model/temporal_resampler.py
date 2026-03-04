import torch
import torch.nn as nn
import math


class TemporalAttentionResampler(nn.Module):
    """Attention-based temporal resampler that maps a variable-length sequence
    (T, D) -> fixed-length (num_out, D).

    Notes:
    - Mask-aware: mask is (T,) with 1 for valid frames and 0 for padding.
    - Uses learnable queries + positional bias for output time slots.
    - Only operates on the temporal dimension (does not change the per-frame feature dim D).
    """

    def __init__(self, in_dim, num_out=180, d_model=256):
        super().__init__()

        self.num_out = num_out

        # linear projection
        self.fc_in = nn.Linear(in_dim, d_model)
        self.fc_out = nn.Linear(d_model, in_dim)

        # learnable queries (num_out slots)
        self.query = nn.Parameter(torch.randn(num_out, d_model))

        # positional bias for output time slots
        self.pos_embed = nn.Parameter(torch.randn(num_out, d_model))

        self.scale = math.sqrt(d_model)

    def forward(self, x, mask):
        """
        x:    (T, D)
        mask: (T,)   1 for valid, 0 for padding (torch.Tensor)
        returns:
          out: (num_out, D)
        """

        # ensure mask is a boolean tensor on same device as x
        if not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask, dtype=torch.bool, device=x.device)
        else:
            mask = mask.to(device=x.device)
            if mask.dtype != torch.bool:
                mask = mask.bool()

        T = x.shape[0]

        # project
        x_proj = self.fc_in(x)  # (T, d)

        Q = self.query + self.pos_embed  # (num_out, d)
        K = x_proj  # (T, d)
        V = x_proj  # (T, d)

        # attention scores: (num_out, T)
        attn = torch.matmul(Q, K.transpose(0, 1)) / self.scale

        # mask padding frames (mask shape -> (1, T) for broadcast)
        attn = attn.masked_fill(mask.unsqueeze(0) == 0, -1e9)

        attn = torch.softmax(attn, dim=-1)

        out = torch.matmul(attn, V)  # (num_out, d)
        out = self.fc_out(out)  # (num_out, D)

        return out
