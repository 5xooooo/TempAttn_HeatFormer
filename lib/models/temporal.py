import torch
import torch.nn as nn
from einops import rearrange


class TemporalAttention(nn.Module):
    """Self-attention along the time axis, applied to the decoder output xc.

    Input and output: (B*T, V, C), batch laid out as (b t), i.e. the T frames of
    one sequence are adjacent. Each view attends over its own T frames only.

    The last linear layer starts at zero, so a freshly created module returns
    its input unchanged.
    """

    def __init__(self, dim, hidden_dim=512, heads=8, max_len=64, enable=True):
        super().__init__()
        self.enable = enable
        self.max_len = max_len

        self.norm = nn.LayerNorm(dim)
        self.proj_in = nn.Linear(dim, hidden_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, hidden_dim))
        self.attn = nn.MultiheadAttention(hidden_dim, heads, batch_first=True)
        self.proj_out = nn.Linear(hidden_dim, dim)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, xc, seq_len=None):
        if not self.enable or seq_len is None or seq_len == 1:
            return xc

        n_view = xc.shape[1]
        assert xc.shape[0] % seq_len == 0, \
            f'batch {xc.shape[0]} is not a multiple of seq_len {seq_len}'
        assert seq_len <= self.max_len, \
            f'seq_len {seq_len} is longer than MODEL.TEMPORAL.MAX_LEN {self.max_len}'

        x = rearrange(xc, '(b t) v c -> (b v) t c', t=seq_len)
        h = self.proj_in(self.norm(x)) + self.pos_embed[:, :seq_len]
        h, _ = self.attn(h, h, h, need_weights=False)   # no mask: every frame sees past and future
        x = x + self.proj_out(h)

        return rearrange(x, '(b v) t c -> (b t) v c', v=n_view)
