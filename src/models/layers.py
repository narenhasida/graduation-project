import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class LightTransformerBlock(nn.Module):
    """
    轻量 Transformer Encoder 层，支持可选的局部注意力掩码
    """
    def __init__(self, d_model=64, nhead=4, dim_feedforward=128, dropout=0.1,
                 use_local_attn=False, window_size=None):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.use_local_attn = use_local_attn
        self.window_size = window_size

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def _generate_local_mask(self, seq_len, device):
        """
        生成局部注意力掩码：每个位置只能关注窗口内的位置
        mask[i, j] = 0 表示允许关注，-inf 表示屏蔽
        """
        mask = torch.zeros(seq_len, seq_len, device=device)
        for i in range(seq_len):
            left = max(0, i - self.window_size)
            right = min(seq_len, i + self.window_size + 1)
            mask[i, :left] = float('-inf')
            mask[i, right:] = float('-inf')
        return mask

    def forward(self, x, attn_mask=None):
        """
        x: (batch, seq_len, d_model)
        attn_mask: 可选的外部掩码，若为 None 且启用局部注意力，则自动生成
        """
        # 自注意力部分
        residual = x
        x_norm = self.norm1(x)

        if self.use_local_attn and attn_mask is None:
            seq_len = x.size(1)
            attn_mask = self._generate_local_mask(seq_len, x.device)

        attn_out, attn_weights = self.self_attn(x_norm, x_norm, x_norm, attn_mask=attn_mask)
        x = residual + self.dropout1(attn_out)

        # FFN 部分
        residual = x
        x_norm = self.norm2(x)
        ff_out = self.linear2(self.dropout2(F.relu(self.linear1(x_norm))))
        x = residual + ff_out

        return x