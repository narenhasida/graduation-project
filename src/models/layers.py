import torch.nn as nn
import torch.nn.functional as F

class LightTransformerBlock(nn.Module):
    """轻量 Transformer Encoder 层 (小维度)"""
    def __init__(self, d_model=64, nhead=4, dim_feedforward=128, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x2 = self.norm1(x)
        attn_out, _ = self.self_attn(x2, x2, x2)
        x = x + self.dropout1(attn_out)
        x2 = self.norm2(x)
        ff_out = self.linear2(self.dropout2(F.relu(self.linear1(x2))))
        x = x + ff_out
        return x