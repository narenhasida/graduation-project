import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch
import torch.nn as nn
from src.models.layers import LightTransformerBlock 
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

class HybridModel(nn.Module):
    """CNN + 轻量 Transformer 混合模型"""
    def __init__(self, num_classes=4, input_length=1024):
        super().__init__()
        # CNN 骨干（三层卷积，步长2降采样）
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm1d(32)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm1d(64)

        # 经过三层 stride=2 后，序列长度变为 input_length // 8
        self.seq_len = input_length // 8
        self.d_model = 64

        # Transformer 模块（可堆叠多层，这里只用一层）
        self.transformer = LightTransformerBlock(d_model=self.d_model, nhead=4)

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(self.d_model, num_classes)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.relu(self.bn3(self.conv3(x)))   # (B, 64, seq_len)

        # 转为 Transformer 输入格式 (B, seq_len, C)
        x = x.transpose(1, 2)   # (B, seq_len, 64)
        x = self.transformer(x)  # (B, seq_len, 64)
        x = x.transpose(1, 2)   # (B, 64, seq_len)

        x = self.gap(x).squeeze(-1)  # (B, 64)
        x = self.fc(x)
        return x

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == '__main__':
    model = HybridModel()
    print(f"参数量: {count_parameters(model)/1e6:.2f} M")