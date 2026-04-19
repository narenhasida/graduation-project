import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.models.hybrid import HybridModel

# 加载原始模型
model = HybridModel(num_classes=3, input_length=1024)
model.load_state_dict(torch.load('experiments/finetune_shot20/best_model.pth'))
model.eval()

# 动态量化
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear, torch.nn.Conv1d}, dtype=torch.qint8
)

# 保存完整模型对象（不是 state_dict）
torch.save(quantized_model, 'experiments/finetune_shot20/quantized_model.pt')
print("Quantized model saved to experiments/finetune_shot20/quantized_model.pt")