import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.utils.prune as prune
from src.models.hybrid import HybridModel

# 加载模型
model = HybridModel(num_classes=3, input_length=1024)
model.load_state_dict(torch.load('experiments/finetune_shot20/best_model.pth'))
model.eval()

# 对三个卷积层进行通道剪枝（剪枝率 30%）
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Conv1d):
        prune.ln_structured(module, name="weight", amount=0.3, n=1, dim=0)
        prune.remove(module, "weight")  # 使剪枝永久化

# 保存剪枝后的模型
torch.save(model.state_dict(), 'experiments/finetune_shot20/pruned_model.pth')
print("Pruning completed.")