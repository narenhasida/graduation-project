import sys
sys.path.append('.')
from src.models.hybrid import HybridModel
model = HybridModel(num_classes=4, input_length=1024)
print(f"总参数量: {sum(p.numel() for p in model.parameters()):,}")