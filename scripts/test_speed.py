import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import torch
from src.models.hybrid import HybridModel

def test_speed(model, name, device='cpu'):
    model.to(device)
    model.eval()
    dummy_input = torch.randn(1, 1, 1024).to(device)
    # 预热
    for _ in range(10):
        _ = model(dummy_input)
    start = time.time()
    for _ in range(100):
        _ = model(dummy_input)
    end = time.time()
    avg_ms = (end - start) / 100 * 1000
    print(f"{name}: {avg_ms:.2f} ms")

if __name__ == '__main__':
    # 原始模型
    model_orig = HybridModel(num_classes=3, input_length=1024)
    model_orig.load_state_dict(torch.load('experiments/finetune_shot20/best_model.pth', map_location='cpu'))
    test_speed(model_orig, "Original model", device='cpu')

    # 剪枝模型
    model_pruned = HybridModel(num_classes=3, input_length=1024)
    model_pruned.load_state_dict(torch.load('experiments/finetune_shot20/pruned_model.pth', map_location='cpu'))
    test_speed(model_pruned, "Pruned model", device='cpu')

    # 量化模型（直接加载完整对象）
    quantized_model = torch.load('experiments/finetune_shot20/quantized_model.pt', map_location='cpu')
    test_speed(quantized_model, "Quantized model", device='cpu')