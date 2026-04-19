import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.models.hybrid import HybridModel

model = HybridModel(num_classes=3, input_length=1024)
model.load_state_dict(torch.load('experiments/finetune_shot20/best_model.pth', map_location='cpu'))
model.eval()

dummy_input = torch.randn(1, 1, 1024)
torch.onnx.export(
    model, dummy_input, "model.onnx",
    input_names=['input'], output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
    opset_version=11
)
print("ONNX model exported to model.onnx")