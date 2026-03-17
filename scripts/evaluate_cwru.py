import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader
from src.models.hybrid import HybridModel
from src.data.dataset import FaultDataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = HybridModel(num_classes=4, input_length=1024).to(device)
model.load_state_dict(torch.load('experiments/hybrid_pretrain/best_model.pth', map_location=device))
model.eval()

test_set = FaultDataset('data/processed/cwru', split='val', metadata_file='metadata.csv')
test_loader = DataLoader(test_set, batch_size=64, shuffle=False)

correct = 0
total = 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(dim=1)
        total += y.size(0)
        correct += (pred == y).sum().item()
print(f"CWRU test accuracy: {correct/total:.4f}")