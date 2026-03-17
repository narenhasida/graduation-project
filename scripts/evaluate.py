#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import os
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.hybrid import HybridModel
from src.data.dataset import FaultDataset

def evaluate(exp_dir, metadata_file, data_dir='data/processed/pu'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 构建标签映射
    metadata_path = os.path.join(data_dir, metadata_file)
    meta = pd.read_csv(metadata_path)
    all_labels = sorted(meta['label'].unique())
    label_map = {orig: i for i, orig in enumerate(all_labels)}
    num_classes = len(all_labels)
    print(f"Label mapping: {label_map}, num_classes={num_classes}")

    # 加载模型
    model = HybridModel(num_classes=num_classes, input_length=1024).to(device)
    model.load_state_dict(torch.load(os.path.join(exp_dir, 'best_model.pth'), map_location=device))
    model.eval()

    # 测试集
    test_set = FaultDataset(
        data_dir,
        split='test',
        metadata_file=metadata_file,
        label_map=label_map
    )
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False)

    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            total += y.size(0)
            correct += (pred == y).sum().item()
    acc = correct / total
    print(f"Test accuracy: {acc:.4f}")
    return acc

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_dir', type=str, required=True, help='实验目录')
    parser.add_argument('--metadata_file', type=str, required=True, help='metadata 文件名')
    parser.add_argument('--data_dir', type=str, default='data/processed/pu', help='数据目录')
    args = parser.parse_args()
    evaluate(args.exp_dir, args.metadata_file, args.data_dir)