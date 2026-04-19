#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import os
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.hybrid import HybridModel
from src.data.dataset import FaultDataset

def evaluate(exp_dir, metadata_file, data_dir='data/processed/pu', device=None):
    if device is None:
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

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    # 计算各项指标
    acc = accuracy_score(all_targets, all_preds)
    f1_macro = f1_score(all_targets, all_preds, average='macro')
    f1_weighted = f1_score(all_targets, all_preds, average='weighted')
    precision = precision_score(all_targets, all_preds, average='macro')
    recall = recall_score(all_targets, all_preds, average='macro')

    print("\n========== Evaluation Results ==========")
    print(f"Test Accuracy : {acc:.4f}")
    print(f"Macro F1-Score: {f1_macro:.4f}")
    print(f"Weighted F1   : {f1_weighted:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall   : {recall:.4f}")
    print("\nDetailed Classification Report:")
    print(classification_report(all_targets, all_preds, target_names=[str(l) for l in all_labels]))

    return acc, f1_macro

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_dir', type=str, required=True, help='实验目录')
    parser.add_argument('--metadata_file', type=str, required=True, help='metadata 文件名')
    parser.add_argument('--data_dir', type=str, default='data/processed/pu', help='数据目录')
    args = parser.parse_args()
    evaluate(args.exp_dir, args.metadata_file, args.data_dir)