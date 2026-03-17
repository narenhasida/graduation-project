#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import argparse
import yaml
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import swanlab

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import FaultDataset
from src.models.hybrid import HybridModel


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in tqdm(dataloader, desc='Training', leave=False):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in tqdm(dataloader, desc='Validation', leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main(args):
    # 1. 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 强制转换数值类型
    config['training']['weight_decay'] = float(config['training']['weight_decay'])
    config['training']['learning_rate'] = float(config['training']['learning_rate'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 2. 构建标签映射（确保标签连续）
    metadata_path = os.path.join(config['data']['train_dir'], args.metadata_file)
    meta = pd.read_csv(metadata_path)
    all_labels = sorted(meta['label'].unique())
    label_map = {orig: i for i, orig in enumerate(all_labels)}
    print(f"Label mapping: {label_map}")
    num_classes = len(all_labels)
    config['model']['num_classes'] = num_classes  # 覆盖配置文件中的值
    print(f"Number of classes: {num_classes}")

    # 3. 创建实验目录
    os.makedirs(args.exp_dir, exist_ok=True)
    with open(os.path.join(args.exp_dir, 'config.yaml'), 'w', encoding='utf-8') as f:
        yaml.dump(config, f)

    # 4. 数据加载
    train_dataset = FaultDataset(
        data_dir=config['data']['train_dir'],
        split='train',
        transform=None,
        metadata_file=args.metadata_file,
        label_map=label_map
    )
    val_dataset = FaultDataset(
        data_dir=config['data']['val_dir'],
        split='test',
        transform=None,
        metadata_file=args.metadata_file,
        label_map=label_map
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['training']['num_workers'],
        pin_memory=True if device.type == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training']['num_workers'],
        pin_memory=True if device.type == 'cuda' else False
    )

    # 5. 初始化模型
    model = HybridModel(
        num_classes=num_classes,
        input_length=config['model']['input_length']
    ).to(device)

    # 6. 加载预训练权重（忽略分类头）
    if 'pretrained_path' in config['training']:
        pretrained_path = config['training']['pretrained_path']
        if os.path.exists(pretrained_path):
            pretrained_dict = torch.load(pretrained_path, map_location=device)
            model_dict = model.state_dict()
            # 过滤掉分类头（假设分类头参数名包含 'fc'）
            pretrained_dict = {k: v for k, v in pretrained_dict.items()
                               if k in model_dict and 'fc' not in k}
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
            print(f"Loaded pretrained weights from {pretrained_path}")
        else:
            print(f"Warning: pretrained path {pretrained_path} not found, training from scratch.")

    # 可选：冻结除分类头外的所有层（注释掉以进行全微调）
    # for name, param in model.named_parameters():
    #     if 'fc' not in name:
    #         param.requires_grad = False

    # 7. 损失和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )

    # 8. SwanLab 初始化（在线模式）
    swanlab.init(
        project="bearing-fault-diagnosis",
        workspace="xiaoxuandi",  # 替换为你的用户名
        experiment_name=os.path.basename(args.exp_dir),
        config=config
    )
    writer = SummaryWriter(log_dir=os.path.join(args.exp_dir, 'logs'))

    # 9. 训练循环
    best_val_acc = 0.0
    best_model_path = os.path.join(args.exp_dir, 'best_model.pth')

    for epoch in range(1, config['training']['epochs'] + 1):
        print(f"\nEpoch {epoch}/{config['training']['epochs']}")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        swanlab.log({
            "train/loss": train_loss,
            "train/acc": train_acc,
            "val/loss": val_loss,
            "val/acc": val_acc
        }, step=epoch)

        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Acc/train', train_acc, epoch)
        writer.add_scalar('Acc/val', val_acc, epoch)

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved best model with val_acc {best_val_acc:.4f}")

    writer.close()
    swanlab.finish()
    print(f"\nTraining completed. Best val acc: {best_val_acc:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="小样本微调脚本")
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--exp_dir', type=str, required=True, help='实验保存目录')
    parser.add_argument('--metadata_file', type=str, default='metadata_shot5.csv',
                        help='metadata 文件名（如 metadata_shot5.csv）')
    args = parser.parse_args()
    main(args)