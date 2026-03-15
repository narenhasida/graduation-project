#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import swanlab

# 添加项目根目录到系统路径，以便导入 src 模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import FaultDataset
from src.models.cnn import SimpleCNN
from src.models.hybrid import HybridModel


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个 epoch"""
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
    """验证一个 epoch"""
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

    # 2. 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 3. 创建实验目录
    os.makedirs(args.exp_dir, exist_ok=True)
    # 保存配置文件副本以便追溯
    with open(os.path.join(args.exp_dir, 'config.yaml'), 'w', encoding='utf-8') as f:
        yaml.dump(config, f)

    # 4. 数据加载
    train_dataset = FaultDataset(
        data_dir=config['data']['train_dir'],
        split='train',
        transform=None
    )
    val_dataset = FaultDataset(
        data_dir=config['data']['val_dir'] if config['data'].get('val_dir') else config['data']['train_dir'],
        split='val',
        transform=None
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['training'].get('num_workers', 0),
        pin_memory=True if device.type == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training'].get('num_workers', 0),
        pin_memory=True if device.type == 'cuda' else False
    )

    # 5. 初始化模型
    model_name = config['model']['name']
    if model_name == 'SimpleCNN':
        model = SimpleCNN(
            num_classes=config['model']['num_classes'],
            input_length=config['model']['input_length']
        )
    elif model_name == 'HybridModel':
        model = HybridModel(
            num_classes=config['model']['num_classes'],
            input_length=config['model']['input_length']
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    model = model.to(device)

    # 6. 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training'].get('weight_decay', 0)
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )

    # 7. 初始化 SwanLab（本地模式，不提示登录）
    swanlab.init(
        project="bearing-fault-diagnosis",
        experiment_name=os.path.basename(args.exp_dir),
        config=config
    )
    # 同时保留 TensorBoard 作为备份（可选）
    writer = SummaryWriter(log_dir=os.path.join(args.exp_dir, 'logs'))

    # 8. 训练循环
    best_val_acc = 0.0
    best_model_path = os.path.join(args.exp_dir, 'best_model.pth')

    for epoch in range(1, config['training']['epochs'] + 1):
        print(f"\nEpoch {epoch}/{config['training']['epochs']}")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        # 记录到 SwanLab
        swanlab.log({
            "train/loss": train_loss,
            "train/acc": train_acc,
            "val/loss": val_loss,
            "val/acc": val_acc
        }, step=epoch)

        # 记录到 TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Acc/train', train_acc, epoch)
        writer.add_scalar('Acc/val', val_acc, epoch)

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved best model with val_acc {best_val_acc:.4f}")

    writer.close()
    swanlab.finish()
    print(f"\nTraining completed. Best val acc: {best_val_acc:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="训练脚本")
    parser.add_argument('--config', type=str, required=True,
                        help='配置文件路径 (YAML)')
    parser.add_argument('--exp_dir', type=str, required=True,
                        help='实验保存目录，用于存放模型和日志')
    args = parser.parse_args()
    main(args)