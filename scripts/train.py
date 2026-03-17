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

# 添加项目根目录到系统路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import FaultDataset
from src.models.cnn import SimpleCNN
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

    # 强制转换数值类型（避免 YAML 解析为字符串）
    config['training']['weight_decay'] = float(config['training']['weight_decay'])
    config['training']['learning_rate'] = float(config['training']['learning_rate'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 2. 创建实验目录
    os.makedirs(args.exp_dir, exist_ok=True)
    with open(os.path.join(args.exp_dir, 'config.yaml'), 'w', encoding='utf-8') as f:
        yaml.dump(config, f)

    # 3. 数据加载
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

    # 4. 初始化模型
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

    # 5. 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )

    # 6. SwanLab 初始化（在线模式，需提前登录）
    swanlab.init(
        project="bearing-fault-diagnosis",
        workspace="xiaoxuandi",  # 替换为你的用户名，可选
        experiment_name=os.path.basename(args.exp_dir),
        config=config
    )
    writer = SummaryWriter(log_dir=os.path.join(args.exp_dir, 'logs'))

    # 7. 训练循环
    best_val_acc = 0.0
    best_model_path = os.path.join(args.exp_dir, 'best_model.pth')

    for epoch in range(1, config['training']['epochs'] + 1):
        print(f"\nEpoch {epoch}/{config['training']['epochs']}")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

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
    parser = argparse.ArgumentParser(description="预训练脚本")
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--exp_dir', type=str, required=True, help='实验保存目录')
    args = parser.parse_args()
    main(args)