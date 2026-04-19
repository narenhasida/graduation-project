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

# 添加项目根目录到系统路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import FaultDataset
from src.models.hybrid import HybridModel

# 导入 peft 相关
from peft import LoraConfig, get_peft_model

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

    # 强制转换数值类型，并允许命令行覆盖
    config['training']['weight_decay'] = float(config['training']['weight_decay'])
    config['training']['learning_rate'] = args.learning_rate if args.learning_rate is not None else float(config['training']['learning_rate'])
    config['training']['batch_size'] = args.batch_size if args.batch_size is not None else config['training']['batch_size']
    config['training']['epochs'] = args.epochs if args.epochs is not None else config['training']['epochs']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 2. 构建标签映射（确保标签连续）
    metadata_path = os.path.join(config['data']['train_dir'], args.metadata_file)
    meta = pd.read_csv(metadata_path)
    all_labels = sorted(meta['label'].unique())
    label_map = {orig: i for i, orig in enumerate(all_labels)}
    print(f"Label mapping: {label_map}")
    num_classes = len(all_labels)
    config['model']['num_classes'] = num_classes
    print(f"Number of classes: {num_classes}")

    # 3. 创建实验目录
    os.makedirs(args.exp_dir, exist_ok=True)
    # 将 LoRA 超参数记录到 config 中，便于评估时读取
    config['lora_r'] = args.lora_r
    config['lora_alpha'] = args.lora_alpha
    config['target_modules'] = args.target_modules.split(',')
    config['lora_dropout'] = args.lora_dropout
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

    # 可选：打印模型模块名（用于调试）
    if args.print_modules:
        print("\nModel modules:")
        for name, _ in model.named_modules():
            print(f"  {name}")

    # 6. 加载预训练权重（忽略分类头）
    if 'pretrained_path' in config['training']:
        pretrained_path = config['training']['pretrained_path']
        if os.path.exists(pretrained_path):
            pretrained_dict = torch.load(pretrained_path, map_location=device)
            model_dict = model.state_dict()
            pretrained_dict = {k: v for k, v in pretrained_dict.items()
                               if k in model_dict and 'fc' not in k}
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
            print(f"Loaded pretrained weights from {pretrained_path}")
        else:
            print(f"Warning: pretrained path {pretrained_path} not found, training from scratch.")

    # 添加空的 config 属性以兼容 PEFT（关键修复）
    model.config = {}

    # 7. 应用 LoRA
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=args.target_modules.split(','),
        lora_dropout=args.lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 8. 损失和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )

    # 9. SwanLab 初始化
    swanlab.init(
        project="bearing-fault-diagnosis-lora",
        workspace="xiaoxuandi",   # 请替换为你的用户名
        experiment_name=os.path.basename(args.exp_dir),
        config=config
    )
    writer = SummaryWriter(log_dir=os.path.join(args.exp_dir, 'logs'))

    # 10. 训练循环
    best_val_acc = 0.0
    best_model_path = os.path.join(args.exp_dir, 'best_model.pth')
    patience = args.patience
    epochs_no_improve = 0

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

        # 早停逻辑
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # 保存完整的 PeftModel（适配器权重和配置）
            model.save_pretrained(args.exp_dir)   # 生成 adapter_config.json 和 adapter_model.bin
            # 同时保存完整 state_dict 作为备用
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved best model with val_acc {best_val_acc:.4f}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    writer.close()
    swanlab.finish()
    print(f"\nTraining completed. Best val acc: {best_val_acc:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="小样本微调脚本（LoRA版本）")
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--exp_dir', type=str, required=True, help='实验保存目录')
    parser.add_argument('--metadata_file', type=str, default='metadata_shot5.csv',
                        help='metadata 文件名（如 metadata_shot5.csv）')
    # LoRA 超参数
    parser.add_argument('--lora_r', type=int, default=8, help='LoRA 低秩矩阵的秩')
    parser.add_argument('--lora_alpha', type=int, default=32, help='LoRA 缩放参数')
    parser.add_argument('--lora_dropout', type=float, default=0.1, help='LoRA dropout 比率')
    parser.add_argument('--target_modules', type=str, default='out_proj,linear1,linear2',
                        help='目标模块名称，逗号分隔')
    # 训练超参数覆盖
    parser.add_argument('--learning_rate', type=float, default=None, help='学习率（覆盖配置文件）')
    parser.add_argument('--batch_size', type=int, default=None, help='批次大小（覆盖配置文件）')
    parser.add_argument('--epochs', type=int, default=None, help='训练轮数（覆盖配置文件）')
    parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    parser.add_argument('--print_modules', action='store_true', help='打印模型所有模块名（用于调试）')
    args = parser.parse_args()
    main(args)