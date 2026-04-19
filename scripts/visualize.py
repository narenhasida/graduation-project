#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.hybrid import HybridModel
from src.data.dataset import FaultDataset

def plot_attention_map(attention_weights, save_path=None):
    attn = attention_weights[0].mean(dim=0).cpu().numpy()
    plt.figure(figsize=(8, 6))
    plt.imshow(attn, cmap='viridis', aspect='auto')
    plt.colorbar(label='Attention Weight')
    plt.xlabel('Key Position')
    plt.ylabel('Query Position')
    plt.title('Average Attention Heatmap (all heads)')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def grad_cam(model, input_tensor, target_layer, class_idx=None):
    model.eval()
    activations = []
    gradients = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    handle_forward = target_layer.register_forward_hook(forward_hook)
    handle_backward = target_layer.register_full_backward_hook(backward_hook)

    input_tensor = input_tensor.requires_grad_(True)
    output = model(input_tensor)

    if class_idx is None:
        class_idx = output.argmax(dim=1).item()

    model.zero_grad()
    one_hot = torch.zeros_like(output)
    one_hot[0, class_idx] = 1
    output.backward(gradient=one_hot, retain_graph=True)

    handle_forward.remove()
    handle_backward.remove()

    act = activations[0]
    grad = gradients[0]
    weights = grad.mean(dim=-1, keepdim=True)
    cam = (weights * act).sum(dim=1)
    cam = torch.relu(cam)
    cam = cam / (cam.max(dim=-1, keepdim=True)[0] + 1e-8)
    return cam.squeeze(0).detach().cpu().numpy()

def visualize_sample(model, dataset, idx, device, save_dir=None, label_map=None):
    x, y = dataset[idx]
    x = x.unsqueeze(0).to(device)
    model.eval()

    attn_weights = []
    def attn_hook(module, input, output):
        if isinstance(output, tuple) and len(output) > 1:
            attn_weights.append(output[1])

    handle = model.transformer.self_attn.register_forward_hook(attn_hook)
    _ = model(x)
    handle.remove()

    target_layer = model.conv3
    cam = grad_cam(model, x, target_layer)

    signal = x.squeeze().detach().cpu().numpy()
    seq_len = len(signal)

    fig, axes = plt.subplots(3, 1, figsize=(12, 8))

    # 标题显示更有意义的名称
    if label_map is not None:
        reverse_map = {v: k for k, v in label_map.items()}
        orig_label = reverse_map.get(y, y)
        fault_names = {1: 'Inner_Art', 2: 'Outer_Art', 4: 'Outer_Real'}
        title_name = fault_names.get(orig_label, f'Label {y}')
    else:
        title_name = f'Label {y}'

    axes[0].plot(signal, color='blue', linewidth=0.8)
    axes[0].set_title(f'Original Vibration Signal ({title_name})')
    axes[0].set_xlim(0, seq_len)

    cam_resized = np.interp(np.linspace(0, len(cam)-1, seq_len), np.arange(len(cam)), cam)
    axes[1].plot(signal, color='gray', alpha=0.5, linewidth=0.5)
    im = axes[1].scatter(np.arange(seq_len), signal, c=cam_resized, cmap='jet', s=5, alpha=0.7)
    axes[1].set_title('Grad-CAM Activation (conv3)')
    axes[1].set_xlim(0, seq_len)
    plt.colorbar(im, ax=axes[1])

    if attn_weights:
        attn_tensor = attn_weights[0]
        print(f"Debug: attn_tensor.shape = {attn_tensor.shape}")
        if attn_tensor.dim() == 3:
            attn_tensor = attn_tensor[0]
            if attn_tensor.dim() == 3:
                attn = attn_tensor.mean(dim=0).detach().cpu().numpy()
            else:
                attn = attn_tensor.detach().cpu().numpy()
        if attn.ndim == 2:
            axes[2].imshow(attn, cmap='viridis', aspect='auto')
            axes[2].set_title('Transformer Self-Attention Map')
        else:
            axes[2].text(0.5, 0.5, f'Unexpected shape: {attn.shape}', ha='center', va='center')
    else:
        axes[2].text(0.5, 0.5, 'No attention weights', ha='center', va='center')
        axes[2].set_title('Attention Map')

    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, f'vis_sample_{idx}.png'), dpi=300, bbox_inches='tight')
    plt.show()

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    meta = pd.read_csv(os.path.join(args.data_dir, args.metadata_file))
    all_labels = sorted(meta['label'].unique())
    label_map = {orig: i for i, orig in enumerate(all_labels)}
    num_classes = len(all_labels)

    model = HybridModel(num_classes=num_classes, input_length=1024).to(device)
    model.load_state_dict(torch.load(os.path.join(args.exp_dir, 'best_model.pth'), map_location=device))
    model.eval()

    dataset = FaultDataset(
        args.data_dir,
        split='test' if args.split is None else args.split,
        metadata_file=args.metadata_file,
        label_map=label_map
    )

    # 根据参数确定要可视化的索引
    if args.per_class is not None:
        labels = [dataset[i][1] for i in range(len(dataset))]
        unique_labels = sorted(set(labels))
        indices = []
        np.random.seed(42)
        for lbl in unique_labels:
            lbl_indices = [i for i, l in enumerate(labels) if l == lbl]
            selected = np.random.choice(lbl_indices, min(args.per_class, len(lbl_indices)), replace=False)
            indices.extend(selected.tolist())
        print(f"Per-class sampling: {len(indices)} samples across {len(unique_labels)} classes")
    else:
        if args.indices:
            indices = args.indices
        else:
            indices = np.random.choice(len(dataset), min(3, len(dataset)), replace=False)

    for idx in indices:
        print(f"Visualizing sample {idx}...")
        visualize_sample(model, dataset, idx, device, save_dir=args.save_dir, label_map=label_map)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='模型可解释性可视化')
    parser.add_argument('--exp_dir', type=str, required=True)
    parser.add_argument('--metadata_file', type=str, required=True)
    parser.add_argument('--data_dir', type=str, default='data/processed/pu')
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--indices', type=int, nargs='+', help='要可视化的样本索引')
    parser.add_argument('--per_class', type=int, default=None, help='每个类别随机抽取的样本数')
    parser.add_argument('--save_dir', type=str, default='visualizations')
    args = parser.parse_args()
    main(args)