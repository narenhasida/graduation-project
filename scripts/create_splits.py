import os
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def create_cwru_splits(metadata_path, output_path, val_ratio=0.2, random_seed=42):
    """
    为 CWRU 数据集划分训练集和验证集（全部作为源域，不涉及小样本）
    将划分结果写入新的 CSV 文件，包含 'split' 列。
    """
    df = pd.read_csv(metadata_path)
    # 随机划分训练集和验证集
    train_idx, val_idx = train_test_split(
        df.index, test_size=val_ratio, random_state=random_seed, stratify=df['label']
    )
    df['split'] = 'test'   # 默认设为 test（后续微调时再处理）
    df.loc[train_idx, 'split'] = 'train'
    df.loc[val_idx, 'split'] = 'val'
    df.to_csv(output_path, index=False)
    print(f"CWRU splits saved to {output_path}")
    print(f"Train: {len(train_idx)}, Val: {len(val_idx)}")

def create_pu_fewshot_splits(metadata_path, output_dir, shots=[5,10,20], random_seed=42):
    """
    为 PU 数据集生成多个小样本划分文件，每个文件包含 'split' 列（train/test）。
    对于每个 shot，从每个类别中随机抽取 shot 个样本作为训练集，其余作为测试集。
    """
    df = pd.read_csv(metadata_path)
    # 获取类别列表（假设使用 'label' 列作为整数标签，或使用 'fault_type' 列）
    if 'label' in df.columns:
        class_col = 'label'
    else:
        class_col = 'fault_type'
    classes = df[class_col].unique()

    for shot in shots:
        np.random.seed(random_seed)
        train_idx = []
        test_idx = []
        for cls in classes:
            cls_indices = df[df[class_col] == cls].index.tolist()
            if len(cls_indices) < shot:
                print(f"警告：类别 {cls} 样本数 ({len(cls_indices)}) 小于 shot={shot}，将全部用作训练。")
                selected = cls_indices
            else:
                selected = np.random.choice(cls_indices, shot, replace=False).tolist()
            train_idx.extend(selected)
            test_idx.extend([i for i in cls_indices if i not in selected])

        df_shot = df.copy()
        df_shot['split'] = 'test'
        df_shot.loc[train_idx, 'split'] = 'train'
        output_path = os.path.join(output_dir, f'metadata_shot{shot}.csv')
        df_shot.to_csv(output_path, index=False)
        print(f"Shot={shot}: train={len(train_idx)}, test={len(test_idx)} -> {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="生成数据集划分文件")
    parser.add_argument('--cwru_metadata', type=str, default='data/processed/cwru/metadata.csv',
                        help='CWRU metadata.csv 路径')
    parser.add_argument('--cwru_output', type=str, default='data/processed/cwru/metadata_split.csv',
                        help='CWRU 输出文件路径')
    parser.add_argument('--pu_metadata', type=str, default='data/processed/pu/metadata.csv',
                        help='PU metadata.csv 路径')
    parser.add_argument('--pu_output_dir', type=str, default='data/processed/pu',
                        help='PU 输出目录')
    parser.add_argument('--shots', type=int, nargs='+', default=[5,10,20],
                        help='小样本的 shot 数量')
    parser.add_argument('--val_ratio', type=float, default=0.2,
                        help='CWRU 验证集比例')
    args = parser.parse_args()

    # 创建 CWRU 划分
    if os.path.exists(args.cwru_metadata):
        create_cwru_splits(args.cwru_metadata, args.cwru_output, val_ratio=args.val_ratio)
    else:
        print(f"警告：{args.cwru_metadata} 不存在，跳过 CWRU 划分。")

    # 创建 PU 小样本划分
    if os.path.exists(args.pu_metadata):
        os.makedirs(args.pu_output_dir, exist_ok=True)
        create_pu_fewshot_splits(args.pu_metadata, args.pu_output_dir, shots=args.shots)
    else:
        print(f"警告：{args.pu_metadata} 不存在，跳过 PU 划分。")