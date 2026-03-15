import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class FaultDataset(Dataset):
    """
    通用故障诊断数据集类
    支持从预处理后的文件夹加载 X.npy, y.npy 和 metadata.csv
    可指定 split 列筛选子集（train/val/test）
    支持标签映射 label_map 将原始标签转换为连续整数
    """
    def __init__(self, data_dir, split=None, transform=None, metadata_file='metadata.csv', label_map=None):
        """
        Args:
            data_dir (str): 包含 X.npy, y.npy, metadata.csv 的目录
            split (str, optional): 从 metadata 的 'split' 列中筛选该取值，如 'train', 'val', 'test'。
                                    如果为 None，则使用全部数据。
            transform (callable, optional): 可选的数据增强变换，接受 numpy 数组并返回处理后的数组。
            metadata_file (str): metadata 文件名（默认为 'metadata.csv'）
            label_map (dict, optional): 原始标签到连续整数的映射字典，如 {1:0, 2:1, 4:2}
        """
        self.data_dir = data_dir
        self.split = split
        self.transform = transform

        # 使用内存映射加载大数组，避免一次性占用过多内存
        self.X = np.load(os.path.join(data_dir, 'X.npy'), mmap_mode='r')
        self.y = np.load(os.path.join(data_dir, 'y.npy'), mmap_mode='r')
        self.metadata = pd.read_csv(os.path.join(data_dir, metadata_file))

        if split is not None:
            if 'split' not in self.metadata.columns:
                raise ValueError(f"metadata.csv 中没有 'split' 列，无法按 split={split} 筛选。")
            indices = self.metadata[self.metadata['split'] == split].index
            if len(indices) == 0:
                raise ValueError(f"split='{split}' 没有找到任何样本。")
            self.X = self.X[indices]
            self.y = self.y[indices]
            self.metadata = self.metadata.iloc[indices].reset_index(drop=True)

        # 应用标签映射
        if label_map is not None:
            self.y = np.array([label_map[val] for val in self.y], dtype=np.int64)
        else:
            self.y = self.y.astype(np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx].astype(np.float32)   # (window_size,)
        y = self.y[idx]

        if self.transform:
            x = self.transform(x)

        # 转换为 torch tensor，并添加通道维度 (C, L) 其中 C=1
        x = torch.from_numpy(x).unsqueeze(0)   # (1, window_size)
        return x, y