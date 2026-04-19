# transforms.py
import numpy as np
import torch

class AddGaussianNoise:
    """添加高斯噪声"""
    def __init__(self, std=0.01):
        self.std = std

    def __call__(self, signal):
        noise = np.random.normal(0, self.std, size=signal.shape)
        return signal + noise

class TimeMasking:
    """随机遮盖一段连续时间步（类似 SpecAugment）"""
    def __init__(self, mask_ratio=0.1):
        self.mask_ratio = mask_ratio

    def __call__(self, signal):
        length = len(signal)
        mask_len = int(length * self.mask_ratio)
        start = np.random.randint(0, length - mask_len)
        signal = signal.copy()
        signal[start:start+mask_len] = 0
        return signal

class Scaling:
    """随机缩放振幅"""
    def __init__(self, scale_range=(0.9, 1.1)):
        self.scale_range = scale_range

    def __call__(self, signal):
        scale = np.random.uniform(*self.scale_range)
        return signal * scale

class Compose:
    """组合多个增强"""
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, signal):
        for t in self.transforms:
            signal = t(signal)
        return signal