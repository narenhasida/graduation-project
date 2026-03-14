import os
import re
import argparse
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import signal
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# -------------------- 配置参数 --------------------
# 默认值，可通过命令行参数覆盖
DEFAULT_WINDOW_SIZE = 1024      # 窗口长度
DEFAULT_STEP = 512               # 滑动步长
DEFAULT_TARGET_FS = 12000        # 目标采样率（统一为12kHz）
DEFAULT_OUTPUT_DIR = "data/processed/cwru"
DEFAULT_RAW_DIR = "data/raw/CWRU"

# -------------------- 工具函数 --------------------
def parse_cwru_filepath(filepath):
    """
    从文件路径中提取元数据
    返回字典，包含：
        location: 'DE' 或 'FE'
        sampling: '12k' 或 '48k'
        rpm: 转速 (int)
        fault_type: 'normal', 'inner', 'ball', 'outer'
        diameter: 故障直径 (float), 正常为0.0
        position: 外圈故障位置 (3/6/12)，非外圈为0
    """
    parts = filepath.split(os.sep)
    filename = os.path.basename(filepath)

    info = {
        'location': 'unknown',
        'sampling': 'unknown',
        'rpm': None,
        'fault_type': 'unknown',
        'diameter': 0.0,
        'position': 0
    }

    # 1. 确定位置和采样率
    if '12DriveEndFault' in filepath:
        info['location'] = 'DE'
        info['sampling'] = '12k'
    elif '12FanEndFault' in filepath:
        info['location'] = 'FE'
        info['sampling'] = '12k'
    elif '48DriveEndFault' in filepath:
        info['location'] = 'DE'
        info['sampling'] = '48k'
    else:
        # 无法识别，跳过或警告
        pass

    # 2. 提取转速 (路径中出现的 1730, 1750, 1772, 1797)
    for part in parts:
        if part.isdigit() and int(part) in [1730, 1750, 1772, 1797]:
            info['rpm'] = int(part)
            break

    # 3. 正常数据
    if 'NormalBaseline' in filepath or 'Normal.mat' in filename:
        info['fault_type'] = 'normal'
        return info

    # 4. 故障文件：文件名格式如 "0.007-Ball.mat" 或 "0.007-OuterRace3.mat"
    base = filename.replace('.mat', '')
    parts_name = base.split('-')
    if len(parts_name) == 2:
        diam_str, fault_str = parts_name
        try:
            info['diameter'] = float(diam_str)
        except ValueError:
            info['diameter'] = 0.0

        if 'Ball' in fault_str:
            info['fault_type'] = 'ball'
        elif 'InnerRace' in fault_str:
            info['fault_type'] = 'inner'
        elif 'OuterRace' in fault_str:
            info['fault_type'] = 'outer'
            # 提取外圈位置
            pos_match = re.search(r'OuterRace(\d+)', fault_str)
            if pos_match:
                info['position'] = int(pos_match.group(1))
        else:
            info['fault_type'] = 'unknown'
    else:
        # 不符合预期格式，记录为 unknown
        info['fault_type'] = 'unknown'

    return info

def read_vibration_signal(mat_path):
    """
    从 .mat 文件中读取振动信号
    尝试常见的变量名：'DE', 'FE', 'X', 'Y', 'vibration'
    返回 (signal, fs) 其中 signal 是一维数组，fs 是采样率（根据路径判断）
    """
    data = sio.loadmat(mat_path)
    signal = None
    for key in ['DE', 'FE', 'X', 'Y', 'vibration']:
        if key in data:
            arr = data[key]
            if arr.size > 0:
                signal = arr.flatten().astype(np.float64)
                break
    if signal is None:
        # 如果没找到，取第一个非元数据的变量（谨慎使用）
        for key in data:
            if not key.startswith('__') and isinstance(data[key], np.ndarray):
                signal = data[key].flatten().astype(np.float64)
                break
    if signal is None:
        raise ValueError(f"无法从 {mat_path} 读取振动信号")

    # 根据路径判断采样率（用于后续降采样）
    if '48k' in mat_path or '48DriveEndFault' in mat_path:
        fs = 48000
    else:
        fs = 12000   # 默认12k
    return signal, fs

def downsample(signal, orig_fs, target_fs):
    """
    将信号降采样到目标采样率
    使用 scipy.signal.resample（基于FFT）
    """
    if orig_fs == target_fs:
        return signal
    if len(signal) == 0:
        return signal  # 空信号直接返回
    from scipy.signal import resample
    num_samples = int(len(signal) * target_fs / orig_fs)
    if num_samples == 0:
        # 目标点数太少，可能是信号过短，返回原信号或空
        print(f"警告: 目标点数 {num_samples} 为0，跳过降采样")
        return signal
    resampled = resample(signal, num_samples)
    return resampled

def sliding_window(signal, window_size, step):
    """
    滑窗分割信号
    返回二维数组 (n_windows, window_size)
    """
    n = len(signal)
    if n < window_size:
        return np.array([])
    windows = []
    start = 0
    while start + window_size <= n:
        windows.append(signal[start:start+window_size])
        start += step
    return np.array(windows)

# -------------------- 主处理函数 --------------------
def main(args):
    print("="*50)
    print("CWRU 数据集预处理")
    print(f"原始数据目录: {args.raw_dir}")
    print(f"输出目录: {args.output_dir}")
    print(f"窗口大小: {args.window_size}, 步长: {args.step}")
    print(f"目标采样率: {args.target_fs} Hz")
    print("="*50)

    os.makedirs(args.output_dir, exist_ok=True)

    # 收集所有 .mat 文件
    mat_files = []
    for root, dirs, files in os.walk(args.raw_dir):
        for file in files:
            if file.endswith('.mat'):
                mat_files.append(os.path.join(root, file))
    print(f"找到 {len(mat_files)} 个 .mat 文件")

    # 用于累积样本和元数据
    all_samples = []
    all_labels = []   # 整数标签
    all_metadata = [] # 字典列表，稍后转为 DataFrame

    # 定义标签映射（可根据需要调整）
    label_map = {'normal': 0, 'inner': 1, 'ball': 2, 'outer': 3, 'unknown': -1}

    # 遍历处理每个文件
    for mat_path in tqdm(mat_files, desc="处理文件"):
        # 解析元数据
        info = parse_cwru_filepath(mat_path)
        if info['fault_type'] == 'unknown':
            print(f"警告: 无法识别故障类型，跳过文件 {mat_path}")
            continue

        # 读取信号
        try:
            signal, orig_fs = read_vibration_signal(mat_path)
            if len(signal) == 0:
                print(f"警告: {mat_path} 信号长度为0，跳过")
                continue
        except Exception as e:
            print(f"错误: 读取 {mat_path} 失败: {e}")
            continue

        # 降采样到统一采样率（如果必要）
        if args.target_fs is not None and args.target_fs > 0 and orig_fs != args.target_fs:
            signal = downsample(signal, orig_fs, args.target_fs)

        # 滑窗分割
        windows = sliding_window(signal, args.window_size, args.step)
        if len(windows) == 0:
            continue

        # 为每个窗口生成标签（相同）
        label = label_map.get(info['fault_type'], -1)
        if label == -1:
            print(f"警告: 未知标签 {info['fault_type']}，跳过文件 {mat_path}")
            continue

        # 记录每个窗口的元数据（起始索引可选）
        for i, win in enumerate(windows):
            all_samples.append(win)
            all_labels.append(label)
            metadata_entry = {
                'file': os.path.relpath(mat_path, args.raw_dir),  # 相对路径
                'start_idx': i * args.step,   # 窗口在原始信号中的起始索引（降采样后）
                'rpm': info['rpm'],
                'fault_type': info['fault_type'],
                'diameter': info['diameter'],
                'position': info['position'],
                'location': info['location'],
                'sampling': info['sampling'],
                'label': label
            }
            all_metadata.append(metadata_entry)

    print(f"生成样本总数: {len(all_samples)}")

    # 转换为 numpy 数组
    if len(all_samples) == 0:
        print("没有生成任何样本，请检查数据路径和解析逻辑。")
        return

    X = np.array(all_samples, dtype=np.float32)
    y = np.array(all_labels, dtype=np.int32)
    df = pd.DataFrame(all_metadata)

    # 保存文件
    np.save(os.path.join(args.output_dir, 'X.npy'), X)
    np.save(os.path.join(args.output_dir, 'y.npy'), y)
    df.to_csv(os.path.join(args.output_dir, 'metadata.csv'), index=False)

    print(f"样本数组形状: {X.shape}")
    print(f"标签数组形状: {y.shape}")
    print(f"类别分布:\n{df['fault_type'].value_counts()}")
    print(f"保存完成！")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CWRU 数据集预处理')
    parser.add_argument('--raw_dir', type=str, default=DEFAULT_RAW_DIR,
                        help='原始数据根目录')
    parser.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR,
                        help='输出目录')
    parser.add_argument('--window_size', type=int, default=DEFAULT_WINDOW_SIZE,
                        help='滑窗大小')
    parser.add_argument('--step', type=int, default=DEFAULT_STEP,
                        help='滑动步长')
    parser.add_argument('--target_fs', type=int, default=DEFAULT_TARGET_FS,
                        help='目标采样率，设为 None 则保持原始采样率')
    args = parser.parse_args()

    # 如果不想降采样，可以将 target_fs 设置为 None，但需要在代码中处理
    # 这里简单处理：如果 target_fs <=0 则保持原始
    if args.target_fs <= 0:
        args.target_fs = None

    main(args)