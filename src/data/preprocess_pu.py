import os
import re
import argparse
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import resample
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# -------------------- 配置参数（可修改） --------------------
DEFAULT_WINDOW_SIZE = 1024          # 窗口长度
DEFAULT_STEP = 512                   # 滑动步长
DEFAULT_TARGET_FS = 12000             # 目标采样率（设为 None 则不降采样）
DEFAULT_RAW_DIR = "data/raw/PU"       # PU 原始数据根目录
DEFAULT_OUTPUT_DIR = "data/processed/pu"

# -------------------- 工具函数 --------------------
def parse_pu_filename(filepath):
    """
    从文件路径中提取元数据
    返回字典，包含：
        condition: 工况字符串 (如 'N09_M07_F10')
        bearing: 轴承代号 (如 'KA04')
        repeat: 重复次数 (int)
        fault_type: 故障类型 (根据前缀映射)
    """
    filename = os.path.basename(filepath)
    base = filename.replace('.mat', '')
    parts = base.split('_')
    # 示例：['N09', 'M07', 'F10', 'KA04', '1']
    if len(parts) < 5:
        return None  # 不符合预期格式

    condition = '_'.join(parts[:3])   # 前三个字段组成工况
    bearing = parts[3]                 # 轴承代号
    try:
        repeat = int(parts[4])
    except ValueError:
        repeat = 0

    # 根据轴承代号判断故障类型
    fault_type = 'unknown'
    if bearing.startswith('KA'):
        fault_type = 'outer_artificial'
    elif bearing.startswith('KI'):
        fault_type = 'inner_artificial'
    elif bearing.startswith('KB'):
        fault_type = 'outer_real'
    elif bearing.startswith('KF'):
        fault_type = 'combined_real'
    elif bearing == 'N':   # 正常数据可能直接是 N
        fault_type = 'normal'
    # 可根据实际数据调整

    return {
        'condition': condition,
        'bearing': bearing,
        'repeat': repeat,
        'fault_type': fault_type
    }

def read_pu_signal(mat_path):
    """
    从 PU 的 .mat 文件中读取振动信号
    返回 (signal, fs) 其中 signal 是一维数组，fs=64000
    """
    data = sio.loadmat(mat_path)
    # 获取与文件名同名的变量（通常是第一个非__开头的变量）
    key = [k for k in data.keys() if not k.startswith('__')][0]
    struct = data[key]

    # PU 数据通常为 (1,1) 的结构化数组
    if struct.shape != (1,1):
        raise ValueError(f"文件 {mat_path} 的结构不是 (1,1)，而是 {struct.shape}")

    # 获取 Y 字段
    y_field = struct[0,0]['Y']
    # 如果 Y 字段不是 (1,1)，则遍历其元素找到包含 'Data' 的项
    if y_field.shape != (1,1):
        # 假设 y_field 是 (1, N) 的结构数组，每个元素是一个结构体
        for i in range(y_field.shape[1]):  # 遍历列
            elem = y_field[0, i]
            # 检查 elem 是否包含 'Data' 字段
            if 'Data' in elem.dtype.names:
                signal = elem['Data'].flatten().astype(np.float64)
                return signal, 64000
        # 如果没有找到 Data 字段，抛出异常
        raise ValueError(f"Y 字段中未找到包含 'Data' 的元素，形状: {y_field.shape}")
    else:
        # 原始情况 (1,1)
        y_elem = y_field[0,0]
        if 'Data' not in y_elem.dtype.names:
            raise ValueError(f"Y 字段中无 'Data' 字段")
        signal = y_elem['Data'].flatten().astype(np.float64)
        return signal, 64000

def downsample(signal, orig_fs, target_fs):
    """
    将信号降采样到目标采样率
    使用 scipy.signal.resample
    """
    if orig_fs == target_fs:
        return signal
    if len(signal) == 0:
        return signal
    num_samples = int(len(signal) * target_fs / orig_fs)
    if num_samples == 0:
        print("警告: 目标点数为0，跳过降采样")
        return signal
    return resample(signal, num_samples)

def sliding_window(signal, window_size, step):
    """
    滑窗分割信号，返回二维数组 (n_windows, window_size)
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
    print("PU 数据集预处理")
    print(f"原始数据目录: {args.raw_dir}")
    print(f"输出目录: {args.output_dir}")
    print(f"窗口大小: {args.window_size}, 步长: {args.step}")
    print(f"目标采样率: {args.target_fs if args.target_fs>0 else '保持原始'} Hz")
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
    all_labels = []
    all_metadata = []

    # 定义标签映射（可根据需要调整）
    label_map = {
        'normal': 0,
        'inner_artificial': 1,
        'outer_artificial': 2,
        'inner_real': 3,
        'outer_real': 4,
        'combined_real': 5,
        'unknown': -1
    }

    target_fs = args.target_fs if args.target_fs > 0 else None

    # 遍历处理每个文件
    for mat_path in tqdm(mat_files, desc="处理文件"):
        # 解析文件名获取元数据
        info = parse_pu_filename(mat_path)
        if info is None:
            print(f"警告: 文件名解析失败，跳过 {mat_path}")
            continue
        if info['fault_type'] == 'unknown':
            print(f"警告: 无法识别的故障类型，跳过 {mat_path}")
            continue

        # 读取信号
        try:
            signal, fs = read_pu_signal(mat_path)
        except Exception as e:
            print(f"错误: 读取 {mat_path} 失败: {e}")
            continue

        # 降采样
        if target_fs is not None and target_fs != fs:
            signal = downsample(signal, fs, target_fs)

        # 滑窗分割
        windows = sliding_window(signal, args.window_size, args.step)
        if len(windows) == 0:
            continue

        # 获取标签
        label = label_map.get(info['fault_type'], -1)
        if label == -1:
            print(f"警告: 未知标签 {info['fault_type']}，跳过 {mat_path}")
            continue

        # 记录每个窗口的元数据
        for i, win in enumerate(windows):
            all_samples.append(win)
            all_labels.append(label)
            metadata_entry = {
                'file': os.path.relpath(mat_path, args.raw_dir),
                'start_idx': i * args.step,
                'condition': info['condition'],
                'bearing': info['bearing'],
                'repeat': info['repeat'],
                'fault_type': info['fault_type'],
                'label': label
            }
            all_metadata.append(metadata_entry)

    print(f"生成样本总数: {len(all_samples)}")

    if len(all_samples) == 0:
        print("没有生成任何样本，请检查数据路径和解析逻辑。")
        return

    # 转换为 numpy 数组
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
    print("保存完成！")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PU 数据集预处理')
    parser.add_argument('--raw_dir', type=str, default=DEFAULT_RAW_DIR,
                        help='原始数据根目录')
    parser.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR,
                        help='输出目录')
    parser.add_argument('--window_size', type=int, default=DEFAULT_WINDOW_SIZE,
                        help='滑窗大小')
    parser.add_argument('--step', type=int, default=DEFAULT_STEP,
                        help='滑动步长')
    parser.add_argument('--target_fs', type=int, default=DEFAULT_TARGET_FS,
                        help='目标采样率，设为0则不降采样')
    args = parser.parse_args()
    main(args)