import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import sys

def inspect_mat(file_path):
    print(f"正在读取: {file_path}")
    mat_data = sio.loadmat(file_path)
    
    # 显示所有变量名（排除以 '__' 开头的）
    print("\n文件中的变量:")
    for key in mat_data.keys():
        if not key.startswith('__'):
            print(f"  - {key}")
    
    # 选择第一个非元数据变量进行详细查看
    for key in mat_data.keys():
        if not key.startswith('__'):
            data = mat_data[key]
            print(f"\n变量 '{key}' 的信息:")
            print(f"  类型: {type(data)}")
            print(f"  形状: {data.shape}")
            print(f"  数据类型: {data.dtype}")
            
            # 如果是结构化数组（有字段名）
            if data.dtype.names is not None:
                print("  这是一个结构化数组，包含字段:")
                for name in data.dtype.names:
                    print(f"    - {name}")
                # 尝试提取Y字段
                if 'Y' in data.dtype.names:
                    # data 可能是一个(1,1)的结构，取第一个元素
                    if data.shape == (1,1):
                        y_field = data[0,0]['Y']
                        print(f"\n  Y字段的类型: {type(y_field)}")
                        print(f"  Y字段的形状: {y_field.shape}")
                        # 如果Y本身也是结构体，继续探查
                        if y_field.dtype.names is not None:
                            print("  Y字段包含子字段:")
                            for sub in y_field.dtype.names:
                                print(f"    - {sub}")
                            # 尝试提取信号，通常信号在 'Data' 或 'signal' 中
                            if 'Data' in y_field.dtype.names:
                                signal = y_field[0,0]['Data'].flatten()
                                print(f"  信号长度: {len(signal)}")
                                print(f"  信号前10个值: {signal[:10]}")
                                # 绘制波形
                                plt.figure(figsize=(10,4))
                                plt.plot(signal[:1000])
                                plt.title(f"{key} - Y.Data (前1000点)")
                                plt.show()
                            else:
                                print("  Y字段中未找到'Data'子字段，请手动检查。")
                        else:
                            # 如果Y本身就是数组
                            signal = y_field.flatten()
                            print(f"  信号长度: {len(signal)}")
                            plt.plot(signal[:1000])
                            plt.show()
                    else:
                        print("  变量形状不是(1,1)，请检查结构。")
                else:
                    print("  变量中没有'Y'字段。")
            else:
                # 普通数组，可以计算统计量
                print(f"  总元素数: {data.size}")
                print(f"  最小值: {np.min(data):.4f}")
                print(f"  最大值: {np.max(data):.4f}")
                # 绘制前1000点
                if data.ndim <= 2:
                    flat = data.flatten()
                    plt.plot(flat[:1000])
                    plt.title(f"{key} (前1000点)")
                    plt.show()
            break  # 只查看第一个变量

if __name__ == "__main__":
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = "data/raw/PU/N09_M07_F10/N09_M07_F10_KA04_1.mat"  # 修改为你的PU文件路径
    inspect_mat(file_path)