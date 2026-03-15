import pandas as pd
df = pd.read_csv('data/processed/pu/metadata_shot5.csv')
print(df['label'].unique())                  # 输出所有唯一标签值
print(df.groupby('label')['fault_type'].first())  # 显示每个标签对应的故障类型