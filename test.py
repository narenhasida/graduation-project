import pandas as pd
for shot in [5,10,20]:
    df = pd.read_csv(f'data/processed/pu/metadata_shot{shot}.csv')
    print(f"Shot {shot}: test samples = {sum(df['split']=='test')}")