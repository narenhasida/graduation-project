# === Python 缓存 ===
__pycache__/
*.pyc
*.pyo
*.pyd
.pytest_cache/
.coverage
htmlcov/
*.egg-info/
*.egg
dist/
build/

# === 虚拟环境 ===
venv/
env/
.env
.venv
ENV/
myenv*/

# === 数据集 ===
data/raw/
data/processed/
data/splits/*.csv   
*.mat
*.npy
*.npz
*.h5
*.hdf5
*.csv   
*.pkl
*.joblib

# === 模型权重/检查点 ===
*.pth
*.pt
*.h5
*.onnx
*.engine
*.ckpt
checkpoints/
runs/
weights/
*.log
*.tflite
*.pb

# === 实验记录 ===
experiments/*/logs/
experiments/*/checkpoints/
experiments/*/results/
wandb/
mlruns/
*.tb
*.event

# === 临时文件 ===
tmp/
temp/
*.tmp
*.temp
*.bak
*.cache
*.pid
*.seed
*.pid.lock

# === 配置文件 ===
config/local.yaml
.env
*.secret
*.key

# === Jupyter Notebook 检查点 ===
.ipynb_checkpoints/
*.ipynb_checkpoints/

# === 日志文件 ===
logs/
*.log

# === 编译产物 ===
*.so
*.dylib
*.dll

# === 其他可能产生的文件 ===
*.orig
*.rej
*.swp
*.swo
*~
.DS_Store