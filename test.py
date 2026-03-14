import numpy as np
import matplotlib.pyplot as plt

X = np.load('data/processed/pu/X.npy')
y = np.load('data/processed/pu/y.npy')
print(X.shape, y.shape)
plt.plot(X[0])
plt.title(f'Label: {y[0]}')
plt.show()