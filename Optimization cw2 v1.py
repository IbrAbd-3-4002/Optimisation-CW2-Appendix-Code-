import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Synthetic data
np.random.seed(2025)
n, p = 200, 2
X = np.random.randn(n, p) 
true_w = np.array([2.0,-3.0])
logits = X @ true_w
prob = 1 / (1 + np.exp(-logits))
y = (np.random.rand(n) < prob).astype(float)
 
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', alpha=0.7)
plt.title("Synthetic binary data")
plt.xlabel("x1"); plt.ylabel("x2")
plt.show()

