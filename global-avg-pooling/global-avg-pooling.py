import numpy as np

def global_avg_pool(x):
    x = np.asarray(x, dtype=float)
    return np.mean(x, axis=(-2, -1))