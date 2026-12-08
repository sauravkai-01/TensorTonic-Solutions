import numpy as np

def streaming_minmax(D, batches, eps=1e-8):
    running_min = np.full(D, np.inf, dtype=float)
    running_max = np.full(D, -np.inf, dtype=float)
    normalized_batches = []
    for batch in batches:
        batch = np.asarray(batch, dtype=float)
        running_min = np.minimum(running_min, np.min(batch, axis=0))
        running_max = np.maximum(running_max, np.max(batch, axis=0))
        scale = np.maximum(running_max - running_min, eps)
        normalized_batches.append((batch - running_min) / scale)
    return {"normalized_batches": normalized_batches, "min": running_min, "max": running_max}