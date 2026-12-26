import numpy as np

def kfold_split(N, k, shuffle=True, seed=0):
    indices = list(range(N))
    if shuffle:
        indices = np.random.default_rng(seed).permutation(indices).tolist()
    folds = []
    start = 0
    for fold in range(k):
        size = N // k
        if fold < N % k:
            size += 1
        folds.append(indices[start:start + size])
        start += size
    result = []
    for held_out in range(k):
        training = []
        for fold in range(k):
            if fold != held_out:
                training.extend(folds[fold])
        result.append({
            "train_idx": np.array(training, dtype=int),
            "val_idx": np.array(folds[held_out], dtype=int),
        })
    return result
