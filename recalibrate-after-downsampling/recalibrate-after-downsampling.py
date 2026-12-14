import numpy as np

def recalibrate_after_downsampling(p, negative_keep_rate):
    corrected = []
    for score in p:
        kept_negatives = (1.0 - score) / negative_keep_rate
        corrected.append(score / (score + kept_negatives))
    return np.array(corrected, dtype=float)
