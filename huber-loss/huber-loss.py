def huber_loss(y_true, y_pred, delta=1.0):
    total = 0.0
    for target, prediction in zip(y_true, y_pred):
        error = abs(target - prediction)
        if error <= delta:
            total += 0.5 * error * error
        else:
            total += delta * (error - 0.5 * delta)
    return total / len(y_true)
