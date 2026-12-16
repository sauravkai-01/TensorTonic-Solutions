def linear_interpolation(values):
    """
    Returns a copy with every missing value interpolated.
    """
    result = []
    for i in range(len(values)):
        if values[i] is not None:
            result.append(values[i])
            continue
        left = i - 1
        while values[left] is None:
            left -= 1
        right = i + 1
        while values[right] is None:
            right += 1
        t = (i - left) / (right - left)
        result.append(values[left] + t * (values[right] - values[left]))
    return result
