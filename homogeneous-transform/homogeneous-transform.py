import numpy as np

def apply_homogeneous_transform(T, points):
    def transform(point):
        homogeneous = [point[0], point[1], point[2], 1.0]
        moved = []
        for row in range(3):
            total = 0.0
            for column in range(4):
                total += T[row][column] * homogeneous[column]
            moved.append(total)
        return moved

    if isinstance(points[0], list):
        return np.array([transform(point) for point in points])
    return np.array(transform(points))
