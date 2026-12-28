import numpy as np

def q_learning_update(Q, s, a, r, s_next, alpha, gamma):
    best_next = Q[s_next][0]
    for value in Q[s_next]:
        if value > best_next:
            best_next = value
    target = r + gamma * best_next
    table = []
    for row in Q:
        table.append(list(row))
    table[s][a] = table[s][a] + alpha * (target - table[s][a])
    return np.array(table, dtype=float)
