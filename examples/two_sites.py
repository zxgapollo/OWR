"""The two-site example of Fig. 3, solved exactly in two dimensions.

Both sites move by (1, 1). Each observes one axis only: T1 = diag(1, 0) and
T2 = diag(0, 1). Local solving leaves the unobserved component at zero. Joint
solving recovers the full translation, and the best scalar transfer does not.
"""
import numpy as np

T = np.array([np.diag([1.0, 0.0]), np.diag([0.0, 1.0])])
motion = np.ones(2)
damping = 0.1
m = T @ motion

A = T + damping * np.eye(2)
D = damping * np.linalg.inv(A)                        # transfer weights
local = np.linalg.solve(A, m[..., None])[..., 0]      # Eq. 6

H = (D @ T).sum(0)                                    # Schur complement, Gamma = 0
g = (D @ m[..., None])[..., 0].sum(0)
shared = np.linalg.solve(H, g)

scalar = local + np.trace(D, axis1=1, axis2=2)[:, None] / 2 * shared
joint = local + D @ shared

print("shared translation ", shared)
print("weights at site 1  ", D[0].diagonal(), "= (1/11, 1)")
print("LPR at site 1      ", local[0], "= (10/11, 0)")
print("scalar at site 1   ", scalar[0], "= (16/11, 6/11)")
print("OWR at site 1      ", joint[0], "= (1, 1)")
