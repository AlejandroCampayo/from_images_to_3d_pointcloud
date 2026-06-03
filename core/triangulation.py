import numpy as np
from scipy.optimize import least_squares

from core.utils import get_projection_matrix, extract_rows_from_projection_matrix, pi_inv


class Triangulation:
    def __init__(self):
        self.P1 = None
        self.P2 = None

    def refine_3d_points(self, K, C1, R1, C2, R2, xy0_set, xy2_set, X_set_initial):
        self.P1 = get_projection_matrix(K, R1, C1)
        self.P2 = get_projection_matrix(K, R2, C2)

        X_set_refined = []
        for X, uv1, uv2 in zip(X_set_initial, xy0_set, xy2_set):
            X_hom = pi_inv(X)
            denom1 = float(self.P1[2] @ X_hom)
            denom2 = float(self.P2[2] @ X_hom)
            if not np.all(np.isfinite(X_hom)) or abs(denom1) < 1e-8 or abs(denom2) < 1e-8:
                X_set_refined.append(X)
                continue

            try:
                results = least_squares(
                    fun=self.reprojection_error,
                    x0=X_hom,
                    args=(self.P1, self.P2, uv1, uv2),
                    method='trf'
                )
                X_out = results.x
                w = X_out[3]
                if abs(w) < 1e-8 or not np.all(np.isfinite(X_out)):
                    X_set_refined.append(X)
                else:
                    X_set_refined.append(X_out[:3] / w)
            except Exception:
                X_set_refined.append(X)

        return np.array(X_set_refined)

    def reprojection_error(self, X, P1, P2, uv1, uv2):
        P1_1_T, P1_2_T, P1_3_T = extract_rows_from_projection_matrix(P1)
        P2_1_T, P2_2_T, P2_3_T = extract_rows_from_projection_matrix(P2)

        u1, v1 = uv1[0], uv1[1]
        u2, v2 = uv2[0], uv2[1]

        u1_projected = (P1_1_T @ X) / (P1_3_T @ X)
        v1_projected = (P1_2_T @ X) / (P1_3_T @ X)
        u2_projected = (P2_1_T @ X) / (P2_3_T @ X)
        v2_projected = (P2_2_T @ X) / (P2_3_T @ X)

        return np.array([
            (u1 - u1_projected).squeeze(),
            (v1 - v1_projected).squeeze(),
            (u2 - u2_projected).squeeze(),
            (v2 - v2_projected).squeeze()
        ])

    def linear_triangulation(self, K, C1, R1, C2, R2, x1, x2):
        self.P1 = get_projection_matrix(K, R1, C1)
        self.P2 = get_projection_matrix(K, R2, C2)

        P1_1_T, P1_2_T, P1_3_T = extract_rows_from_projection_matrix(self.P1)
        P2_1_T, P2_2_T, P2_3_T = extract_rows_from_projection_matrix(self.P2)

        X_set = []
        for i in range(x1.shape[0]):
            x, y = x1[i, 0], x1[i, 1]
            x_dash, y_dash = x2[i, 0], x2[i, 1]

            A = [
                (y * P1_3_T) - P1_2_T,
                P1_1_T - (x * P1_3_T),
                (y_dash * P2_3_T) - P2_2_T,
                P2_1_T - (x_dash * P2_3_T)
            ]

            A = np.stack(A).reshape(4, 4)
            U, S, VT = np.linalg.svd(A)
            V = VT.T
            X = V[:, -1]
            if abs(X[3]) > 1e-10:
                X_set.append(X[:3] / X[3])
            else:
                X_set.append(X[:3])

        return np.array(X_set)
