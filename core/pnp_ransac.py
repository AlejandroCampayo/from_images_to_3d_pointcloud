import cv2
import numpy as np


class PnpRansac:
    def get_refined_pose(self, K, X, x, num_iterations, threshold):
        X_f = np.ascontiguousarray(X[:, :3].astype(np.float64))
        x_f = np.ascontiguousarray(x[:, :2].astype(np.float64))
        K_f = K.astype(np.float64)

        if X_f.shape[0] < 6:
            return None

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            objectPoints=X_f,
            imagePoints=x_f,
            cameraMatrix=K_f,
            distCoeffs=None,
            iterationsCount=num_iterations,
            reprojectionError=threshold,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success or inliers is None:
            return None

        n_inliers = len(inliers)
        min_inliers = max(6, int(0.10 * len(X_f)))
        if n_inliers < min_inliers:
            return None

        inlier_idx = inliers.ravel()
        try:
            ok2, rvec2, tvec2 = cv2.solvePnP(
                X_f[inlier_idx], x_f[inlier_idx], K_f, None,
                rvec=rvec.copy(), tvec=tvec.copy(),
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if ok2:
                rvec, tvec = rvec2, tvec2
        except Exception:
            pass

        R, _ = cv2.Rodrigues(rvec)
        C = (-R.T @ tvec.ravel()).copy()

        if abs(np.linalg.det(R) - 1.0) > 0.1:
            return None
        if not (np.all(np.isfinite(R)) and np.all(np.isfinite(C))):
            return None

        return R, C
