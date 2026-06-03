import numpy as np


class PointFilter:
    @staticmethod
    def cheirality_mask(R1, C1, R2, C2, pts3d: np.ndarray) -> np.ndarray:
        pts3d = np.asarray(pts3d)
        if pts3d.ndim == 1:
            pts3d = pts3d.reshape(1, 3)

        r3_1 = R1[2]
        r3_2 = R2[2]
        depth1 = (pts3d - C1) @ r3_1
        depth2 = (pts3d - C2) @ r3_2
        return (depth1 > 0) & (depth2 > 0)

    @staticmethod
    def angle_mask(C1, C2, pts3d: np.ndarray, min_angle_deg: float = 2.0, adaptive: bool = False) -> np.ndarray:
        pts3d = np.asarray(pts3d)
        if pts3d.ndim == 1:
            pts3d = pts3d.reshape(1, 3)

        ray1 = pts3d - np.asarray(C1)
        ray2 = pts3d - np.asarray(C2)
        n1 = np.linalg.norm(ray1, axis=1, keepdims=True)
        n2 = np.linalg.norm(ray2, axis=1, keepdims=True)
        eps = 1e-10
        ray1_n = ray1 / np.maximum(n1, eps)
        ray2_n = ray2 / np.maximum(n2, eps)
        cos_angle = np.clip(np.sum(ray1_n * ray2_n, axis=1), -1.0, 1.0)
        angle_deg = np.degrees(np.arccos(cos_angle))

        if adaptive:
            baseline = np.linalg.norm(C2 - C1)
            if baseline < 0.2:
                threshold = 3.0
            elif baseline < 0.8:
                threshold = 1.8
            else:
                threshold = 1.2
        else:
            threshold = min_angle_deg

        return angle_deg >= threshold

    def filter_mask(self, R1, C1, R2, C2, pts3d: np.ndarray, min_angle_deg: float = 2.0, adaptive: bool = False) -> np.ndarray:
        mask_ch = self.cheirality_mask(R1, C1, R2, C2, pts3d)
        mask_ang = self.angle_mask(C1, C2, pts3d, min_angle_deg, adaptive=adaptive)
        return mask_ch & mask_ang
