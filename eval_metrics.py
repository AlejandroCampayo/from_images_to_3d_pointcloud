"""Pose and reconstruction metrics against the ground truth.

Reads a result directory (poses.npz + 3D_points/ + filterted_correspondences/)
and returns rotation error (mean/median/max), how many cameras fall under 10 and
20 degrees, reprojection RMS, scale-normalised camera-centre error, Chamfer
distance to the GT surface cloud, and the point count.
"""
import os, json
import numpy as np

from config import GT_PARAMS, IMAGE_DIR, GT_PLY, load_K

_GT_KD = None
_GT_BBOX_DIAG = 1.0


def _load_gt():
    """Ground-truth poses, or (None, []) if the GT file is absent."""
    if not os.path.exists(GT_PARAMS):
        return [], [], []
    data = json.load(open(GT_PARAMS))
    imgs = sorted(fn for fn in os.listdir(IMAGE_DIR)
                  if os.path.splitext(fn)[1].lower() in {'.jpg', '.jpeg', '.png'})
    R_gt, C_gt = [], []
    for fn in imgs:
        M = np.array(data['extrinsics'][fn], dtype=np.float64)
        R_gt.append(M[:3, :3])
        C_gt.append(-M[:3, :3].T @ M[:3, 3])
    return imgs, R_gt, C_gt


K_GT = load_K()                       # always available (intrinsics ship with the data)
IMGS_GT, R_GT, C_GT = _load_gt()      # empty when no ground truth is present
HAS_GT = len(R_GT) > 0


def _init_gt_kd():
    global _GT_KD, _GT_BBOX_DIAG
    if _GT_KD is not None or not os.path.exists(GT_PLY):
        return
    try:
        import open3d as o3d
        from scipy.spatial import KDTree
        pts = np.asarray(o3d.io.read_point_cloud(GT_PLY).points, dtype=np.float32)
        if len(pts) == 0:
            return
        idx = np.random.default_rng(0).choice(len(pts), min(50_000, len(pts)), replace=False)
        sub = pts[idx]
        _GT_KD = KDTree(sub)
        _GT_BBOX_DIAG = float(np.linalg.norm(sub.max(0) - sub.min(0)))
    except Exception as e:
        print(f"[eval] could not load GT cloud: {e}")


def _rot_deg(R1, R2):
    dR = R1 @ R2.T
    return float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))


def _reproj_errors(K, R, C, pts3d, pts2d):
    t = -R @ C.reshape(3, 1)
    P = K @ np.hstack([R, t])
    Xh = np.hstack([pts3d[:, :3], np.ones((len(pts3d), 1))])
    proj = (P @ Xh.T).T
    z = proj[:, 2:3]
    valid = np.abs(z.ravel()) > 1e-8
    uv = proj[valid, :2] / z[valid]
    return np.linalg.norm(uv - pts2d[valid], axis=1)


def compute_metrics(out_dir):
    _init_gt_kd()
    poses = os.path.join(out_dir, 'poses.npz')
    if not os.path.exists(poses):
        return {'error': 'poses.npz not found'}
    data = np.load(poses, allow_pickle=False)
    R_est = list(data['R_set'])
    C_est = list(data['C_set'])
    skip = set(int(x) for x in data['skip_cams']) if 'skip_cams' in data else set()
    n_est = len(R_est)

    rot_errs = [_rot_deg(R_est[j], R_GT[j])
                for j in range(min(n_est, len(R_GT))) if j not in skip]

    pts_dir = os.path.join(out_dir, '3D_points')
    fc_dir = os.path.join(out_dir, 'filterted_correspondences')
    all_rms, n_pts_total = [], 0
    if os.path.isdir(pts_dir) and os.path.isdir(fc_dir):
        for fn in os.listdir(pts_dir):
            if not fn.endswith('.txt'):
                continue
            parts = fn[:-4].split('_')
            if len(parts) != 2:
                continue
            try:
                ci, cj = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if ci >= n_est or cj >= n_est:
                continue
            fcp = os.path.join(fc_dir, fn)
            if not os.path.exists(fcp):
                continue
            try:
                fc = np.loadtxt(fcp)
                pts = np.loadtxt(os.path.join(pts_dir, fn))
            except Exception:
                continue
            if fc.ndim == 1: fc = fc.reshape(1, -1)
            if pts.ndim == 1: pts = pts.reshape(1, -1)
            n = min(fc.shape[0], pts.shape[0])
            if n == 0:
                continue
            fc_r = fc[:n].reshape(n, 2, 2)
            pts3 = pts[:n, :3]
            fin = np.all(np.isfinite(pts3), axis=1)
            pts3, fc_r = pts3[fin], fc_r[fin]
            if len(pts3) == 0:
                continue
            n_pts_total += len(pts3)
            for cam_id, col in [(ci, 0), (cj, 1)]:
                if cam_id >= n_est or R_est[cam_id] is None:
                    continue
                e = _reproj_errors(K_GT, R_est[cam_id], C_est[cam_id], pts3, fc_r[:, col, :])
                if len(e):
                    all_rms.append(float(np.sqrt(np.mean(e ** 2))))

    c_errs = []
    if HAS_GT:
        gt_bl = float(np.median(np.linalg.norm(np.diff(np.array(C_GT[:n_est]), axis=0), axis=1)))
        est_c = np.array(C_est[:len(C_GT)])
        est_bl = float(np.median(np.linalg.norm(np.diff(est_c, axis=0), axis=1))) + 1e-12
        scale = gt_bl / est_bl
        c_errs = [float(np.linalg.norm(np.array(C_est[j]) * scale - C_GT[j]))
                  for j in range(min(n_est, len(C_GT))) if j not in skip]

    chamfer_mean = chamfer_median = chamfer_inlier = None
    if _GT_KD is not None and os.path.isdir(pts_dir):
        ptl = []
        for fn in os.listdir(pts_dir):
            if not fn.endswith('.txt'):
                continue
            try:
                p = np.loadtxt(os.path.join(pts_dir, fn))
                if p.ndim == 1: p = p.reshape(1, -1)
                fin = np.all(np.isfinite(p[:, :3]), axis=1)
                ptl.append(p[fin, :3])
            except Exception:
                pass
        if ptl:
            est = np.vstack(ptl).astype(np.float32)
            d, _ = _GT_KD.query(est, workers=-1)
            r = 0.05 * _GT_BBOX_DIAG
            chamfer_mean = round(float(np.mean(d)), 3)
            chamfer_median = round(float(np.median(d)), 3)
            chamfer_inlier = round(float((d < r).mean()), 4)

    return {
        'n_cams': n_est,
        'n_evaluated': len(rot_errs),
        'n_skip': len(skip),
        'mean_rot_err_deg': round(float(np.mean(rot_errs)), 3) if rot_errs else None,
        'median_rot_err_deg': round(float(np.median(rot_errs)), 3) if rot_errs else None,
        'max_rot_err_deg': round(float(np.max(rot_errs)), 3) if rot_errs else None,
        'n_cams_rot_lt10': sum(1 for e in rot_errs if e < 10.0),
        'n_cams_rot_lt20': sum(1 for e in rot_errs if e < 20.0),
        'mean_reproj_rms_px': round(float(np.mean(all_rms)), 3) if all_rms else None,
        'n_3d_pts': n_pts_total,
        'mean_c_err_scaled': round(float(np.mean(c_errs)), 3) if c_errs else None,
        'chamfer_mean': chamfer_mean,
        'chamfer_median': chamfer_median,
        'chamfer_inlier_ratio': chamfer_inlier,
    }


if __name__ == '__main__':
    import sys
    print(json.dumps(compute_metrics(sys.argv[1]), indent=2))
